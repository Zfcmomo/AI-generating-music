"""One-command DIY listening & comparison tool for any test piece in VGM-92.

Generates a short, aligned ~20-second continuation (8s real prompt + 12s continuation)
for one or more test songs across multiple models (`scratch`, `ft_pop909`, `ft_keynorm`)
plus the original human track (`origin`), and renders equal-loudness real-piano WAVs
(`florestan-subset.sf2`) so you can compare them directly in any media player!

Usage:
    # List all 18 independent test songs
    python scripts/audition_piece.py --list

    # Generate & render 4-way equal-loudness WAVs for one song (e.g. ff7themep)
    python scripts/audition_piece.py --piece ff7themep --seed 1337

    # Generate & render multiple songs at once
    python scripts/audition_piece.py --piece ff7themep great_war ff4-airship --seed 1337
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.generate import bars_for_seconds, cut_prompt, load_generator  # noqa: E402
from musicgen.metrics.core import PieceFeatures, compute_metrics, pitch_class_js_divergence  # noqa: E402
from musicgen.midi_io import Note, Piece, TempoChange, TimeSignature, write_smf  # noqa: E402
from normalize_key_dataset import estimate_key_shift_from_tokens, shift_tokens_pitch  # noqa: E402

DEFAULT_SF2 = ROOT / "assets" / "soundfonts" / "florestan-subset.sf2"

DEFAULT_MODELS = [
    ("01_scratch", ROOT / "runs" / "scratch_t18_aug6" / "checkpoints" / "best.pt", False),
    ("02_ft_pop909", ROOT / "runs" / "ft_pop909_t18_aug6" / "checkpoints" / "best.pt", False),
    ("03_ft_keynorm", ROOT / "runs" / "ft_pop909_t18_keynorm" / "checkpoints" / "best.pt", True),
]


def _render_equal_loudness_wavs(
    midi_items: List[Tuple[str, Path]],
    out_dir: Path,
    *,
    seconds: float,
    seam_sec: float,
    soundfont: Path,
    render_py: Optional[Path],
) -> None:
    """Render all tracks for one piece with shared_peak normalization via tinysoundfont (or NumPy fallback)."""
    render_script = f"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, {str(SRC)!r})
from musicgen.midi_io import read_smf
from musicgen.audio import render_piece, write_wav

sf2 = Path({str(soundfont)!r})
use_sf2 = False
try:
    from musicgen.piano_audio import render_piano
    import tinysoundfont  # noqa: F401
    use_sf2 = sf2.is_file()
except Exception:
    use_sf2 = False

items = {[(label, str(p)) for label, p in midi_items]!r}
out_dir = Path({str(out_dir)!r})
seconds = {float(seconds)!r}
sr = 22050
target_len = int(round(seconds * sr))

raw_tracks = []
peak = 1e-6
for label, mpath in items:
    piece = read_smf(Path(mpath))
    if use_sf2:
        wav = render_piano(piece, sf2, seconds=seconds, sample_rate=sr)
    else:
        wav = render_piece(piece, sample_rate=sr)
    wav = np.asarray(wav, dtype=np.float32)
    if len(wav) < target_len:
        wav = np.pad(wav, (0, target_len - len(wav)))
    else:
        wav = wav[:target_len]
    peak = max(peak, float(np.max(np.abs(wav))))
    raw_tracks.append((label, wav))

gain = 0.85 / peak
for label, wav in raw_tracks:
    scaled = np.clip(wav * gain, -1.0, 1.0)
    # 25 ms fade-out at the very end so it never clicks
    fade = min(int(0.025 * sr), len(scaled))
    if fade > 0:
        scaled[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    write_wav(scaled, out_dir / f"{{label}}.wav", sample_rate=sr)
print(f"RENDERED {{len(raw_tracks)}} WAVs (sf2={{use_sf2}}, shared_peak={{peak:.4f}}, seam={seam_sec:.2f}s)")
"""
    py_exe = str(render_py) if (render_py and render_py.is_file()) else sys.executable
    proc = subprocess.run([py_exe, "-c", render_script], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"WAV render failed:\n{proc.stderr}\n{proc.stdout}")
    print(" ", proc.stdout.strip())


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed_v5_test18")
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--list", action="store_true", help="List available piece names in split and exit.")
    parser.add_argument("--piece", nargs="+", default=None, help="One or more piece names (or 'all' for all in split).")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--struct-temperature", type=float, default=None)
    parser.add_argument("--graceful-stop", action="store_true", help="Stop cleanly at bar boundary after 85% token budget.")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "audition")
    parser.add_argument("--soundfont", type=Path, default=DEFAULT_SF2)
    parser.add_argument(
        "--render-python",
        type=Path,
        default=None,
        help="Optional alternate Python executable with tinysoundfont installed (defaults to current interpreter).",
    )
    args = parser.parse_args(argv)

    data = ProcessedData.load(args.data)
    names = sorted(data.splits[args.split])
    if args.list or not args.piece:
        print(f"Split '{args.split}' in {args.data} ({len(names)} pieces):")
        for i, n in enumerate(names, 1):
            p = data.pieces[n]
            sig = f"{p.time_signatures[0].numerator}/{p.time_signatures[0].denominator}" if p.time_signatures else "4/4"
            bpm = p.tempos[0].bpm if p.tempos else 120.0
            print(f"  {i:2d}. {n:<35} ({sig}, {bpm:.0f} BPM, {len(p.notes)} notes)")
        return 0

    targets = names if args.piece == ["all"] else args.piece
    for t in targets:
        if t not in data.pieces:
            raise SystemExit(f"Piece '{t}' not found in {args.data}. Run with --list to see valid names.")

    # Load available checkpoints
    loaded = []
    for label, ckpt, is_keynorm in DEFAULT_MODELS:
        if ckpt.is_file():
            loaded.append((label, load_generator(ckpt, "auto"), is_keynorm))
        else:
            print(f"[skip] missing checkpoint: {ckpt}")
    if not loaded:
        raise SystemExit("No checkpoints found under runs/.")

    tok = data.tokenizer()
    bar_id = tok.vocab.id("Bar")

    for name in targets:
        piece = data.pieces[name]
        sig = (piece.time_signatures[0].numerator, piece.time_signatures[0].denominator) if piece.time_signatures else (4, 4)
        bpm = piece.tempos[0].bpm if piece.tempos else 120.0
        cut = cut_prompt(data.tokens[name], vocab=tok.vocab, tokenizer=tok, time_signature=sig, default_bpm=bpm, max_tokens=320, prefer_seconds=8.0)
        bar_ticks = cut.bar_steps * cut.step_ticks
        seam_tick = cut.bars * bar_ticks
        wb = bars_for_seconds(piece, 12.0)
        wt = wb * bar_ticks
        end_tick = seam_tick + wt
        sec_per_bar = (cut.bar_steps / 4.0) * (60.0 / bpm)
        seam_sec = cut.bars * sec_per_bar
        total_sec = min(22.0, (cut.bars + wb) * sec_per_bar)

        piece_dir = args.out / f"{name}_seed{args.seed}"
        piece_dir.mkdir(parents=True, exist_ok=True)
        prompt_piece = tok.decode(cut.tokens, time_signature=sig, default_bpm=bpm)

        # Save cropped ~20s origin reference MIDI
        origin_notes = [
            Note(n.pitch, n.start, min(n.duration, end_tick - n.start), n.velocity)
            for n in piece.notes
            if n.start < end_tick
        ]
        origin_piece = Piece(
            notes=origin_notes,
            ppq=piece.ppq,
            tempos=[TempoChange(0, int(round(60_000_000 / bpm)))],
            time_signatures=[TimeSignature(0, sig[0], sig[1])],
            name=f"{name}_origin",
        )
        origin_mid = piece_dir / "00_origin.mid"
        write_smf(origin_piece, origin_mid)
        midi_items: List[Tuple[str, Path]] = [("00_origin", origin_mid)]
        metrics_report: Dict[str, Dict] = {}

        # Origin metrics in continuation window
        o_win = [n for n in origin_piece.notes if seam_tick <= n.start < end_tick]
        o_wp = Piece(notes=o_win, ppq=piece.ppq, tempos=origin_piece.tempos, time_signatures=origin_piece.time_signatures)
        om = compute_metrics(PieceFeatures(o_wp))
        metrics_report["00_origin"] = {
            "notes_per_bar": round(len(o_win) / wb, 2),
            "in_key": round(om["scale_consistency"], 4),
            "clash": round(om["harsh_interval_rate"], 4),
            "pc_js": round(pitch_class_js_divergence(prompt_piece, o_wp), 4),
        }

        print(f"\n=== {name} ({sig[0]}/{sig[1]}, {bpm:.0f} BPM, seam={seam_sec:.2f}s, clip={total_sec:.1f}s) ===")
        for label, gen, is_keynorm in loaded:
            s = gen.cfg.sampling
            s.temperature = args.temperature
            s.struct_temperature = args.struct_temperature
            s.top_k = 40
            s.top_p = 0.95
            s.repetition_penalty = 1.05
            s.repetition_window = 64
            s.constrained = True

            budget = gen.cfg.model.max_seq_len - len(cut.tokens) - 2
            stop_after = int(budget * 0.85) if args.graceful_stop else None
            if is_keynorm:
                est_key, _corr, delta = estimate_key_shift_from_tokens(cut.tokens, tok.vocab)
                prompt_in = shift_tokens_pitch(cut.tokens, tok.vocab, delta)
                g_norm = gen.generate_continuation(
                    prompt=prompt_in, n_tokens=budget, sampling=s, seed=args.seed,
                    eos=False, first_token=bar_id, stop_at_bar_after=stop_after,
                )
                g_toks = shift_tokens_pitch(g_norm, tok.vocab, -delta)
            else:
                g_toks = gen.generate_continuation(
                    prompt=cut.tokens, n_tokens=budget, sampling=s, seed=args.seed,
                    eos=False, first_token=bar_id, stop_at_bar_after=stop_after,
                )

            full = gen.full_piece(cut.tokens, g_toks, name=f"{name}_{label}", time_signature=sig, bpm=bpm)
            cropped_notes = [
                Note(n.pitch, n.start, min(n.duration, end_tick - n.start), n.velocity)
                for n in full.notes
                if n.start < end_tick
            ]
            cropped = Piece(notes=cropped_notes, ppq=full.ppq, tempos=full.tempos, time_signatures=full.time_signatures, name=full.name)
            mid_path = piece_dir / f"{label}.mid"
            write_smf(cropped, mid_path)
            midi_items.append((label, mid_path))

            w_notes = [n for n in full.notes if seam_tick <= n.start < end_tick]
            wp = Piece(notes=w_notes, ppq=full.ppq, tempos=full.tempos, time_signatures=full.time_signatures)
            m = compute_metrics(PieceFeatures(wp))
            metrics_report[label] = {
                "notes_per_bar": round(len(w_notes) / wb, 2),
                "in_key": round(m["scale_consistency"], 4),
                "clash": round(m["harsh_interval_rate"], 4),
                "pc_js": round(pitch_class_js_divergence(prompt_piece, wp), 4),
            }
            print(f"  {label:<16} | npb={metrics_report[label]['notes_per_bar']:5.2f} in_key={metrics_report[label]['in_key']:.4f} clash={metrics_report[label]['clash']:.4f} pc_js={metrics_report[label]['pc_js']:.4f}")

        print(f"  {'00_origin':<16} | npb={metrics_report['00_origin']['notes_per_bar']:5.2f} in_key={metrics_report['00_origin']['in_key']:.4f} clash={metrics_report['00_origin']['clash']:.4f} pc_js={metrics_report['00_origin']['pc_js']:.4f}")
        _render_equal_loudness_wavs(
            midi_items, piece_dir, seconds=total_sec, seam_sec=seam_sec,
            soundfont=args.soundfont, render_py=args.render_python,
        )
        (piece_dir / "metrics.json").write_text(
            json.dumps({"piece": name, "seed": args.seed, "seam_sec": round(seam_sec, 2), "clip_sec": round(total_sec, 2), "tracks": metrics_report}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"  -> Ready to play: {piece_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
