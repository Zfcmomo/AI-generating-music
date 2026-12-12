"""无损调性归一化工具（Lossless Key Normalization）。

将任意 ProcessedData 目录中的所有曲目无损移调到统一参考调（大调 → C major，小调 → A minor），
并严格保持：
1. 词表（206 tokens）与 ``tokenizer.json`` 100% 一致；
2. ``splits.json`` 100% 逐曲一致（零数据泄漏，与原始切分完全可配对对比）；
3. 直接从 token 流的 ``Pitch_*`` 与 ``Dur_*`` 计算时值加权 12 维音级直方图 + Krumhansl-Schmuckler
   调性估计，即使语料目录不含 ``pieces.json``（如打包后的 ``data/processed_pop909``）也可独立运行；
4. 音域安全保护：优先选择最小半音移位 ``delta in [-5, +6]``；若触碰钢琴音域边界 ``[21, 108]``，
   尝试 ``delta ± 12`` 八度折返；若仍越界则放弃移调（``delta = 0``），保证零音符截断、零音符丢失。

用法：
    python scripts/normalize_key_dataset.py \\
        --in-dir data/processed_pop909 \\
        --out-dir data/processed_pop909_keynorm
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.metrics.core import KRUMHANSL_MAJOR, KRUMHANSL_MINOR, PITCH_NAMES  # noqa: E402
from musicgen.midi_io import Note, Piece  # noqa: E402
from musicgen.tokenizer import Vocab  # noqa: E402

__all__ = [
    "pitch_class_histogram_from_tokens",
    "estimate_key_from_histogram",
    "estimate_key_shift_from_tokens",
    "shift_tokens_pitch",
    "shift_piece_pitch",
    "normalize_key_dataset",
]


def _vocab_pitch_maps(vocab: Vocab) -> Tuple[Dict[int, int], Dict[int, int]]:
    """返回 (pitch_id -> midi_pitch, midi_pitch -> pitch_id)。"""
    id_to_pitch: Dict[int, int] = {}
    pitch_to_id: Dict[int, int] = {}
    for tid in vocab.ids_of_type("pitch"):
        p = int(vocab.token(tid).split("_")[1])
        id_to_pitch[tid] = p
        pitch_to_id[p] = tid
    return id_to_pitch, pitch_to_id


def _vocab_duration_map(vocab: Vocab) -> Dict[int, int]:
    """返回 duration_id -> duration_steps。"""
    return {
        tid: int(vocab.token(tid).split("_")[1])
        for tid in vocab.ids_of_type("duration")
    }


def _resolve_safe_delta(
    raw_delta: int,
    min_pitch: int,
    max_pitch: int,
    pitch_lo: int,
    pitch_hi: int,
) -> Tuple[int, str]:
    """确保 [min_pitch + delta, max_pitch + delta] 严格落在 [pitch_lo, pitch_hi] 内。"""
    if raw_delta == 0:
        return 0, "direct"
    if min_pitch + raw_delta >= pitch_lo and max_pitch + raw_delta <= pitch_hi:
        return raw_delta, "direct"

    candidates = [
        cand
        for cand in (raw_delta - 12, raw_delta + 12)
        if min_pitch + cand >= pitch_lo and max_pitch + cand <= pitch_hi
    ]
    if candidates:
        best = min(candidates, key=lambda d: (abs(d), d))
        return best, "octave_adjusted"
    return 0, "skipped_for_range"


def pitch_class_histogram_from_tokens(
    tokens: Sequence[int],
    vocab: Vocab,
) -> Tuple[np.ndarray, Optional[int], Optional[int], int]:
    """直接从 REMI/TSD token 流计算时值加权 12 维音级直方图与音域。

    返回 ``(hist_12, min_pitch, max_pitch, n_notes)``。
    支持 ``Pitch -> Velocity -> Duration`` 与 ``Pitch -> Duration`` 两种事件顺序；
    若序列末尾有未配对 ``Pitch``，按 1 格时值计入。
    """
    id_to_pitch, _ = _vocab_pitch_maps(vocab)
    dur_map = _vocab_duration_map(vocab)
    vel_ids = set(vocab.ids_of_type("velocity"))

    hist = np.zeros(12, dtype=np.float64)
    min_pitch: Optional[int] = None
    max_pitch: Optional[int] = None
    n_notes = 0
    pending_pitch: Optional[int] = None

    for raw_tid in tokens:
        tid = int(raw_tid)
        pitch = id_to_pitch.get(tid)
        if pitch is not None:
            if pending_pitch is not None:
                hist[pending_pitch % 12] += 1.0
            pending_pitch = pitch
            n_notes += 1
            if min_pitch is None or pitch < min_pitch:
                min_pitch = pitch
            if max_pitch is None or pitch > max_pitch:
                max_pitch = pitch
            continue
        if tid in vel_ids:
            continue
        dur = dur_map.get(tid)
        if dur is not None:
            if pending_pitch is not None:
                hist[pending_pitch % 12] += float(max(1, dur))
                pending_pitch = None
            continue
        # 其余结构/特殊 token 结束可能悬空的 pitch
        if pending_pitch is not None:
            hist[pending_pitch % 12] += 1.0
            pending_pitch = None

    if pending_pitch is not None:
        hist[pending_pitch % 12] += 1.0

    return hist, min_pitch, max_pitch, n_notes


def estimate_key_from_histogram(hist: np.ndarray) -> Tuple[str, float, Optional[int], Optional[str]]:
    """使用 Krumhansl-Schmuckler 模板估计调性，返回 ``(key_label, corr, tonic, mode)``。"""
    hist = np.asarray(hist, dtype=np.float64)
    if hist.shape != (12,) or float(hist.sum()) <= 0.0 or float(hist.std()) < 1e-9:
        return ("unknown", 0.0, None, None)

    best_tonic = 0
    best_mode = "major"
    best_corr = -2.0
    for tonic in range(12):
        for mode, profile in (("major", KRUMHANSL_MAJOR), ("minor", KRUMHANSL_MINOR)):
            rotated = np.roll(profile, tonic)
            if float(rotated.std()) < 1e-9:
                corr = 0.0
            else:
                corr = float(np.corrcoef(rotated, hist)[0, 1])
            if corr > best_corr:
                best_corr = corr
                best_tonic = tonic
                best_mode = mode
    return (f"{PITCH_NAMES[best_tonic]} {best_mode}", best_corr, best_tonic, best_mode)


def _compute_raw_delta(tonic: Optional[int], mode: Optional[str]) -> int:
    """计算大调→C major (0)、小调→A minor (9) 的最小半音移位 ``delta in [-5, +6]``。"""
    if tonic is None or mode is None:
        return 0
    target = 0 if mode == "major" else 9
    raw = (target - int(tonic)) % 12
    return raw - 12 if raw > 6 else raw


def estimate_key_shift_from_tokens(
    tokens: Sequence[int],
    vocab: Vocab,
    *,
    pitch_lo: int = 21,
    pitch_hi: int = 108,
) -> Tuple[str, float, int]:
    """从 token 序列估计调性及无损安全移调量 ``(estimated_key, corr, delta)``。

    - 大调映射到 C major（tonic=0），小调映射到 A minor（tonic=9）；
    - 优先取最小半音移位 ``delta in [-5, +6]``；
    - 若越出 ``[pitch_lo, pitch_hi]``（并受限于词表有效音域），尝试 ``delta ± 12``，
      仍越界则回退 ``delta = 0``，保证零截断、零丢音。
    """
    id_to_pitch, _ = _vocab_pitch_maps(vocab)
    if not id_to_pitch:
        return ("unknown", 0.0, 0)
    eff_lo = max(int(pitch_lo), min(id_to_pitch.values()))
    eff_hi = min(int(pitch_hi), max(id_to_pitch.values()))

    hist, min_pitch, max_pitch, _ = pitch_class_histogram_from_tokens(tokens, vocab)
    key_label, corr, tonic, mode = estimate_key_from_histogram(hist)
    if tonic is None or mode is None or min_pitch is None or max_pitch is None:
        return (key_label, float(corr), 0)

    raw_delta = _compute_raw_delta(tonic, mode)
    safe_delta, _ = _resolve_safe_delta(raw_delta, min_pitch, max_pitch, eff_lo, eff_hi)
    return (key_label, float(corr), int(safe_delta))


def shift_tokens_pitch(
    tokens: Sequence[int],
    vocab: Vocab,
    delta: int,
    *,
    pitch_lo: int = 21,
    pitch_hi: int = 108,
    clamp: bool = True,
) -> List[int]:
    """将 token 序列中的所有 ``Pitch_p`` 移调 ``+delta``，其余 token 保持完全不变。

    - 当 ``delta == 0`` 时原样返回整数列表；
    - 当 ``clamp=True``（默认，适合生成逆移调）时，极端边界音高会安全钳位至 ``[eff_lo, eff_hi]``；
    - 当 ``clamp=False``（适合无损数据集归一化）时，任何越界音高直接抛出 ``ValueError``。
    """
    delta = int(delta)
    if delta == 0:
        return [int(t) for t in tokens]

    id_to_pitch, pitch_to_id = _vocab_pitch_maps(vocab)
    if not id_to_pitch:
        return [int(t) for t in tokens]

    eff_lo = max(int(pitch_lo), min(id_to_pitch.values()))
    eff_hi = min(int(pitch_hi), max(id_to_pitch.values()))

    remap: Dict[int, int] = {}
    for tid, p in id_to_pitch.items():
        shifted = p + delta
        if shifted < eff_lo or shifted > eff_hi:
            if not clamp:
                continue
            shifted = min(eff_hi, max(eff_lo, shifted))
        if shifted in pitch_to_id:
            remap[tid] = pitch_to_id[shifted]

    out: List[int] = []
    for raw_tid in tokens:
        tid = int(raw_tid)
        if tid in id_to_pitch:
            mapped = remap.get(tid)
            if mapped is None:
                p = id_to_pitch[tid]
                raise ValueError(
                    f"Pitch_{p} 移调 {delta:+d} 后为 {p + delta}，超出安全音域 [{eff_lo}, {eff_hi}]"
                )
            out.append(mapped)
        else:
            out.append(tid)
    return out


def shift_piece_pitch(
    piece: Piece,
    delta: int,
    *,
    pitch_lo: int = 21,
    pitch_hi: int = 108,
    clamp: bool = False,
) -> Piece:
    """将 ``Piece`` 中全部 ``Note.pitch`` 移调 ``+delta``，保留时间、时值、力度与元信息。"""
    delta = int(delta)
    shifted_notes: List[Note] = []
    for note in piece.notes:
        new_pitch = int(note.pitch) + delta
        if new_pitch < pitch_lo or new_pitch > pitch_hi:
            if not clamp:
                raise ValueError(
                    f"Piece {piece.name!r} 音高 {note.pitch} 移调 {delta:+d} 越界 [{pitch_lo}, {pitch_hi}]"
                )
            new_pitch = min(pitch_hi, max(pitch_lo, new_pitch))
        shifted_notes.append(
            Note(
                pitch=new_pitch,
                start=note.start,
                duration=note.duration,
                velocity=note.velocity,
                channel=note.channel,
            )
        )
    return Piece(
        notes=shifted_notes,
        ppq=piece.ppq,
        tempos=list(piece.tempos),
        time_signatures=list(piece.time_signatures),
        name=piece.name,
        source=piece.source,
    )


def normalize_key_dataset(
    in_dir: str | Path,
    out_dir: str | Path,
    *,
    pitch_lo: int = 21,
    pitch_hi: int = 108,
) -> Dict[str, Any]:
    """对整个 ``ProcessedData`` 目录执行无损调性归一化并写出到 ``out_dir``。"""
    in_path = Path(in_dir)
    out_path = Path(out_dir)
    data = ProcessedData.load(in_path)
    if data.vocab is None:
        raise ValueError(f"{in_path} 缺少 vocab.json")
    vocab = data.vocab
    id_to_pitch, _ = _vocab_pitch_maps(vocab)
    eff_lo = max(int(pitch_lo), int(data.tokenizer_config.get("pitch_lo", pitch_lo)), min(id_to_pitch.values()))
    eff_hi = min(int(pitch_hi), int(data.tokenizer_config.get("pitch_hi", pitch_hi)), max(id_to_pitch.values()))

    has_pieces_file = (in_path / "pieces.json").exists() and bool(data.pieces)
    new_tokens: Dict[str, List[int]] = {}
    new_pieces: Dict[str, Piece] = {}
    piece_records: Dict[str, Dict[str, Any]] = {}

    action_counts: Counter = Counter()
    delta_counts: Counter = Counter()
    key_counts: Counter = Counter()
    mode_counts: Counter = Counter()

    for name in sorted(data.tokens):
        toks = data.tokens[name]
        hist, tok_min, tok_max, n_notes = pitch_class_histogram_from_tokens(toks, vocab)
        key_label, corr, tonic, mode = estimate_key_from_histogram(hist)
        raw_delta = _compute_raw_delta(tonic, mode)

        # 同时核对 tokens 与 pieces.json（若存在）的音域，确保两者都不发生任何截断
        min_p = tok_min
        max_p = tok_max
        src_piece = data.pieces.get(name) if has_pieces_file else None
        if src_piece is not None and src_piece.notes:
            p_lo, p_hi = src_piece.pitch_range()
            min_p = p_lo if min_p is None else min(min_p, p_lo)
            max_p = p_hi if max_p is None else max(max_p, p_hi)

        if tonic is None or mode is None or min_p is None or max_p is None:
            safe_delta = 0
            action = "unknown"
        else:
            safe_delta, action = _resolve_safe_delta(raw_delta, min_p, max_p, eff_lo, eff_hi)

        # clamp=False 严格断言零截断
        shifted_toks = shift_tokens_pitch(
            toks, vocab, safe_delta, pitch_lo=eff_lo, pitch_hi=eff_hi, clamp=False
        )
        new_tokens[name] = shifted_toks

        if src_piece is not None:
            new_pieces[name] = shift_piece_pitch(
                src_piece, safe_delta, pitch_lo=eff_lo, pitch_hi=eff_hi, clamp=False
            )

        action_counts[action] += 1
        delta_counts[str(safe_delta)] += 1
        key_counts[key_label] += 1
        mode_counts[mode or "unknown"] += 1

        piece_records[name] = {
            "estimated_key": key_label,
            "corr": round(float(corr), 6),
            "raw_delta": int(raw_delta),
            "delta": int(safe_delta),
            "min_pitch": int(min_p) if min_p is not None else None,
            "max_pitch": int(max_p) if max_p is not None else None,
            "n_notes": int(n_notes),
            "range_action": action,
        }

    new_manifest = dict(data.manifest)
    new_manifest["key_normalized"] = True
    new_manifest["key_norm_source"] = str(in_path)
    new_manifest["key_norm_targets"] = {"major": "C major", "minor": "A minor"}
    new_manifest["key_norm_pitch_bounds"] = [eff_lo, eff_hi]

    out_data = ProcessedData(
        pieces=new_pieces,
        tokens=new_tokens,
        vocab=vocab,
        tokenizer_config=dict(data.tokenizer_config),
        splits={k: list(v) for k, v in data.splits.items()},
        manifest=new_manifest,
    )
    out_data.save(out_path)
    if not has_pieces_file and (out_path / "pieces.json").exists():
        (out_path / "pieces.json").unlink()

    n_total = len(piece_records)
    n_shifted = sum(1 for r in piece_records.values() if r["delta"] != 0)
    summary = {
        "meta": {
            "in_dir": str(in_path),
            "out_dir": str(out_path),
            "pitch_lo": eff_lo,
            "pitch_hi": eff_hi,
            "vocab_size": len(vocab),
            "has_pieces_json": has_pieces_file,
            "n_pieces": n_total,
            "n_shifted": n_shifted,
            "n_zero_delta": n_total - n_shifted,
            "n_octave_adjusted": int(action_counts["octave_adjusted"]),
            "n_skipped_for_range": int(action_counts["skipped_for_range"]),
            "major_count": int(mode_counts["major"]),
            "minor_count": int(mode_counts["minor"]),
            "unknown_count": int(mode_counts["unknown"]),
            "delta_histogram": dict(sorted(delta_counts.items(), key=lambda kv: int(kv[0]))),
            "key_histogram": dict(key_counts.most_common()),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "pieces": piece_records,
    }
    (out_path / "key_shifts.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="无损调性归一化：将 ProcessedData 中的曲目统一移调至 C major / A minor（保持词表与 splits.json 不变）。"
    )
    parser.add_argument("--in-dir", required=True, help="输入 ProcessedData 目录")
    parser.add_argument("--out-dir", required=True, help="输出调性归一化 ProcessedData 目录")
    parser.add_argument("--pitch-lo", type=int, default=21, help="最低允许 MIDI 音高（默认 21 = A0）")
    parser.add_argument("--pitch-hi", type=int, default=108, help="最高允许 MIDI 音高（默认 108 = C8）")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = normalize_key_dataset(
        args.in_dir,
        args.out_dir,
        pitch_lo=args.pitch_lo,
        pitch_hi=args.pitch_hi,
    )
    m = report["meta"]
    print(
        f"[ok] key-norm 完成: {m['in_dir']} -> {m['out_dir']} | "
        f"pieces={m['n_pieces']} (major={m['major_count']}, minor={m['minor_count']}, "
        f"shifted={m['n_shifted']}, octave_adj={m['n_octave_adjusted']}, "
        f"range_skip={m['n_skipped_for_range']}, vocab={m['vocab_size']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
