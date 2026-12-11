"""将 POP909 完整数据集转化为与本项目 206 词表完全同构的 REMI 预训练语料与数据审计表。

用法：
    python scripts/prepare_pop909.py --config configs/remi_pop909_pretrain.yaml
    python scripts/prepare_pop909.py --config configs/remi_pop909_pretrain.yaml \
        --root data/raw/pop909/POP909 --out data/processed_pop909

流水线：
    1. 读取单首目录（``{id}.mid`` + ``beat_midi.txt``），展开 CC64 延音踏板；
    2. 按 ``beat_midi.txt`` 精确节拍对齐到 480 PPQ，恢复真实拍号与速度并压缩过长空小节；
    3. 经 ``normalize_piece`` 吸附至 1/16 网格、去重、截断同音高重叠与复调上限；
    4. 用 206 词表 ``REMITokenizer`` 编码，按曲目级 SHA-1 切分 train/val/test；
    5. 落盘 ``ProcessedData``（含 ``manifest.json``）及逐曲 ``audit.csv``。
"""

from __future__ import annotations

import argparse
import collections
import csv
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.config import load_config  # noqa: E402
from musicgen.dataset import ProcessedData, piece_split  # noqa: E402
from musicgen.events import grid_ticks, normalize_piece  # noqa: E402
from musicgen.pop909 import AlignStats, load_pop909_piece  # noqa: E402
from musicgen.tokenizer import REMITokenizer  # noqa: E402


def build_tokenizer(cfg) -> REMITokenizer:
    return REMITokenizer(
        steps_per_beat=cfg.data.steps_per_beat,
        ppq=cfg.data.ppq,
        use_velocity=cfg.tokenizer.use_velocity,
        use_tempo=cfg.tokenizer.use_tempo,
        use_timesig=cfg.tokenizer.use_timesig,
        max_positions=cfg.tokenizer.max_positions,
        max_duration=cfg.tokenizer.max_duration,
        pitch_lo=cfg.data.pitch_lo,
        pitch_hi=cfg.data.pitch_hi,
    )


def _histogram_median(hist: collections.Counter) -> float:
    total = sum(hist.values())
    if total == 0:
        return 0.0
    items = sorted(hist.items())
    mid1 = (total - 1) // 2
    mid2 = total // 2
    v1 = v2 = 0
    acc = 0
    for val, cnt in items:
        prev = acc
        acc += cnt
        if prev <= mid1 < acc:
            v1 = val
        if prev <= mid2 < acc:
            v2 = val
            break
    return (v1 + v2) / 2.0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="准备 POP909 预训练语料与数据审计")
    parser.add_argument("--config", default="configs/remi_pop909_pretrain.yaml")
    parser.add_argument("--root", default="data/raw/pop909/POP909")
    parser.add_argument("--out", default="data/processed_pop909")
    parser.add_argument(
        "--no-sustain",
        action="store_true",
        help="禁用 CC64 延音踏板展开（默认开启）",
    )
    parser.add_argument(
        "--max-empty-bars",
        type=int,
        default=2,
        help="允许保留的最大连续全休止空小节数（默认 2）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="仅调试用：只处理前 N 首（0 表示全部）",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    root = Path(args.root)
    out = Path(args.out)
    apply_sustain = not args.no_sustain

    if not root.is_dir():
        print(f"[x] POP909 目录不存在: {root}")
        return 1

    song_dirs = sorted(
        p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if args.limit > 0:
        song_dirs = song_dirs[: args.limit]
    if not song_dirs:
        print(f"[x] 在 {root} 下没有找到曲目目录")
        return 1

    tokenizer = build_tokenizer(cfg)
    vocab_size = tokenizer.vocab.size
    step = grid_ticks(cfg.data.ppq, cfg.data.steps_per_beat)

    pieces: Dict[str, object] = {}
    tokens: Dict[str, List[int]] = {}
    records: List[Tuple[str, object, AlignStats, dict]] = []
    failures: List[Tuple[str, str]] = []
    dur_hist: collections.Counter = collections.Counter()
    ts_counts: collections.Counter = collections.Counter()

    started = time.time()
    for song_dir in song_dirs:
        name = song_dir.name
        try:
            aligned, align_stats = load_pop909_piece(
                song_dir,
                apply_sustain_pedal=apply_sustain,
                max_consecutive_empty=args.max_empty_bars,
                target_ppq=cfg.data.ppq,
            )
            piece, report = normalize_piece(
                aligned,
                target_ppq=cfg.data.ppq,
                steps_per_beat=cfg.data.steps_per_beat,
                pitch_lo=cfg.data.pitch_lo,
                pitch_hi=cfg.data.pitch_hi,
                max_polyphony=cfg.data.max_polyphony,
                max_duration_steps=cfg.tokenizer.max_duration,
            )
        except Exception as exc:
            failures.append((name, repr(exc)))
            continue

        if not piece.notes:
            failures.append((name, "no notes after normalization"))
            continue

        encoded = tokenizer.encode(piece)
        if len(encoded) < cfg.data.min_piece_tokens:
            failures.append((name, f"too few tokens: {len(encoded)}"))
            continue

        piece.name = name
        report.name = name
        pieces[name] = piece
        tokens[name] = encoded

        note_durs = [max(1, n.duration // step) for n in piece.notes]
        dur_hist.update(note_durs)
        one_step_cnt = sum(1 for d in note_durs if d == 1)
        mean_dur = sum(note_durs) / len(note_durs)
        bars_val = report.bars if report.bars > 0 else 1.0
        notes_per_bar = len(piece.notes) / bars_val
        ts_counts[report.time_signature] += 1

        extra = {
            "one_step_notes": one_step_cnt,
            "one_step_ratio": one_step_cnt / len(piece.notes),
            "mean_dur_steps": mean_dur,
            "notes_per_bar": notes_per_bar,
        }
        records.append((name, report, align_stats, extra))

    if not pieces:
        print("[x] 没有成功处理任何 POP909 曲目")
        return 1

    splits = piece_split(
        list(pieces),
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
        seed=cfg.run.seed,
    )
    name_to_split = {n: s for s, ns in splits.items() for n in ns}

    lengths = [len(t) for t in tokens.values()]
    total_notes = sum(r.kept_notes for _, r, _, _ in records)
    total_bars = sum(max(1.0, r.bars) for _, r, _, _ in records)
    total_clamped_short = sum(r.clamped_short_notes for _, r, _, _ in records)
    total_clamped_long = sum(r.clamped_long_notes for _, r, _, _ in records)
    total_one_step = sum(ex["one_step_notes"] for _, _, _, ex in records)
    total_dur_steps = sum(d * c for d, c in dur_hist.items())

    fit_before_list = [st.grid_fit_before for _, _, st, _ in records]
    fit_after_list = [st.grid_fit_after for _, _, st, _ in records]
    raw_note_weights = [st.n_notes for _, _, st, _ in records]
    total_raw_notes = max(1, sum(raw_note_weights))
    fit_before_weighted = (
        sum(st.grid_fit_before * st.n_notes for _, _, st, _ in records) / total_raw_notes
    )
    fit_after_weighted = (
        sum(st.grid_fit_after * st.n_notes for _, _, st, _ in records) / total_raw_notes
    )

    notes_per_bar_list = [ex["notes_per_bar"] for _, _, _, ex in records]
    token_type_counts = collections.Counter()
    for seq in tokens.values():
        for tid in seq:
            token_type_counts[tokenizer.vocab.token_types[tid]] += 1

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "POP909 (beat_midi.txt aligned + CC64 sustain expanded)",
        "root": str(root),
        "n_pieces": len(pieces),
        "n_failures": len(failures),
        "failures": failures[:20],
        "vocab_size": vocab_size,
        "tokenizer": tokenizer.name,
        "steps_per_beat": cfg.data.steps_per_beat,
        "ppq": cfg.data.ppq,
        "seq_len": cfg.data.seq_len,
        "stride": cfg.data.stride,
        "sustain_applied": apply_sustain,
        "max_consecutive_empty": args.max_empty_bars,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "total_tokens": int(sum(lengths)),
        "tokens_min": int(min(lengths)),
        "tokens_median": int(statistics.median(lengths)),
        "tokens_mean": round(statistics.mean(lengths), 1),
        "tokens_max": int(max(lengths)),
        "total_notes": int(total_notes),
        "clamped_short_notes": int(total_clamped_short),
        "clamped_short_ratio": round(total_clamped_short / max(1, total_notes), 6),
        "one_step_notes": int(total_one_step),
        "one_step_note_ratio": round(total_one_step / max(1, total_notes), 6),
        "clamped_long_notes": int(total_clamped_long),
        "clamped_long_ratio": round(total_clamped_long / max(1, total_notes), 6),
        "mean_duration_steps": round(total_dur_steps / max(1, total_notes), 4),
        "median_duration_steps": round(_histogram_median(dur_hist), 2),
        "mean_notes_per_bar": round(statistics.mean(notes_per_bar_list), 3),
        "median_notes_per_bar": round(statistics.median(notes_per_bar_list), 3),
        "global_notes_per_bar": round(total_notes / max(1.0, total_bars), 3),
        "time_signature_counts": dict(sorted(ts_counts.items())),
        "grid_fit_before_mean": round(statistics.mean(fit_before_list), 4),
        "grid_fit_before_median": round(statistics.median(fit_before_list), 4),
        "grid_fit_before_weighted": round(fit_before_weighted, 4),
        "grid_fit_after_mean": round(statistics.mean(fit_after_list), 4),
        "grid_fit_after_median": round(statistics.median(fit_after_list), 4),
        "grid_fit_after_weighted": round(fit_after_weighted, 4),
        "removed_leading_bars_total": int(sum(st.removed_leading_bars for _, _, st, _ in records)),
        "removed_middle_empty_bars_total": int(
            sum(st.removed_middle_empty_bars for _, _, st, _ in records)
        ),
        "keep_ratio_median": round(statistics.median(r.keep_ratio for _, r, _, _ in records), 4),
        "token_type_counts": {k: int(v) for k, v in sorted(token_type_counts.items())},
        "elapsed_sec": round(time.time() - started, 2),
    }

    data = ProcessedData(
        pieces=pieces,
        tokens=tokens,
        vocab=tokenizer.vocab,
        tokenizer_config=tokenizer.config(),
        splits=splits,
        manifest=manifest,
    )
    data.save(out)

    with (out / "audit.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "name",
                "split",
                "source_notes",
                "kept_notes",
                "keep_ratio",
                "clamped_short_notes",
                "one_step_notes",
                "one_step_ratio",
                "mean_dur_steps",
                "notes_per_bar",
                "dropped_polyphony",
                "merged_duplicates",
                "truncated_overlaps",
                "clamped_long_notes",
                "time_signature",
                "inferred_bpm",
                "bars",
                "anacrusis_beats",
                "removed_leading_bars",
                "removed_middle_empty_bars",
                "grid_fit_before",
                "grid_fit_after",
                "tokens",
            ]
        )
        for name, report, st, ex in records:
            writer.writerow(
                [
                    name,
                    name_to_split.get(name, ""),
                    report.source_notes,
                    report.kept_notes,
                    f"{report.keep_ratio:.4f}",
                    report.clamped_short_notes,
                    ex["one_step_notes"],
                    f"{ex['one_step_ratio']:.4f}",
                    f"{ex['mean_dur_steps']:.3f}",
                    f"{ex['notes_per_bar']:.2f}",
                    report.dropped_polyphony,
                    report.merged_duplicates,
                    report.truncated_overlaps,
                    report.clamped_long_notes,
                    report.time_signature,
                    f"{st.inferred_bpm:.2f}",
                    report.bars,
                    st.anacrusis_beats,
                    st.removed_leading_bars,
                    st.removed_middle_empty_bars,
                    f"{st.grid_fit_before:.4f}",
                    f"{st.grid_fit_after:.4f}",
                    len(tokens[name]),
                ]
            )

    print(f"[ok] POP909 处理完成：{len(pieces)} 首成功 / {len(failures)} 首失败 → {out}")
    print(
        f"     vocab={vocab_size}  total_tokens={manifest['total_tokens']:,}  "
        f"median={manifest['tokens_median']:,}  max={manifest['tokens_max']:,}"
    )
    print(
        "     splits: " + "  ".join(f"{k}={len(v)}" for k, v in splits.items())
    )
    print(
        f"     1格极短音：clamped_short={manifest['clamped_short_notes']:,} "
        f"({manifest['clamped_short_ratio']:.2%}) | "
        f"全部1格音={manifest['one_step_notes']:,} ({manifest['one_step_note_ratio']:.2%})"
    )
    print(
        f"     平均音符时值={manifest['mean_duration_steps']:.3f} 格"
        f"（中位数 {manifest['median_duration_steps']:.1f} 格） | "
        f"平均每小节密度={manifest['mean_notes_per_bar']:.2f} 音符/小节"
        f"（全局 {manifest['global_notes_per_bar']:.2f}）"
    )
    print(f"     拍号分布：{manifest['time_signature_counts']}")
    print(
        f"     beat_midi.txt 1/16网格贴合率(<0.15格)："
        f"对齐前 mean={manifest['grid_fit_before_mean']:.2%} / median={manifest['grid_fit_before_median']:.2%}"
        f" → 对齐后 mean={manifest['grid_fit_after_mean']:.2%} / median={manifest['grid_fit_after_median']:.2%}"
    )
    print(
        f"     空小节压缩：移除曲首 {manifest['removed_leading_bars_total']} 小节，"
        f"压缩曲中超长休止 {manifest['removed_middle_empty_bars_total']} 小节 | "
        f"耗时 {manifest['elapsed_sec']}s"
    )
    if failures:
        print(f"     [!] 失败示例: {failures[:5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
