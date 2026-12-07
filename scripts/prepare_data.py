"""数据准备：MIDI → 规范化 Piece → token 序列 → 落盘 + 审计表。

用法：
    python scripts/prepare_data.py --config configs/remi_small.yaml
    python scripts/prepare_data.py --config configs/remi_small.yaml --tokenizer tsd --out data/processed_tsd

产出（默认 data/processed/）：
    tokens.npz        所有曲目的 token 序列（按曲名索引，压缩存储）
    vocab.json        词表（token 字符串 + 语义类型，可人工审阅）
    tokenizer.json    tokenizer 超参快照（训练/推理必须与数据一致）
    splits.json       按曲目划分的 train/val/test
    pieces.json       规范化后的 Piece（评估时作为参考分布与"真值"）
    manifest.json     全局统计
    audit.csv         逐曲数据质量报告（丢弃/合并/截断计数）
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.config import load_config  # noqa: E402
from musicgen.dataset import ProcessedData, piece_split  # noqa: E402
from musicgen.events import normalize_piece  # noqa: E402
from musicgen.midi_io import read_smf  # noqa: E402
from musicgen.tokenizer import REMITokenizer, TSDTokenizer  # noqa: E402


def build_tokenizer(cfg):
    common = dict(
        steps_per_beat=cfg.data.steps_per_beat,
        ppq=cfg.data.ppq,
        use_velocity=cfg.tokenizer.use_velocity,
        max_duration=cfg.tokenizer.max_duration,
        pitch_lo=cfg.data.pitch_lo,
        pitch_hi=cfg.data.pitch_hi,
    )
    if cfg.tokenizer.name == "remi":
        return REMITokenizer(
            **common,
            use_tempo=cfg.tokenizer.use_tempo,
            use_timesig=cfg.tokenizer.use_timesig,
            max_positions=cfg.tokenizer.max_positions,
        )
    if cfg.tokenizer.name == "tsd":
        return TSDTokenizer(**common, max_shift=cfg.tokenizer.max_shift)
    raise ValueError(f"未知 tokenizer: {cfg.tokenizer.name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/remi_small.yaml")
    parser.add_argument("--tokenizer", default=None, help="覆盖配置里的 tokenizer 方案")
    parser.add_argument("--out", default=None, help="覆盖输出目录")
    parser.add_argument("--limit", type=int, default=0, help="仅调试用：只处理前 N 首")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.tokenizer:
        cfg.tokenizer.name = args.tokenizer
    out_dir = Path(args.out or cfg.data.processed_dir)
    files = sorted(glob.glob(str(Path(cfg.data.midi_dir) / "*.mid")))
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"[x] 在 {cfg.data.midi_dir} 下没有找到 .mid 文件")
        return 1

    tokenizer = build_tokenizer(cfg)
    pieces: Dict[str, object] = {}
    tokens: Dict[str, List[int]] = {}
    reports = []
    failures = []
    started = time.time()
    for path in files:
        name = Path(path).stem
        try:
            raw = read_smf(path)
            piece, report = normalize_piece(
                raw,
                target_ppq=cfg.data.ppq,
                steps_per_beat=cfg.data.steps_per_beat,
                pitch_lo=cfg.data.pitch_lo,
                pitch_hi=cfg.data.pitch_hi,
                max_polyphony=cfg.data.max_polyphony,
            )
        except Exception as exc:  # 单文件失败不应该让整个流程挂掉
            failures.append((name, repr(exc)))
            continue
        if not piece.notes:
            failures.append((name, "no notes after normalization"))
            continue
        encoded_tokens = tokenizer.encode(piece)
        if len(encoded_tokens) < cfg.data.min_piece_tokens:
            failures.append((name, f"too few tokens: {len(encoded_tokens)}"))
            continue
        piece.name = name
        report.name = name
        pieces[name] = piece
        tokens[name] = encoded_tokens
        reports.append(report)

    if not pieces:
        print("[x] 没有可用曲目")
        return 1

    splits = piece_split(
        list(pieces), cfg.data.val_ratio, cfg.data.test_ratio, seed=cfg.run.seed
    )
    lengths = [len(t) for t in tokens.values()]
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "midi_dir": cfg.data.midi_dir,
        "n_pieces": len(pieces),
        "n_failures": len(failures),
        "failures": failures,
        "total_tokens": int(sum(lengths)),
        "tokens_median": int(statistics.median(lengths)),
        "tokens_max": int(max(lengths)),
        "vocab_size": tokenizer.vocab.size,
        "tokenizer": tokenizer.name,
        "steps_per_beat": cfg.data.steps_per_beat,
        "ppq": cfg.data.ppq,
        "seq_len": cfg.data.seq_len,
        "stride": cfg.data.stride,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "elapsed_sec": round(time.time() - started, 2),
        "token_type_counts": {
            t: sum(1 for n in tokens.values() for tid in n if tokenizer.vocab.token_types[tid] == t)
            for t in sorted(set(tokenizer.vocab.token_types))
        },
    }

    data = ProcessedData(
        pieces=pieces,
        tokens=tokens,
        vocab=tokenizer.vocab,
        tokenizer_config=tokenizer.config(),
        splits=splits,
        manifest=manifest,
    )
    data.save(out_dir)

    with (out_dir / "audit.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "name", "source_ppq", "source_notes", "kept_notes", "keep_ratio",
                "dropped_out_of_range", "dropped_zero_length", "merged_duplicates",
                "truncated_overlaps", "dropped_polyphony", "clamped_long_notes",
                "tempo_changes", "main_bpm", "time_signature", "bars", "tokens",
            ]
        )
        for report in reports:
            writer.writerow(
                [
                    report.name, report.source_ppq, report.source_notes, report.kept_notes,
                    f"{report.keep_ratio:.3f}", report.dropped_out_of_range,
                    report.dropped_zero_length, report.merged_duplicates,
                    report.truncated_overlaps, report.dropped_polyphony,
                    report.clamped_long_notes, report.tempo_changes, f"{report.main_bpm:.1f}",
                    report.time_signature, report.bars, len(tokens[report.name]),
                ]
            )

    print(f"[ok] {len(pieces)} 首曲目 → {out_dir}")
    print(f"     vocab={tokenizer.vocab.size}  total_tokens={manifest['total_tokens']:,}  "
          f"median={manifest['tokens_median']}  max={manifest['tokens_max']}")
    print(f"     splits: " + "  ".join(f"{k}={len(v)}" for k, v in splits.items()))
    keep = statistics.median(r.keep_ratio for r in reports)
    print(f"     音符保留率中位数={keep:.3f}  tempo变化>10的文件={sum(1 for r in reports if r.tempo_changes > 10)}")
    if failures:
        print(f"     [!] 跳过 {len(failures)} 个文件: {failures[:3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
