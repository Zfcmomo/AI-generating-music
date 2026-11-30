"""把 MAESTRO v3 的 MIDI 转成与本项目一致的 REMI 训练数据（预训练用）。

    python scripts/prepare_maestro.py --root data/raw/maestro/maestro-v3.0.0 --out data/processed_maestro

与 `prepare_data.py` 的区别：
    - 数据源是**演奏 MIDI**（Disklavier 录制），音符普遍很短，规范化时把不足一格的音压到一格
      而不是丢弃（`normalize_piece(drop_short_notes=False)` 的默认行为）；
    - 划分直接沿用 MAESTRO 官方的 `split` 列（按**作品**划分，同一作品的不同演奏不会跨集），
      这正好满足我们「按曲目划分」的要求；
    - tokenizer 必须与微调数据完全一致（同一份 config），否则 token id 对不上。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.config import load_config  # noqa: E402
from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.events import normalize_piece  # noqa: E402
from musicgen.midi_io import read_smf  # noqa: E402
from musicgen.tokenizer import REMITokenizer  # noqa: E402

SPLIT_MAP = {"train": "train", "validation": "val", "test": "test"}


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/remi_small.yaml")
    parser.add_argument("--root", default="data/raw/maestro/maestro-v3.0.0")
    parser.add_argument("--out", default="data/processed_maestro")
    parser.add_argument("--limit", type=int, default=0, help="调试：每个 split 只处理前 N 首")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(args.root)
    out = Path(args.out)
    tokenizer = build_tokenizer(cfg)
    vocab_size = tokenizer.vocab.size

    rows = list(csv.DictReader((root / "maestro-v3.0.0.csv").open(encoding="utf-8")))
    by_split: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for row in rows:
        if row["split"] in SPLIT_MAP:
            by_split[SPLIT_MAP[row["split"]]].append(row)
    if args.limit:
        by_split = {k: v[: args.limit] for k, v in by_split.items()}

    pieces: Dict[str, object] = {}
    tokens: Dict[str, List[int]] = {}
    splits: Dict[str, List[str]] = {k: [] for k in ("train", "val", "test")}
    reports = []
    failures = []
    started = time.time()

    for split, split_rows in by_split.items():
        for row in split_rows:
            path = root / row["midi_filename"]
            name = f"{row['canonical_composer']} - {row['canonical_title']} [{path.stem}]"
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
            except Exception as exc:
                failures.append((str(path), repr(exc)))
                continue
            if len(piece.notes) < cfg.data.min_piece_tokens:
                failures.append((str(path), f"too few notes: {len(piece.notes)}"))
                continue
            piece.name = name
            report.name = name
            pieces[name] = piece
            tokens[name] = tokenizer.encode(piece)
            splits[split].append(name)
            reports.append(report)

    if not pieces:
        print("[x] 没有成功解析任何文件")
        return 1

    lengths = [len(t) for t in tokens.values()]
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "MAESTRO v3.0.0 (CC BY-NC-SA 4.0)",
        "n_pieces": len(pieces),
        "n_failures": len(failures),
        "failures": failures[:20],
        "total_tokens": int(sum(lengths)),
        "tokens_median": int(statistics.median(lengths)),
        "tokens_max": int(max(lengths)),
        "vocab_size": vocab_size,
        "tokenizer": tokenizer.name,
        "steps_per_beat": cfg.data.steps_per_beat,
        "ppq": cfg.data.ppq,
        "seq_len": cfg.data.seq_len,
        "stride": cfg.data.stride,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "elapsed_sec": round(time.time() - started, 1),
        "clamped_short_notes": int(sum(r.clamped_short_notes for r in reports)),
        "keep_ratio_median": round(statistics.median(r.keep_ratio for r in reports), 4),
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
            ["name", "source_ppq", "source_notes", "kept_notes", "keep_ratio", "clamped_short_notes",
             "dropped_polyphony", "merged_duplicates", "truncated_overlaps", "tempo_changes", "bars", "tokens"]
        )
        for report in reports:
            writer.writerow(
                [report.name, report.source_ppq, report.source_notes, report.kept_notes,
                 f"{report.keep_ratio:.3f}", report.clamped_short_notes, report.dropped_polyphony,
                 report.merged_duplicates, report.truncated_overlaps, report.tempo_changes,
                 report.bars, len(tokens[report.name])]
            )

    print(f"[ok] {len(pieces)} 首 → {out}")
    print(f"     vocab={vocab_size} total_tokens={manifest['total_tokens']:,} "
          f"median={manifest['tokens_median']} max={manifest['tokens_max']}")
    print(f"     splits: " + "  ".join(f"{k}={len(v)}" for k, v in splits.items()))
    print(f"     音符保留率中位数={manifest['keep_ratio_median']} "
          f"（其中被压成一格的短音 {manifest['clamped_short_notes']:,}）")
    print(f"     耗时 {manifest['elapsed_sec']}s，失败 {len(failures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
