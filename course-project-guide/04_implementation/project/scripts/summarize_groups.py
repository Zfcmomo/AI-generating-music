"""把各生成组在同一试听窗口上的指标并排算出来（含「真曲后续」参照）。

    python scripts/summarize_groups.py --group reports/groups/ft/free \
        --group reports/groups/ft/skeleton --json reports/groups/summary.json

窗口来自 manifest：``[seam_tick, seam_tick + window_ticks)``，分母固定为
``window_bars``（**不**由最后音尾反推）。所以「音/小节」不会再因为一个音拖到窗外
而变小或变大 —— 上一版正是这样把 8 小节算成 9 小节的。

两处命名也在这写清楚：

- ``onset_polyphony`` = ``metrics.mean_polyphony``：每个**起音点**上同时起几个音，
  不是「时间平均的同时发声音数」（后者见 ``measure_seam.py`` 的 ``sounding_polyphony``）；
- ``harsh_interval_rate`` 只比较**同一起音**的音高对，应理解为「小二度/大七度同击比例」，
  不是全部和声质量。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.metrics import PieceFeatures, compute_metrics  # noqa: E402
from musicgen.midi_io import Note, Piece, read_smf  # noqa: E402

EXTRA_METRICS = ["harsh_interval_rate", "scale_consistency", "pitch_class_entropy"]
COLUMNS = ["notes_per_bar", "mean_duration_steps", "onset_polyphony"] + EXTRA_METRICS


def _window(notes, seam: int, window_ticks: int, step: int):
    """取起音落在窗口内的音，平移到 0，返回 (piece, 音数, 平均时值格)。"""
    picked = [n for n in notes if seam <= n.start < seam + window_ticks]
    shifted = [
        Note(n.pitch, n.start - seam, min(n.duration, seam + window_ticks - n.start), n.velocity, n.channel)
        for n in picked
    ]
    piece = Piece(notes=shifted, ppq=480, tempos=[], time_signatures=[])
    durations = [n.duration // step for n in picked]
    return piece, len(picked), (sum(durations) / len(durations) if durations else 0.0)


def _row(label: str, notes, *, seam: int, window_ticks: int, window_bars: int, step: int):
    piece, count, mean_duration = _window(notes, seam, window_ticks, step)
    piece.ppq = 480
    from musicgen.midi_io import TempoChange, TimeSignature

    piece.tempos = [TempoChange(0, 500_000)]
    piece.time_signatures = [TimeSignature(0, 4, 4)]
    metrics = compute_metrics(PieceFeatures(piece))
    row = {
        "group": label,
        "notes": count,
        "notes_per_bar": round(count / window_bars, 3),
        "mean_duration_steps": round(mean_duration, 3),
        "onset_polyphony": round(metrics["mean_polyphony"], 3),
    }
    for key in EXTRA_METRICS:
        row[key] = round(float(metrics[key]), 3)
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", action="append", required=True)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    data = ProcessedData.load(args.data)
    rows = []
    natural_notes = None
    natural_step = 120

    for group_dir in args.group:
        path = Path(group_dir)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        label = f"{path.parent.name}/{manifest.get('condition', path.name)}"
        per_piece = []
        natural_rows = []
        for entry in manifest.get("pieces", []):
            midi = path / (entry.get("file") or f"{entry['name']}.mid")
            source = data.pieces.get(entry["name"])
            if not midi.exists() or source is None:
                continue
            piece = read_smf(midi)
            step = max(1, piece.ppq // 4)
            natural_step = step
            per_piece.append(
                _row(
                    label,
                    piece.notes,
                    seam=int(entry["seam_tick"]),
                    window_ticks=int(entry["window_ticks"]),
                    window_bars=int(entry["window_bars"]),
                    step=step,
                )
            )
            natural_rows.append(
                _row(
                    "natural",
                    source.notes,
                    seam=int(entry["seam_tick"]),
                    window_ticks=int(entry["window_ticks"]),
                    window_bars=int(entry["window_bars"]),
                    step=step,
                )
            )
        if not per_piece:
            continue
        row = {"group": label, "pieces": len(per_piece)}
        for key in COLUMNS:
            row[key] = round(statistics.mean(item[key] for item in per_piece), 3)
        rows.append(row)
        if natural_notes is None:
            natural_notes = natural_rows

    if natural_notes:
        natural = {"group": "真曲后续", "pieces": len(natural_notes)}
        for key in COLUMNS:
            natural[key] = round(statistics.mean(item[key] for item in natural_notes), 3)
    else:
        natural = None

    header = f"{'组':16s} " + " ".join(f"{k[:13]:>14s}" for k in COLUMNS)
    print(header)
    if natural:
        print(f"{'真曲后续':16s} " + " ".join(f"{natural[k]:14.3f}" for k in COLUMNS))
    for row in rows:
        print(f"{row['group']:16s} " + " ".join(f"{row[k]:14.3f}" for k in COLUMNS))

    if args.json:
        Path(args.json).write_text(
            json.dumps({"columns": COLUMNS, "natural": natural, "rows": rows}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[json] {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
