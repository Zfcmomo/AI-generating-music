"""接缝指标：只看「接上之后那两小节」与「接之前那两小节」。

    python scripts/measure_seam.py --group reports/groups/ft/free --group reports/groups/ft/skeleton \
        --json reports/groups/seam.json --md reports/groups/seam.md

每组 MIDI 都是**整曲时间轴**（prompt + 续写），所以接缝位置直接取 manifest 里的
``seam_tick``，不需要再重建 prompt。

两个关键口径：

- 分子分母都按**整数小节**算（``window_bars`` 由 ``generate_groups.py`` 写进 manifest），
  不再用「最后一个音的结束时刻」反推长度 —— 那会让分母随音尾浮动；
- 「自然比」是同一首真曲在接缝之后同样多小节的变化量，人写的东西本来就会变密变稀。
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.midi_io import read_smf  # noqa: E402

WINDOW_BARS = 2


def _bar_stats(piece, *, start_tick: int, bars: int, bar_ticks: int, step: int) -> Dict:
    """统计 [start_tick, start_tick + bars*bar_ticks) 内的密度/时值/同时发声数。

    只按**起音**落窗，分母固定为 ``bars``（不随音尾变化）。
    """
    lo, hi = start_tick, start_tick + bars * bar_ticks
    notes = [n for n in piece.notes if lo <= n.start < hi]
    if not notes:
        return {"notes": 0, "notes_per_bar": 0.0, "mean_duration_steps": 0.0, "sounding_polyphony": 0.0}
    durations = [n.duration // step for n in notes]
    # 同时发声音数：逐格累加（与 metrics 里的 mean_polyphony「每起音点数」不是一回事）
    grid = [0] * max(1, bars * (bar_ticks // step))
    for note in notes:
        first = max(0, (note.start - lo) // step)
        last = min(len(grid), (note.start + note.duration - lo) // step)
        for slot in range(first, max(first + 1, last)):
            grid[slot] += 1
    return {
        "notes": len(notes),
        "notes_per_bar": round(len(notes) / bars, 2),
        "mean_duration_steps": round(sum(durations) / len(durations), 2),
        "sounding_polyphony": round(sum(grid) / max(1, len(grid)), 2),
    }


def _ratio(after: float, before: float) -> Optional[float]:
    if not before:
        return None
    return round(after / before, 3)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", action="append", required=True, help="生成组目录（含 manifest.json）")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--window-bars", type=int, default=WINDOW_BARS)
    parser.add_argument("--json", default=None)
    parser.add_argument("--md", default=None)
    args = parser.parse_args()

    data = ProcessedData.load(args.data)
    results: List[Dict] = []

    for group_dir in args.group:
        path = Path(group_dir)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        label = f"{path.parent.name}/{manifest.get('condition', path.name)}"
        for entry in manifest.get("pieces", []):
            name = entry["name"]
            source = data.pieces.get(name)
            midi = path / (entry.get("file") or f"{name}.mid")
            if source is None or not midi.exists():
                continue
            piece = read_smf(midi)
            step = max(1, piece.ppq // 4)
            seam = int(entry["seam_tick"])
            bar_ticks = int(entry["bar_ticks"])
            window_bars = int(entry.get("window_bars") or 1)
            bars = min(args.window_bars, window_bars)

            before = _bar_stats(
                piece, start_tick=seam - bars * bar_ticks, bars=bars, bar_ticks=bar_ticks, step=step
            )
            after = _bar_stats(piece, start_tick=seam, bars=bars, bar_ticks=bar_ticks, step=step)
            natural = _bar_stats(
                source, start_tick=seam, bars=bars, bar_ticks=bar_ticks, step=step
            )
            whole_prompt = _bar_stats(
                piece,
                start_tick=0,
                bars=int(entry["prompt_bars"]),
                bar_ticks=bar_ticks,
                step=step,
            )
            whole_cont = _bar_stats(
                piece, start_tick=seam, bars=window_bars, bar_ticks=bar_ticks, step=step
            )

            results.append(
                {
                    "group": label,
                    "name": name,
                    "bars": bars,
                    "seam_seconds": round(seam * 60.0 / (float(entry["bpm"]) * piece.ppq), 3),
                    "before": before,
                    "after": after,
                    "natural": natural,
                    "ratio": {
                        "notes_per_bar": _ratio(after["notes_per_bar"], before["notes_per_bar"]),
                        "mean_duration_steps": _ratio(
                            after["mean_duration_steps"], before["mean_duration_steps"]
                        ),
                        "sounding_polyphony": _ratio(
                            after["sounding_polyphony"], before["sounding_polyphony"]
                        ),
                    },
                    "natural_ratio": {
                        "notes_per_bar": _ratio(natural["notes_per_bar"], before["notes_per_bar"]),
                        "mean_duration_steps": _ratio(
                            natural["mean_duration_steps"], before["mean_duration_steps"]
                        ),
                    },
                    "whole": {
                        "prompt_notes_per_bar": whole_prompt["notes_per_bar"],
                        "cont_notes_per_bar": whole_cont["notes_per_bar"],
                        "ratio_notes_per_bar": _ratio(
                            whole_cont["notes_per_bar"], whole_prompt["notes_per_bar"]
                        ),
                    },
                }
            )

    summary: Dict[str, Dict] = {}
    for label in sorted({r["group"] for r in results}):
        rows = [r for r in results if r["group"] == label]

        def spread(key: str, natural: bool = False) -> Dict[str, float]:
            values = []
            for row in rows:
                ratio = (row["natural_ratio"] if natural else row["ratio"]).get(key)
                if ratio and ratio > 0:
                    values.append(abs(math.log2(ratio)))
            if not values:
                return {}
            values.sort()
            return {
                "n": len(values),
                "median": round(statistics.median(values), 3),
                "p90": round(values[min(len(values) - 1, int(round(0.9 * (len(values) - 1))))], 3),
                "max": round(values[-1], 3),
            }

        whole = [
            abs(math.log2(r["whole"]["ratio_notes_per_bar"]))
            for r in rows
            if r["whole"]["ratio_notes_per_bar"]
        ]
        summary[label] = {
            "pieces": len(rows),
            "seam_notes_per_bar_spread": spread("notes_per_bar"),
            "seam_duration_spread": spread("mean_duration_steps"),
            "seam_polyphony_spread": spread("sounding_polyphony"),
            "natural_notes_per_bar_spread": spread("notes_per_bar", natural=True),
            "natural_duration_spread": spread("mean_duration_steps", natural=True),
            "whole_segment_notes_per_bar_spread": {
                "n": len(whole),
                "median": round(statistics.median(whole), 3) if whole else None,
                "max": round(max(whole), 3) if whole else None,
            },
        }

    payload = {"window_bars": args.window_bars, "summary": summary, "rows": results}
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[json] {args.json}")

    print(f"\n逐曲接缝（前 {args.window_bars} 小节 → 后 {args.window_bars} 小节，分母固定）")
    print(f"{'组':14s} {'曲目':30s} {'前':>6s} {'后':>6s} {'比':>6s} {'自然比':>7s} {'整段比':>7s}")
    for row in results:
        ratio = row["ratio"]["notes_per_bar"]
        natural = row["natural_ratio"]["notes_per_bar"]
        whole = row["whole"]["ratio_notes_per_bar"]
        print(
            f"{row['group']:14s} {row['name'][:28]:30s} "
            f"{row['before']['notes_per_bar']:6.2f} {row['after']['notes_per_bar']:6.2f} "
            f"{(f'{ratio:.2f}' if ratio else '-'):>6s} {(f'{natural:.2f}' if natural else '-'):>7s} "
            f"{(f'{whole:.2f}' if whole else '-'):>7s}"
        )

    print("\n汇总（|log2(续写/前奏)| 越小越接近前奏；自然比 = 真曲同样位置的波动量级）")
    for label, info in summary.items():
        seam = info["seam_notes_per_bar_spread"]
        natural = info["natural_notes_per_bar_spread"]
        whole = info["whole_segment_notes_per_bar_spread"]
        print(
            f"  {label:14s} 接缝中位 {seam.get('median')} / p90 {seam.get('p90')} / max {seam.get('max')}"
            f"  |  自然中位 {natural.get('median')} / p90 {natural.get('p90')}"
            f"  |  整段中位 {whole.get('median')}"
        )

    if args.md:
        lines = [
            "# 接缝指标（逐曲配对，分母固定）",
            "",
            f"窗口：续写最初 {args.window_bars} 个**完整**小节 vs 前奏最后 {args.window_bars} 个完整小节；"
            "「自然比」是真曲在同样位置的变化。",
            "",
            "| 组 | 曲目 | 前(音/小节) | 后(音/小节) | 比 | 自然比 | 整段比 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in results:
            lines.append(
                f"| {row['group']} | {row['name']} | {row['before']['notes_per_bar']} | "
                f"{row['after']['notes_per_bar']} | {row['ratio']['notes_per_bar']} | "
                f"{row['natural_ratio']['notes_per_bar']} | {row['whole']['ratio_notes_per_bar']} |"
            )
        lines += [
            "",
            "## 汇总",
            "",
            "| 组 | 接缝\\|log2\\| 中位 | p90 | max | 自然中位 | 整段中位 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for label, info in summary.items():
            seam = info["seam_notes_per_bar_spread"]
            natural = info["natural_notes_per_bar_spread"]
            whole = info["whole_segment_notes_per_bar_spread"]
            lines.append(
                f"| {label} | {seam.get('median')} | {seam.get('p90')} | {seam.get('max')} | "
                f"{natural.get('median')} | {whole.get('median')} |"
            )
        Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[md] {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
