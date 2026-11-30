"""对比两份评估报告（都带参考集），生成带 |Δ| 的对照表。

    python scripts/compare_runs.py --scratch reports/scratch_v2/report.json \
        --pretrained reports/ft_v2/report.json --out docs/tables/pretrain_vs_scratch.md

为什么要脚本化：手写"谁更接近参考"很容易出错——上一版就把两行判反了。
这里统一用 |model − ref| 比较，并把差值打印出来，避免再靠印象下结论。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

METRICS: List[Tuple[str, str, bool]] = [
    ("test NLL", "nll", True),
    ("小二度/大七度占比", "harsh_interval_rate", True),
    ("相邻小节相似度", "bar_similarity", False),
    ("动机复用", "motif_reuse", False),
    ("重复率", "repetition_rate", False),
    ("压缩率", "compression_ratio", True),
    ("节奏一致性", "groove_consistency", False),
    ("调内音比例", "scale_consistency", False),
    ("调性强度", "key_strength", False),
    ("音级熵", "pitch_class_entropy", False),
    ("每小节音符数", "notes_per_bar", True),
    ("平均时值（格）", "mean_duration_steps", True),
    ("时值熵", "duration_entropy", True),
    ("平均复调", "mean_polyphony", True),
]


def load(path: str) -> Dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    model = dict(data["sets"]["model"])
    model["nll"] = data["head"]["test_likelihood"]["nll"]
    return {"model": model, "ref": data["sets"]["reference"], "head": data["head"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--title", default="预训练 vs 从零")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    a = load(args.scratch)
    b = load(args.pretrained)
    ref = b["ref"]

    lines = [f"### {args.title}\n"]
    lines.append("| 指标 | 参考 | 从零训练 | 预训练→微调 | Δ(从零) | Δ(预训练) | 更接近参考 |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    counts = {"从零": 0, "预训练": 0, "持平": 0}
    for label, key, lower_better in METRICS:
        if key == "nll":
            va = a["model"]["nll"]
            vb = b["model"]["nll"]
            lines.append(
                f"| {label} ↓ | — | {va:.3f} | **{vb:.3f}** | — | — | 预训练 |"
            )
            counts["预训练"] += 1
            continue
        r = ref[key]
        va = a["model"][key]
        vb = b["model"][key]
        da, db = abs(va - r), abs(vb - r)
        closer = "从零" if da < db - 1e-9 else ("预训练" if db < da - 1e-9 else "持平")
        counts[closer] += 1
        star_a = "**" if closer == "从零" else ""
        star_b = "**" if closer == "预训练" else ""
        lines.append(
            f"| {label} | {r:.3f} | {star_a}{va:.3f}{star_a} | {star_b}{vb:.3f}{star_b} | "
            f"{da:.3f} | {db:.3f} | {closer} |"
        )
    lines.append("")
    lines.append(
        f"**合计**：从零更近 {counts['从零']} 项，预训练更近 {counts['预训练']} 项，持平 {counts['持平']} 项。"
    )
    lines.append("")
    lines.append(f"（采样：temperature={b['head']['sampling']['temperature']}, top_p={b['head']['sampling']['top_p']}；"
                 f"评估曲目 {b['head']['n_pieces']} 首）")
    text = "\n".join(lines)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
