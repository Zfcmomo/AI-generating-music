"""把 metrics.jsonl 画成训练曲线（train loss / val NLL / 学习率）。

    python scripts/plot_curves.py --run runs/gate200 --out reports/gate200/curves.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run 目录（含 metrics.jsonl）")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    run = Path(args.run)
    rows = [
        json.loads(line)
        for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train = [(r["step"], r["loss"]) for r in rows if "loss" in r]
    val = [(r["step"], r["nll"]) for r in rows if r.get("split") == "val"]
    lr = [(r["step"], r["lr"]) for r in rows if "lr" in r]

    out = Path(args.out or run / "curves.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), facecolor="#fbfaf7")
    ax = axes[0]
    ax.set_facecolor("#fbfaf7")
    if train:
        ax.plot(*zip(*train), color="#2f6fb3", lw=1.4, label="train loss (50-step mean)")
    if val:
        ax.plot(*zip(*val), color="#c05621", lw=1.8, marker="o", ms=4, label="val NLL")
        best = min(val, key=lambda item: item[1])
        ax.scatter([best[0]], [best[1]], color="#c05621", zorder=5)
        ax.annotate(f"best {best[1]:.3f}", best, textcoords="offset points", xytext=(6, 8), fontsize=8)
    ax.set_xlabel("step")
    ax.set_ylabel("cross entropy (nats)")
    ax.set_title("learning curve", fontsize=10, loc="left")
    ax.grid(color="#e6e2d8", lw=0.5)
    ax.legend(fontsize=8, frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax = axes[1]
    ax.set_facecolor("#fbfaf7")
    if lr:
        ax.plot(*zip(*lr), color="#4a7c59", lw=1.4)
    ax.set_xlabel("step")
    ax.set_ylabel("learning rate")
    ax.set_title("warmup + cosine", fontsize=10, loc="left")
    ax.grid(color="#e6e2d8", lw=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
