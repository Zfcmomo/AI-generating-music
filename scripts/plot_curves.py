"""Plot training curves (train loss / val NLL / learning rate) from metrics.jsonl.

The CLI is intentionally small and backward compatible:

    python scripts/plot_curves.py --run runs/gate200 --out reports/gate200/curves.png

When both ``config.json`` and ``run_summary.json`` are present in ``--run``, a
secondary epoch axis is added on top of both panels:

    steps_per_epoch = train_windows / (batch_size * grad_accum)

If either file is missing (or malformed), the script silently falls back to a
pure step axis.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# Muted, colour-blind-safe publication palette.
BLUE = "#1f5a99"
VERMILION = "#c84b31"
SAGE = "#2e7d5b"
SLATE = "#5c677d"
AMBER = "#d9822b"
BG = "#fcfbf9"
INK = "#2b2f36"
MUTED = "#4a4f57"
GRID = "#e7e1d6"
SPINE = "#b9b2a6"


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.85)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8.2, width=0.7, length=3)


def _load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def epoch_scale(run: Path) -> Optional[float]:
    """Return steps per epoch, or None when the metadata is unavailable."""
    cfg = _load_json(run / "config.json")
    summary = _load_json(run / "run_summary.json")
    if cfg is None or summary is None:
        return None
    try:
        batch_size = int(cfg["train"]["batch_size"])
        grad_accum = int(cfg["train"].get("grad_accum", 1) or 1)
        train_windows = int(summary["train_windows"])
        steps_per_epoch = train_windows / (batch_size * grad_accum)
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if not math.isfinite(steps_per_epoch) or steps_per_epoch <= 0:
        return None
    return steps_per_epoch


def add_epoch_axis(ax: plt.Axes, steps_per_epoch: float) -> plt.Axes:
    """Attach a clean secondary epoch axis to the top of ``ax``."""
    sec = ax.secondary_xaxis(
        "top",
        functions=(lambda step: step / steps_per_epoch, lambda epoch: epoch * steps_per_epoch),
    )
    sec.set_xlabel("epoch", fontsize=8.6, color=MUTED, labelpad=4)
    sec.tick_params(colors=MUTED, labelsize=7.8, width=0.7, length=3, pad=2)
    sec.spines["top"].set_color(SPINE)
    sec.spines["top"].set_linewidth(0.8)
    sec.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, prune=None))
    return sec


def _best_annotation(ax: plt.Axes, best_step: float, best_nll: float, x_max: float,
                     steps_per_epoch: Optional[float]) -> None:
    if steps_per_epoch:
        text = (
            f"best {best_nll:.3f} @ {best_step:g} "
            f"({best_step / steps_per_epoch:.1f} ep)"
        )
    else:
        text = f"best {best_nll:.3f} @ {best_step:g}"
    # Place callout above the lowest val NLL point so it never collides with x-axis ticks.
    if x_max > 0 and best_step > 0.72 * x_max:
        xytext = (-14, 34)
        ha = "right"
    else:
        xytext = (14, 34)
        ha = "left"
    ax.annotate(
        text,
        xy=(best_step, best_nll),
        xycoords="data",
        xytext=xytext,
        textcoords="offset points",
        ha=ha,
        va="bottom",
        fontsize=7.4,
        color=INK,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=BG, edgecolor="#ded7c9", linewidth=0.6),
        arrowprops=dict(arrowstyle="-", color=SLATE, linewidth=0.7, shrinkA=2, shrinkB=3),
        annotation_clip=True,
        zorder=6,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot training curves from metrics.jsonl")
    parser.add_argument("--run", required=True, help="run directory (contains metrics.jsonl)")
    parser.add_argument("--out", default=None, help="output PNG (default: <run>/curves.png)")
    args = parser.parse_args()

    run = Path(args.run)
    rows = [
        json.loads(line)
        for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train: Sequence[Tuple[float, float]] = [(r["step"], r["loss"]) for r in rows if "loss" in r]
    val: Sequence[Tuple[float, float]] = [(r["step"], r["nll"]) for r in rows if r.get("split") == "val"]
    lr: Sequence[Tuple[float, float]] = [(r["step"], r["lr"]) for r in rows if "lr" in r]

    if not train and not val:
        print(f"no loss/nll records in {run / 'metrics.jsonl'}", file=sys.stderr)
        return 1

    steps_per_epoch = epoch_scale(run)
    out = Path(args.out or run / "curves.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "axes.titlesize": 10.0,
            "axes.labelsize": 8.8,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.fontsize": 7.6,
            "savefig.dpi": 220,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), facecolor=BG)

    # ---- left panel: train loss + validation NLL -------------------------
    ax = axes[0]
    _style_axis(ax)
    x_max = max([s for s, _ in train] + [s for s, _ in val])
    if train:
        ax.plot(
            [p[0] for p in train],
            [p[1] for p in train],
            color=BLUE,
            lw=1.25,
            alpha=0.55,
            linestyle=(0, (4.5, 2.2)),
            label="train loss (50-step mean)",
            zorder=2,
        )
    if val:
        ax.plot(
            [p[0] for p in val],
            [p[1] for p in val],
            color=VERMILION,
            lw=1.9,
            marker="o",
            ms=4.4,
            mfc=BG,
            mew=1.3,
            label="val NLL",
            zorder=4,
        )
        best = min(val, key=lambda item: item[1])
        ax.scatter([best[0]], [best[1]], s=64, facecolor=AMBER, edgecolor=BG, linewidth=1.1, zorder=5)
        _best_annotation(ax, best[0], best[1], x_max, steps_per_epoch)

    ax.set_xlabel("Optimization step", labelpad=5)
    ax.set_ylabel("Cross-entropy (nats)", labelpad=6)
    ax.set_title("Training and validation loss", loc="left", color=INK, fontweight="semibold", pad=26)
    ax.set_xlim(left=0)
    ax.legend(loc="upper right", frameon=False, handlelength=2.2, borderaxespad=0.2)
    if steps_per_epoch:
        add_epoch_axis(ax, steps_per_epoch)

    # ---- right panel: learning rate --------------------------------------
    ax = axes[1]
    _style_axis(ax)
    if lr:
        ax.plot([p[0] for p in lr], [p[1] for p in lr], color=SAGE, lw=1.6, zorder=3)
        ax.fill_between(
            [p[0] for p in lr],
            [p[1] for p in lr],
            color=SAGE,
            alpha=0.09,
            linewidth=0,
            zorder=1,
        )
    ax.set_xlabel("Optimization step", labelpad=5)
    ax.set_ylabel("Learning rate", labelpad=6)
    ax.set_title("Warmup + cosine decay", loc="left", color=INK, fontweight="semibold", pad=26)
    ax.set_xlim(left=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.1e}"))
    if steps_per_epoch:
        add_epoch_axis(ax, steps_per_epoch)

    fig.tight_layout()
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
