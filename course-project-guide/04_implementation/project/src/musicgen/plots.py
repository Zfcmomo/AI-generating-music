"""画图：钢琴卷帘与指标对比。用无界面后端，服务器/CI 上也能跑。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .midi_io import Piece  # noqa: E402

__all__ = ["piano_roll", "piano_roll_compare", "metric_bars"]

_CHORD_COLORS = "#2f6fb3"
_BG = "#fbfaf7"


def piano_roll(piece: Piece, path: str | Path, *, title: str = "", max_bars: int = 64) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not piece.notes:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.text(0.5, 0.5, "empty", ha="center", va="center")
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        return path

    step = max(1, piece.ppq // 4)
    bar_ticks = piece.ppq * 4
    limit = bar_ticks * max_bars
    fig, ax = plt.subplots(figsize=(12, 3.6), facecolor=_BG)
    ax.set_facecolor(_BG)
    for note in piece.notes:
        if note.start > limit:
            continue
        start = note.start / step
        width = max(0.6, note.duration / step)
        ax.add_patch(
            plt.Rectangle(
                (start, note.pitch - 0.4), width, 0.8,
                facecolor=_CHORD_COLORS, edgecolor="none", alpha=0.55 + 0.4 * note.velocity / 127,
            )
        )
    beats = piece.ppq / step
    for bar in range(0, min(max_bars, int(piece.duration_ticks / bar_ticks) + 1)):
        x = bar * bar_ticks / step
        ax.axvline(x, color="#c9c4b8", lw=0.6, zorder=0)
    ax.set_xlim(0, min(limit, piece.duration_ticks + bar_ticks) / step)
    ax.set_ylim(20, 109)
    ax.set_xlabel(f"time (1/{int(4 / (step / piece.ppq))} note steps)")
    ax.set_ylabel("MIDI pitch")
    ax.set_title(title or piece.name, fontsize=10, loc="left")
    ax.grid(axis="y", color="#e6e2d8", lw=0.4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def piano_roll_compare(
    pieces: Sequence[tuple], path: str | Path, *, max_bars: int = 32
) -> Path:
    """上下堆叠多个 Piece 的卷帘，用于"参考 vs 生成"直观对比。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, len(pieces))
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.6 * n), facecolor=_BG, squeeze=False)
    for ax, (title, piece) in zip(axes[:, 0], pieces):
        ax.set_facecolor(_BG)
        step = max(1, piece.ppq // 4)
        for note in piece.notes:
            if note.start > piece.ppq * 4 * max_bars:
                continue
            ax.add_patch(
                plt.Rectangle(
                    (note.start / step, note.pitch - 0.4),
                    max(0.6, note.duration / step),
                    0.8,
                    facecolor=_CHORD_COLORS,
                    edgecolor="none",
                    alpha=0.55 + 0.4 * note.velocity / 127,
                )
            )
        ax.set_ylim(20, 109)
        ax.set_xlim(0, piece.ppq * 4 * max_bars / step)
        ax.set_title(title, fontsize=9, loc="left")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


METRICS_TO_PLOT = [
    "pitch_class_entropy",
    "scale_consistency",
    "groove_consistency",
    "duration_entropy",
    "empty_beat_rate",
    "repetition_rate",
    "motif_reuse",
    "chord_rate",
]


def metric_bars(sets: Dict[str, Dict[str, float]], path: str | Path) -> Path:
    """分组柱状图：每个指标下对比多个集合的均值。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [m for m in METRICS_TO_PLOT if any(m in values for values in sets.values())]
    if not names:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "no metrics", ha="center")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path
    methods = list(sets)
    x = np.arange(len(names))
    width = 0.8 / max(1, len(methods))
    fig, ax = plt.subplots(figsize=(12, 3.4), facecolor=_BG)
    ax.set_facecolor(_BG)
    palette = ["#2f6fb3", "#c05621", "#4a7c59", "#8a5a9e", "#a0a0a0"]
    for i, method in enumerate(methods):
        values = [sets[method].get(m, 0.0) for m in names]
        ax.bar(x + i * width, values, width, label=method, color=palette[i % len(palette)], alpha=0.9)
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.legend(fontsize=8, frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
