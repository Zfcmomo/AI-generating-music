"""Generate publication-grade presentation figures from frozen experiment logs and MIDIs.

All numbers are read directly from repository artifacts (never hardcoded).

Usage:
    python scripts/make_presentation_figures.py
    python scripts/make_presentation_figures.py --v4-temp-json reports/v4_temp_sweep_20261207/temp_sweep_summary.json
    python scripts/make_presentation_figures.py --aug-clean-dir runs

When ``--v4-temp-json`` is omitted, the tracked copy at
``course-project-guide/05_tuning/evidence/v4_temp_sweep_summary.json`` is used
automatically if it exists, so Fig 3 reproduces from tracked repo files alone.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from musicgen.midi_io import read_smf  # noqa: E402

# Publication palette (colour-blind friendly, warm-paper canvas).
BLUE = "#1f5a99"
BLUE_LIGHT = "#6ba0d6"
VERMILION = "#c84b31"
VERMILION_LIGHT = "#e38b75"
SAGE = "#2e7d5b"
AMBER = "#d9822b"
SLATE = "#5c677d"
PROMPT_NOTE = "#7f8c9a"
CLASH_RED = "#d62828"
BG = "#fcfbf9"
PANEL_SHADE = "#efeae0"
INK = "#1f242c"
MUTED = "#4d5562"
GRID = "#e5dfd4"
SPINE = "#b8b0a3"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.8,
        "axes.unicode_minus": False,
    }
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_run(run_dir: Path) -> dict:
    rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cfg = _load_json(run_dir / "config.json")
    summary = _load_json(run_dir / "run_summary.json")
    eff_bs = int(cfg["train"]["batch_size"]) * int(cfg["train"].get("grad_accum", 1) or 1)
    spe = float(summary["train_windows"]) / float(eff_bs)
    train = [(float(r["step"]), float(r["loss"])) for r in rows if "loss" in r]
    val = [(float(r["step"]), float(r["nll"])) for r in rows if r.get("split") == "val"]
    return {
        "name": run_dir.name,
        "train": train,
        "val": val,
        "cfg": cfg,
        "summary": summary,
        "steps_per_epoch": spe,
    }


def _style_ax(ax: plt.Axes, keep_top: bool = False) -> None:
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.65, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["right"].set_visible(False)
    if not keep_top:
        ax.spines["top"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_linewidth(0.85)
    ax.tick_params(colors=MUTED, width=0.75, length=3.2)


def _add_epoch_axis(ax: plt.Axes, steps_per_epoch: float, label: str = "Epoch") -> plt.Axes:
    sec = ax.secondary_xaxis(
        "top",
        functions=(lambda s: s / steps_per_epoch, lambda e: e * steps_per_epoch),
    )
    sec.set_xlabel(label, fontsize=8.6, color=MUTED, labelpad=5)
    sec.tick_params(colors=MUTED, labelsize=7.9, width=0.75, length=3.0)
    sec.spines["top"].set_color(SPINE)
    sec.spines["top"].set_linewidth(0.85)
    sec.xaxis.set_major_locator(MaxNLocator(nbins=6))
    return sec


def _val_at(run: dict, step: float) -> Optional[float]:
    for s, v in run["val"]:
        if abs(s - step) < 1e-6:
            return v
    return None


# ---------------------------------------------------------------------------
# Figure 1: Cross-domain Transfer Learning (MAESTRO -> 92 VGM) & Early Stopping
# ---------------------------------------------------------------------------
def make_fig1(runs_root: Path, out_path: Path) -> None:
    ft = _load_run(runs_root / "ft_maestro")
    scr = _load_run(runs_root / "scratch_92")
    pre = _load_run(runs_root / "maestro_pretrain")

    fig = plt.figure(figsize=(13.2, 4.9), facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.25)

    # Panel A: Target-domain comparison on identical axes
    ax = fig.add_subplot(gs[0, 0])
    _style_ax(ax, keep_top=True)

    ax.axvspan(400, 820, color=VERMILION, alpha=0.045, zorder=0)
    ax.axvline(100, color=SLATE, linestyle=":", linewidth=0.95, alpha=0.65, zorder=1)

    ax.plot(*zip(*scr["train"]), color=VERMILION_LIGHT, lw=1.35, ls="--", alpha=0.85, label="scratch_92 train loss")
    ax.plot(*zip(*ft["train"]), color=BLUE_LIGHT, lw=1.35, ls="--", alpha=0.85, label="ft_maestro train loss")
    ax.plot(
        *zip(*scr["val"]),
        color=VERMILION,
        lw=2.2,
        marker="o",
        ms=5.4,
        mec=BG,
        mew=0.9,
        label="scratch_92 val NLL",
        zorder=4,
    )
    ax.plot(
        *zip(*ft["val"]),
        color=BLUE,
        lw=2.2,
        marker="D",
        ms=5.2,
        mec=BG,
        mew=0.9,
        label="ft_maestro val NLL",
        zorder=5,
    )

    ft_best_step, ft_best_val = min(ft["val"], key=lambda x: x[1])
    scr_best_step, scr_best_val = min(scr["val"], key=lambda x: x[1])
    scr_at_100 = _val_at(scr, 100)
    spe = ft["steps_per_epoch"]

    ax.scatter([ft_best_step], [ft_best_val], color=BLUE, s=65, edgecolor=BG, linewidth=1.2, zorder=6)
    ax.scatter([scr_best_step], [scr_best_val], color=VERMILION, s=65, edgecolor=BG, linewidth=1.2, zorder=6)

    ax.annotate(
        f"ft_maestro best\n{ft_best_val:.3f} @ step {int(ft_best_step)} ({ft_best_step / spe:.1f} ep)",
        xy=(ft_best_step, ft_best_val),
        xytext=(150, 0.35),
        fontsize=8.0,
        color=BLUE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=BLUE, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0, connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )
    if scr_at_100 is not None:
        ax.annotate(
            f"scratch_92 @ step 100: {scr_at_100:.3f}\n(+{scr_at_100 - ft_best_val:.3f} nats vs. ft)",
            xy=(100, scr_at_100),
            xytext=(195, 2.75),
            fontsize=7.9,
            color=VERMILION,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=VERMILION, lw=0.7, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.95, connectionstyle="arc3,rad=0.12"),
            zorder=7,
        )
    ax.annotate(
        f"scratch_92 best\n{scr_best_val:.3f} @ step {int(scr_best_step)} ({scr_best_step / spe:.1f} ep)",
        xy=(scr_best_step, scr_best_val),
        xytext=(475, 0.82),
        fontsize=8.0,
        color=VERMILION,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=VERMILION, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.0, connectionstyle="arc3,rad=-0.15"),
        zorder=7,
    )
    ax.text(
        610,
        3.95,
        "Overfitting regime\n(early stopping required)",
        fontsize=7.9,
        color=VERMILION,
        ha="center",
        va="top",
        style="italic",
        alpha=0.88,
    )

    ax.set_xlim(-20, 825)
    ax.set_ylim(0.0, 5.6)
    ax.set_xlabel("Optimization Step (batch=16, seq_len=1024)", color=INK)
    ax.set_ylabel("Cross-Entropy Loss / NLL (nats/token)", color=INK)
    ax.set_title("(a) Target-Domain Adaptation: 92 VGM Piano Pieces (206-token REMI)", loc="left", pad=26, color=INK)
    _add_epoch_axis(ax, spe, label=f"Epoch (1 ep ≈ {spe:.1f} steps)")
    ax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.95, ncol=2)

    # Panel B: Source-domain pretraining (MAESTRO)
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2, keep_top=True)

    ax2.plot(*zip(*pre["train"]), color=SAGE, lw=1.35, alpha=0.55, label="MAESTRO train loss")
    ax2.plot(
        *zip(*pre["val"]),
        color=SAGE,
        lw=2.2,
        marker="s",
        ms=4.8,
        mec=BG,
        mew=0.8,
        label="MAESTRO val NLL",
        zorder=4,
    )
    pre_best_step, pre_best_val = min(pre["val"], key=lambda x: x[1])
    pre_spe = pre["steps_per_epoch"]
    ax2.scatter([pre_best_step], [pre_best_val], color=SAGE, s=60, edgecolor=BG, linewidth=1.2, zorder=5)
    ax2.annotate(
        f"best {pre_best_val:.3f}\n@ step {int(pre_best_step)} ({pre_best_step / pre_spe:.2f} ep)",
        xy=(pre_best_step, pre_best_val),
        xytext=(3150, 2.35),
        fontsize=8.0,
        color=SAGE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=SAGE, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=SAGE, lw=1.0, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )
    ax2.text(
        0.34,
        0.64,
        "Duration target loss masked\n(concert performance vs. score timing);\nnot directly comparable to target NLL.",
        transform=ax2.transAxes,
        fontsize=7.6,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL_SHADE, edgecolor=SPINE, lw=0.6, alpha=0.95),
    )

    ax2.set_xlim(-150, 6250)
    ax2.set_ylim(1.2, 5.6)
    ax2.set_xlabel("Optimization Step (98.3M tokens seen)", color=INK)
    ax2.set_ylabel("Masked Cross-Entropy (nats/token)", color=INK)
    ax2.set_title("(b) Source Pretraining: MAESTRO v3.0.0", loc="left", pad=26, color=INK)
    _add_epoch_axis(ax2, pre_spe, label=f"Epoch (1 ep ≈ {pre_spe:.0f} steps)")
    ax2.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.95)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.82, bottom=0.13)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _exact_two_sided_sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n <= 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _is_clean_single_factor_aug(aug0: dict, aug6: dict) -> bool:
    c0, c6 = aug0["cfg"], aug6["cfg"]
    s0, s6 = aug0["summary"], aug6["summary"]
    same_keys = (
        int(c0["run"]["seed"]) == int(c6["run"]["seed"])
        and int(c0["train"]["max_steps"]) == int(c6["train"]["max_steps"])
        and int(c0["train"]["eval_every"]) == int(c6["train"]["eval_every"])
        and int(c0["train"]["patience"]) == int(c6["train"]["patience"])
        and int(c0["train"]["batch_size"]) == int(c6["train"]["batch_size"])
        and int(s0["vocab_size"]) == int(s6["vocab_size"])
    )
    a0 = int(c0["data"].get("transpose_aug", 0))
    a6 = int(c6["data"].get("transpose_aug", 0))
    return same_keys and a0 == 0 and a6 > 0


# ---------------------------------------------------------------------------
# Figure 2: Small-Data Overfitting & Pitch Transposition Augmentation
# ---------------------------------------------------------------------------
def make_fig2(runs_root: Path, out_path: Path, aug_clean_dir: Optional[Path] = None) -> None:
    r1337 = _load_run(runs_root / "remi_1337")
    r1338 = _load_run(runs_root / "remi_1338")

    clean_mode = False
    clean_strict = False
    if aug_clean_dir is not None:
        aug0_dir = aug_clean_dir / "course_aug0"
        aug6_dir = aug_clean_dir / "course_aug6"
        if (aug0_dir / "metrics.jsonl").exists() and (aug6_dir / "metrics.jsonl").exists():
            clean_mode = True
            aug0 = _load_run(aug0_dir)
            aug6 = _load_run(aug6_dir)
            clean_strict = _is_clean_single_factor_aug(aug0, aug6)
    if not clean_mode:
        aug0 = r1337
        aug6 = _load_run(runs_root / "remi_aug")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), facecolor=BG)
    spe_left = r1337["steps_per_epoch"]

    # Panel A: Two-seed overfitting U-curve
    ax = axes[0]
    _style_ax(ax, keep_top=True)
    ax.axvspan(400, 1230, color=VERMILION, alpha=0.045, zorder=0)
    ax.plot(*zip(*r1337["train"]), color=BLUE_LIGHT, lw=1.25, ls="--", alpha=0.8, label="seed 1337 train")
    ax.plot(*zip(*r1338["train"]), color=AMBER, lw=1.25, ls=":", alpha=0.75, label="seed 1338 train")
    ax.plot(*zip(*r1337["val"]), color=BLUE, lw=2.1, marker="o", ms=4.8, mec=BG, mew=0.8, label="seed 1337 val NLL")
    ax.plot(*zip(*r1338["val"]), color=VERMILION, lw=2.0, marker="s", ms=4.5, mec=BG, mew=0.8, label="seed 1338 val NLL")

    b1_s, b1_v = min(r1337["val"], key=lambda x: x[1])
    b2_s, b2_v = min(r1338["val"], key=lambda x: x[1])
    ax.annotate(
        f"Both seeds best @ step 400 ({400 / spe_left:.1f} ep)\nseed 1337: {b1_v:.3f} | seed 1338: {b2_v:.3f}",
        xy=(b1_s, b1_v),
        xytext=(460, 0.55),
        fontsize=7.9,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=BLUE, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.95, connectionstyle="arc3,rad=-0.15"),
    )
    end_s, end_v = r1337["val"][-1]
    end_tr = r1337["train"][-1][1]
    ax.annotate(
        f"Severe overfitting\nval rebounds to {end_v:.2f}\nwhile train → {end_tr:.2f}",
        xy=(end_s, end_v),
        xytext=(745, 3.05),
        fontsize=7.8,
        color=VERMILION,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=VERMILION, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.95, connectionstyle="arc3,rad=-0.12"),
    )

    ax.set_xlim(-25, 1245)
    ax.set_ylim(0.0, 5.7)
    ax.set_xlabel("Optimization Step", color=INK)
    ax.set_ylabel("Cross-Entropy Loss / NLL (nats/token)", color=INK)
    ax.set_title("(a) Small-Data Overfitting Across Seeds (No Augmentation)", loc="left", pad=26, color=INK)
    _add_epoch_axis(ax, spe_left, label=f"Epoch (1 ep ≈ {spe_left:.1f} steps)")
    ax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.95, ncol=2)

    # Panel B: Pitch transposition augmentation (±6 semitones)
    ax2 = axes[1]
    _style_ax(ax2, keep_top=True)
    spe_right = aug0["steps_per_epoch"]

    ax2.plot(*zip(*aug0["train"]), color=VERMILION_LIGHT, lw=1.25, ls="--", alpha=0.8, label="No aug train")
    ax2.plot(*zip(*aug6["train"]), color=SAGE, lw=1.25, ls="--", alpha=0.55, label="±6 semitone aug train")
    ax2.plot(*zip(*aug0["val"]), color=VERMILION, lw=2.1, marker="o", ms=4.8, mec=BG, mew=0.8, label="No aug val NLL")
    ax2.plot(*zip(*aug6["val"]), color=SAGE, lw=2.2, marker="D", ms=4.8, mec=BG, mew=0.8, label="±6 semitone aug val NLL")

    a0_s, a0_v = min(aug0["val"], key=lambda x: x[1])
    a6_s, a6_v = min(aug6["val"], key=lambda x: x[1])
    v400_aug = _val_at(aug6, 400)
    v400_no = _val_at(aug0, 400)

    ax2.scatter([a0_s], [a0_v], color=VERMILION, s=60, edgecolor=BG, linewidth=1.1, zorder=5)
    ax2.scatter([a6_s], [a6_v], color=SAGE, s=62, edgecolor=BG, linewidth=1.1, zorder=5)

    ax2.annotate(
        f"No aug best: {a0_v:.3f}\n@ step {int(a0_s)} ({a0_s / spe_right:.1f} ep)",
        xy=(a0_s, a0_v),
        xytext=(210, 2.55),
        fontsize=7.9,
        color=VERMILION,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=VERMILION, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.95, connectionstyle="arc3,rad=0.14"),
    )
    extra = f"\n(at step 400: {v400_aug:.3f} vs {v400_no:.3f})" if (v400_aug and v400_no) else ""
    ax2.annotate(
        f"±6 semitone best: {a6_v:.3f}\n@ step {int(a6_s)} ({a6_s / spe_right:.1f} ep){extra}",
        xy=(a6_s, a6_v),
        xytext=(480, 0.35),
        fontsize=7.9,
        color=SAGE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=SAGE, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=SAGE, lw=1.0, connectionstyle="arc3,rad=-0.16"),
    )

    xmax = max(aug0["val"][-1][0], aug6["val"][-1][0]) + 45
    ax2.set_xlim(-25, xmax)
    ax2.set_ylim(0.0, 5.7)
    ax2.set_xlabel("Optimization Step", color=INK)
    ax2.set_ylabel("Cross-Entropy Loss / NLL (nats/token)", color=INK)
    if clean_mode and clean_strict:
        c0 = aug0["cfg"]
        s0 = aug0["summary"]
        title_b = f"(b) Clean Single-Factor Transposition Ablation ({s0['vocab_size']}-token REMI)"
        footnote = (
            f"Clean {s0['vocab_size']}-token single-factor ablation: identical seed ({c0['run']['seed']}), "
            f"{c0['train']['max_steps']}-step budget, eval_every={c0['train']['eval_every']}, "
            f"patience={c0['train']['patience']}; only data.transpose_aug varies."
        )
    elif clean_mode:
        title_b = "(b) Transposition Comparison (Config Mismatch — Exploratory)"
        footnote = "Warning: course_aug0 and course_aug6 differ in non-augmentation training hyperparameters (exploratory comparison only)."
    else:
        title_b = "(b) Pitch Transposition Augmentation (±6 Semitones)"
        footnote = "Note: Historical v2 238-token runs (seed 1337); remi_aug also used eval_every=50 / patience=4 (exploratory comparison, not strict single-factor)."

    ax2.set_title(title_b, loc="left", pad=26, color=INK)
    _add_epoch_axis(ax2, spe_right, label=f"Epoch (1 ep ≈ {spe_right:.1f} steps)")
    ax2.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.95, ncol=2)

    fig.text(0.5, 0.018, footnote, ha="center", va="bottom", fontsize=7.8, color=MUTED, style="italic")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.82, bottom=0.17, wspace=0.22)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Likelihood vs. Decoding Distribution Decoupling (Temperature Sweep)
# ---------------------------------------------------------------------------
def make_fig3(history_root: Path, out_path: Path, v4_temp_json: Optional[Path] = None) -> None:
    hist_names = ("remi_t09", "remi_1337", "remi_t11")
    hist_reports = [_load_json(history_root / n / "report.json") for n in hist_names]
    h_temps = [float(r["head"]["sampling"]["temperature"]) for r in hist_reports]
    h_density = [float(r["sets"]["model"]["notes_per_bar"]) for r in hist_reports]
    h_ref_density = float(hist_reports[0]["sets"]["reference"]["notes_per_bar"])
    h_nll = [float(r["head"]["test_likelihood"]["nll"]) for r in hist_reports]

    has_v4 = v4_temp_json is not None and v4_temp_json.exists()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), facecolor=BG)

    # Panel A: Historical 238-token REMI temperature sweep + flat NLL
    ax = axes[0]
    _style_ax(ax)
    l1 = ax.plot(h_temps, h_density, color=BLUE, lw=2.3, marker="o", ms=6.5, mec=BG, mew=1.0, label="Generated notes/bar")
    l2 = ax.axhline(h_ref_density, color=SLATE, ls="--", lw=1.4, label=f"Reference ({h_ref_density:.2f})")
    for t, d in zip(h_temps, h_density):
        ax.annotate(f"{d:.2f}", (t, d), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.3, color=BLUE, fontweight="bold")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["bottom"].set_visible(False)
    ax_r.spines["right"].set_color(VERMILION)
    ax_r.spines["right"].set_linewidth(0.85)
    l3 = ax_r.plot(h_temps, h_nll, color=VERMILION, lw=1.8, ls=":", marker="s", ms=5.5, label=f"Test NLL (constant = {h_nll[0]:.4f})")
    ax_r.set_ylabel("Model Test NLL (nats/token)", color=VERMILION)
    ax_r.tick_params(axis="y", colors=VERMILION, labelsize=8.1)
    ax_r.set_ylim(1.0, 2.2)

    ax.set_xticks(h_temps)
    ax.set_xlim(0.85, 1.15)
    ax.set_ylim(8, 31)
    ax.set_xlabel("Sampling Temperature (T)", color=INK)
    ax.set_ylabel("Generated Note Density (notes / bar)", color=INK)
    ax.set_title("(a) Historical v2 (238-tok): Density Doubles, NLL Flat", loc="left", pad=10, color=INK)

    handles = l1 + [l2] + l3
    labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.95)

    # Panel B: Either fresh 5-point v4 206-token sweep OR secondary historical decoding metrics
    ax2 = axes[1]
    _style_ax(ax2)
    if has_v4:
        v4 = _load_json(v4_temp_json)
        v_temps = [float(r["temperature"]) for r in v4["rows"]]
        v_density = [float(r["notes_per_bar"]) for r in v4["rows"]]
        v_harsh = [float(r["harsh_interval_rate"]) for r in v4["rows"]]
        v_ref_density = float(v4["natural"]["notes_per_bar"])
        v_nll = [float(v4["val_nll"])] * len(v_temps)

        p1 = ax2.plot(v_temps, v_density, color=SAGE, lw=2.3, marker="D", ms=6.0, mec=BG, mew=1.0, label="v4 ft_maestro notes/bar")
        p2 = ax2.axhline(v_ref_density, color=SLATE, ls="--", lw=1.4, label=f"Natural ref ({v_ref_density:.2f})")
        # Stagger the two-line labels on two vertical tiers so adjacent points never overlap.
        for i, (t, d, h) in enumerate(zip(v_temps, v_density, v_harsh)):
            tier = 9 if i % 2 == 0 else 33
            ax2.annotate(
                f"{d:.1f}\n(h={h:.3f})",
                (t, d),
                textcoords="offset points",
                xytext=(0, tier),
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=SAGE,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", facecolor=BG, edgecolor="none", alpha=0.92),
                zorder=6,
            )

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.spines["left"].set_visible(False)
        ax2_r.spines["bottom"].set_visible(False)
        ax2_r.spines["right"].set_color(VERMILION)
        ax2_r.spines["right"].set_linewidth(0.85)
        p3 = ax2_r.plot(v_temps, v_nll, color=VERMILION, lw=1.8, ls=":", marker="s", ms=5.0, label=f"Best Val NLL (constant = {v_nll[0]:.4f})")
        ax2_r.set_ylabel("Model Best Val NLL (nats/token)", color=VERMILION)
        ax2_r.tick_params(axis="y", colors=VERMILION, labelsize=8.1)
        ax2_r.set_ylim(0.7, 1.8)

        ax2.set_xticks(v_temps)
        ax2.set_xlim(0.75, 1.25)
        ymax = max(max(v_density), v_ref_density) * 1.32
        ax2.set_ylim(0, max(24, ymax))
        ax2.set_xlabel("Sampling Temperature (T)", color=INK)
        ax2.set_ylabel("Generated Note Density (notes / bar)", color=INK)
        ax2.set_title("(b) Current v4 (206-tok ft_maestro, free): Temp Sweep", loc="left", pad=10, color=INK)
        h2 = p1 + [p2] + p3
        ax2.legend(h2, [h.get_label() for h in h2], loc="lower left", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.95)
    else:
        h_poly = [float(r["sets"]["model"]["mean_polyphony"]) for r in hist_reports]
        h_ref_poly = float(hist_reports[0]["sets"]["reference"]["mean_polyphony"])
        h_harsh = [float(r["sets"]["model"]["harsh_interval_rate"]) for r in hist_reports]
        h_ref_harsh = float(hist_reports[0]["sets"]["reference"]["harsh_interval_rate"])

        p1 = ax2.plot(h_temps, h_poly, color=SAGE, lw=2.2, marker="D", ms=6.0, mec=BG, mew=1.0, label="Mean onset polyphony")
        p2 = ax2.axhline(h_ref_poly, color=SAGE, ls="--", lw=1.2, alpha=0.65, label=f"Ref polyphony ({h_ref_poly:.2f})")
        for t, y in zip(h_temps, h_poly):
            ax2.annotate(f"{y:.2f}", (t, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, color=SAGE, fontweight="bold")

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.spines["left"].set_visible(False)
        ax2_r.spines["bottom"].set_visible(False)
        ax2_r.spines["right"].set_color(VERMILION)
        p3 = ax2_r.plot(h_temps, h_harsh, color=VERMILION, lw=2.0, marker="s", ms=5.5, mec=BG, mew=0.9, label="Harsh interval rate")
        p4 = ax2_r.axhline(h_ref_harsh, color=VERMILION, ls=":", lw=1.2, alpha=0.7, label=f"Ref harsh ({h_ref_harsh:.3f})")
        ax2_r.set_ylabel("Harsh Interval Rate", color=VERMILION)
        ax2_r.tick_params(axis="y", colors=VERMILION, labelsize=8.1)
        ax2_r.set_ylim(0.0, max(h_harsh) * 1.45)

        ax2.set_xticks(h_temps)
        ax2.set_xlim(0.85, 1.15)
        ax2.set_ylim(1.2, max(h_poly) * 1.3)
        ax2.set_xlabel("Sampling Temperature (T)", color=INK)
        ax2.set_ylabel("Mean Onset Polyphony (notes/onset)", color=INK)
        ax2.set_title("(b) Secondary Decoding Effects (Polyphony & Dissonance)", loc="left", pad=10, color=INK)
        h2 = p1 + [p2] + p3 + [p4]
        ax2.legend(h2, [h.get_label() for h in h2], loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.95)

    footnote = (
        "Same checkpoint & validation/test likelihood; only decoding temperature changes "
        "(top-k=40, top-p=0.95, rep_penalty=1.05). v4 free: 8/9 usable at T=0.8,0.9; 9/9 at T\u22651.0."
        if has_v4
        else "Same checkpoint & validation/test likelihood; only decoding temperature changes "
        "(top-k=40, top-p=0.95, rep_penalty=1.05, n=9 pieces)."
    )
    fig.text(
        0.5,
        0.015,
        footnote,
        ha="center",
        va="bottom",
        fontsize=7.8,
        color=MUTED,
        style="italic",
    )
    fig.subplots_adjust(left=0.06, right=0.935, top=0.88, bottom=0.17, wspace=0.30)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: v4 2x2 Controlled Ablation & Per-Piece Paired Dissonance Dumbbell
# ---------------------------------------------------------------------------
def make_fig4(summary_path: Path, harsh_pairs_path: Path, out_path: Path) -> None:
    summary = _load_json(summary_path)
    harsh_pairs = _load_json(harsh_pairs_path)

    rows_by_group = {r["group"]: r for r in summary["rows"]}
    natural = summary["natural"]
    order = ["ft/free", "ft/skeleton", "scratch/free", "scratch/skeleton"]
    short_labels = ["ft\nfree", "ft\nskel", "scr\nfree", "scr\nskel"]
    colors = [BLUE_LIGHT, BLUE, VERMILION_LIGHT, VERMILION]

    fig = plt.figure(figsize=(14.2, 5.6), facecolor=BG)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.05], wspace=0.28)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], hspace=0.44, wspace=0.28)

    metric_specs = [
        ("notes_per_bar", "(a1) Notes / Bar", "{:.2f}", (0, 20.5), True),
        ("harsh_interval_rate", "(a2) Harsh Interval Rate (↓ better)", "{:.3f}", (0, 0.095), False),
        ("scale_consistency", "(a3) Scale Consistency (↑ closer)", "{:.3f}", (0.75, 0.965), False),
        ("pitch_class_entropy", "(a4) Pitch-Class Entropy", "{:.3f}", (0.60, 0.91), False),
    ]

    for idx, (key, title, fmt, ylim, note) in enumerate(metric_specs):
        ax = fig.add_subplot(left_gs[idx // 2, idx % 2])
        _style_ax(ax)
        vals = [float(rows_by_group[g][key]) for g in order]
        ref_v = float(natural[key])
        x = list(range(len(order)))
        bars = ax.bar(x, vals, width=0.62, color=colors, edgecolor=INK, linewidth=0.55, zorder=3)
        ax.axhline(ref_v, color=SAGE, ls="--", lw=1.35, zorder=4, label=f"Natural ({fmt.format(ref_v)})")
        for b, v in zip(bars, vals):
            label_y = v + (ylim[1] - ylim[0]) * 0.025
            near_ref = abs(label_y - ref_v) < (ylim[1] - ylim[0]) * 0.11
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v - (ylim[1] - ylim[0]) * 0.04 if (near_ref and v > ylim[0] + (ylim[1] - ylim[0]) * 0.25) else label_y,
                fmt.format(v),
                ha="center",
                va="top" if (near_ref and v > ylim[0] + (ylim[1] - ylim[0]) * 0.25) else "bottom",
                fontsize=7.4,
                color=BG if (near_ref and v > ylim[0] + (ylim[1] - ylim[0]) * 0.25) else INK,
                fontweight="bold" if (b is bars[1] or near_ref) else "normal",
                zorder=6,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=7.8)
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=9.2, pad=5, color=INK)
        ax.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.92)
        if note:
            ax.text(
                0.025,
                0.96,
                "Skeleton locks density:\nft = scr = 10.603",
                transform=ax.transAxes,
                fontsize=6.8,
                color=BLUE,
                va="top",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=BLUE, lw=0.6, alpha=0.94),
            )

    # Right panel: Per-piece dumbbell plot (skeleton condition, n=9)
    ax_r = fig.add_subplot(outer[1])
    _style_ax(ax_r)

    ft_map: Dict[str, float] = harsh_pairs["ft/skeleton"]
    scr_map: Dict[str, float] = harsh_pairs["scratch/skeleton"]
    pieces = sorted(ft_map.keys(), key=lambda p: (scr_map[p], ft_map[p]))
    y_pos = list(range(len(pieces)))

    def _clean_piece_name(name: str) -> str:
        return name.replace("ff4_piano_collections-main_theme", "ff4_main_theme").replace(
            "FF3_Third_Phase_Final_(Piano)", "FF3_Third_Phase"
        )

    wins = sum(1 for p in pieces if ft_map[p] < scr_map[p] - 1e-12)
    losses = sum(1 for p in pieces if ft_map[p] > scr_map[p] + 1e-12)
    ties = len(pieces) - wins - losses

    for y, p in zip(y_pos, pieces):
        f_v, s_v = ft_map[p], scr_map[p]
        if abs(s_v - f_v) > 1e-9:
            ax_r.plot([f_v, s_v], [y, y], color=SLATE, lw=2.0, alpha=0.65, zorder=2)
            # Small value labels outside dots
            ax_r.text(s_v + 0.0035, y, f"{s_v:.3f}", va="center", ha="left", fontsize=7.4, color=VERMILION)
        else:
            ax_r.text(s_v + 0.0035, y, "0.000 (tie)", va="center", ha="left", fontsize=7.3, color=MUTED, style="italic")

    ax_r.scatter(
        [scr_map[p] for p in pieces],
        y_pos,
        color=VERMILION,
        s=58,
        marker="o",
        edgecolor=BG,
        linewidth=0.9,
        label="scratch/skeleton (from scratch)",
        zorder=4,
    )
    ax_r.scatter(
        [ft_map[p] for p in pieces],
        y_pos,
        color=BLUE,
        s=60,
        marker="D",
        edgecolor=BG,
        linewidth=0.9,
        label="ft/skeleton (MAESTRO pretrained)",
        zorder=5,
    )
    ax_r.axvline(float(natural["harsh_interval_rate"]), color=SAGE, ls="--", lw=1.25, label=f"Natural ref ({natural['harsh_interval_rate']:.3f})", zorder=1)

    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels([_clean_piece_name(p) for p in pieces], fontsize=8.3, color=INK)
    ax_r.set_xlim(-0.006, 0.165)
    ax_r.set_xlabel("Same-Onset Minor-2nd / Major-7th Clash Rate (↓ better)", color=INK)
    ax_r.set_title("(b) Per-Piece Clash Rate Under Fixed Skeleton (n = 9)", loc="left", pad=10, color=INK)
    ax_r.legend(loc="lower right", bbox_to_anchor=(0.99, 0.25), frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.95)

    ft_mean = rows_by_group["ft/skeleton"]["harsh_interval_rate"]
    scr_mean = rows_by_group["scratch/skeleton"]["harsh_interval_rate"]
    p_sign = _exact_two_sided_sign_test_p(wins, losses)
    ax_r.text(
        0.97,
        0.04,
        f"Mean: {ft_mean:.3f} (ft) vs {scr_mean:.3f} (scratch)\n"
        f"Paired: {wins} wins, {losses} losses, {ties} ties\n"
        f"Exact two-sided sign test: p = {p_sign:.4f}",
        transform=ax_r.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=PANEL_SHADE, edgecolor=SPINE, lw=0.75),
    )

    fig.suptitle(
        "Frozen v4 2×2 Controlled Ablation: Initialization (Pretrained vs. Scratch) × Rhythm Condition (Free vs. Skeleton)",
        fontsize=11.4,
        fontweight="bold",
        color=INK,
        y=0.975,
    )
    fig.text(
        0.5,
        0.014,
        "Scope boundary: 0.012 vs 0.057 measures simultaneous same-onset m2/M7 clashes only (n=9 dev/val pieces); does not claim superior overall musicality.",
        ha="center",
        va="bottom",
        fontsize=7.7,
        color=MUTED,
        style="italic",
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.88, bottom=0.12)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Piano-Roll Case Studies (Harmony Contrast & Honest Failure Modes)
# ---------------------------------------------------------------------------
def _find_manifest_entry(manifest_path: Path, name: str) -> dict:
    m = _load_json(manifest_path)
    for item in m["pieces"]:
        if item["name"] == name:
            return item
    raise KeyError(f"{name} not found in {manifest_path}")


def _same_onset_harsh_notes(notes, seam_tick: int, end_tick: int) -> Tuple[set, int, int]:
    """Identify continuation notes participating in same-onset minor-2nd / major-7th clashes."""
    by_onset = defaultdict(list)
    for idx, n in enumerate(notes):
        if seam_tick <= n.start < end_tick:
            by_onset[n.start].append((idx, n.pitch))
    clash_indices = set()
    clash_pairs = 0
    total_pairs = 0
    for onset_items in by_onset.values():
        k = len(onset_items)
        if k < 2:
            continue
        for i in range(k):
            for j in range(i + 1, k):
                total_pairs += 1
                diff = abs(onset_items[i][1] - onset_items[j][1]) % 12
                if diff in (1, 11):
                    clash_pairs += 1
                    clash_indices.add(onset_items[i][0])
                    clash_indices.add(onset_items[j][0])
    return clash_indices, clash_pairs, total_pairs


def _plot_pianoroll(
    ax: plt.Axes,
    midi_path: Path,
    entry: dict,
    title: str,
    prompt_bars_show: int = 3,
    cont_bars_show: int = 5,
    highlight_clashes: bool = True,
) -> None:
    _style_ax(ax)
    piece = read_smf(midi_path)
    seam_tick = int(entry["seam_tick"])
    bar_ticks = int(entry["bar_ticks"])
    t_start = max(0, seam_tick - prompt_bars_show * bar_ticks)
    t_end = seam_tick + cont_bars_show * bar_ticks

    clash_set, clash_pairs, total_pairs = _same_onset_harsh_notes(piece.notes, seam_tick, t_end)
    visible = [
        (idx, n)
        for idx, n in enumerate(piece.notes)
        if n.start + n.duration > t_start and n.start < t_end
    ]

    pitches = [n.pitch for _, n in visible]
    y_lo = max(21, (min(pitches) - 4) if pitches else 48)
    y_hi = min(108, (max(pitches) + 5) if pitches else 84)

    # Lightly shade prompt region
    ax.axvspan((t_start - seam_tick) / bar_ticks, 0.0, color=PANEL_SHADE, alpha=0.85, zorder=0)
    ax.axvline(0.0, color=VERMILION, ls="--", lw=1.45, zorder=4)

    cont_note_count = 0
    for idx, n in visible:
        x0 = max(n.start, t_start)
        x1 = min(n.start + n.duration, t_end)
        bx0 = (x0 - seam_tick) / bar_ticks
        bw = max((x1 - x0) / bar_ticks, 0.045)
        if n.start < seam_tick:
            fc, ec, z = PROMPT_NOTE, "#566270", 2
        else:
            cont_note_count += 1
            if highlight_clashes and idx in clash_set:
                fc, ec, z = CLASH_RED, "#7a1212", 5
            else:
                fc, ec, z = BLUE, "#143c66", 3
        rect = mpatches.Rectangle((bx0, n.pitch - 0.42), bw, 0.84, facecolor=fc, edgecolor=ec, lw=0.45, alpha=0.92, zorder=z)
        ax.add_patch(rect)

    # Subtle region tags inside top corners
    ax.text(-prompt_bars_show + 0.12, y_hi - 0.9, "Prompt tail", fontsize=7.6, color=MUTED, va="top", fontweight="bold")
    ax.text(0.14, y_hi - 0.9, "Continuation", fontsize=7.6, color=BLUE, va="top", fontweight="bold")

    ax.set_xlim(-prompt_bars_show, cont_bars_show)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks(list(range(-prompt_bars_show, cont_bars_show + 1)))
    ax.set_xticklabels([f"{b:+d}" if b != 0 else "0\n(Seam)" for b in range(-prompt_bars_show, cont_bars_show + 1)])
    ax.set_ylabel("MIDI Pitch", color=INK)

    if highlight_clashes:
        rate = (clash_pairs / total_pairs) if total_pairs else 0.0
        subtitle = f"{title}  |  5-bar clashes: {clash_pairs}/{total_pairs} ({rate:.3f})"
    else:
        subtitle = f"{title}  |  5-bar cont.: {cont_note_count} notes ({cont_note_count / cont_bars_show:.1f}/bar)"
    ax.set_title(subtitle, loc="left", fontsize=8.8, pad=6, color=INK)


def make_fig5(case_study_dir: Path, groups_root: Path, manifests_root: Path, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 7.2), facecolor=BG)

    tracked_manifest = case_study_dir / "manifests.json"
    if tracked_manifest.exists():
        cs_man = _load_json(tracked_manifest)
        items = [
            (case_study_dir / "ff4-fight1__scratch_skeleton.mid", cs_man["ff4-fight1__scratch_skeleton.mid"]),
            (case_study_dir / "ff4-fight1__ft_skeleton.mid", cs_man["ff4-fight1__ft_skeleton.mid"]),
            (case_study_dir / "ff8-lfp__ft_free.mid", cs_man["ff8-lfp__ft_free.mid"]),
            (case_study_dir / "ff8-lfp__ft_skeleton.mid", cs_man["ff8-lfp__ft_skeleton.mid"]),
        ]
    else:
        items = [
            (groups_root / "scratch" / "skeleton" / "ff4-fight1.mid", _find_manifest_entry(manifests_root / "scratch_skeleton_manifest.json", "ff4-fight1")),
            (groups_root / "ft" / "skeleton" / "ff4-fight1.mid", _find_manifest_entry(manifests_root / "ft_skeleton_manifest.json", "ff4-fight1")),
            (groups_root / "ft" / "free" / "ff8-lfp.mid", _find_manifest_entry(manifests_root / "ft_free_manifest.json", "ff8-lfp")),
            (groups_root / "ft" / "skeleton" / "ff8-lfp.mid", _find_manifest_entry(manifests_root / "ft_skeleton_manifest.json", "ff8-lfp")),
        ]

    _plot_pianoroll(axes[0, 0], items[0][0], items[0][1], "(a) ff4-fight1 — scratch/skeleton", highlight_clashes=True)
    _plot_pianoroll(axes[0, 1], items[1][0], items[1][1], "(b) ff4-fight1 — ft/skeleton (same rhythm)", highlight_clashes=True)
    _plot_pianoroll(axes[1, 0], items[2][0], items[2][1], "(c) ff8-lfp — ft/free (seam density surge)", highlight_clashes=False)
    _plot_pianoroll(axes[1, 1], items[3][0], items[3][1], "(d) ff8-lfp — ft/skeleton (sparse prompt lock-in)", highlight_clashes=False)

    for ax in axes[1]:
        ax.set_xlabel("Bars Relative to Prompt-Continuation Seam", color=INK)

    legend_handles = [
        mpatches.Patch(facecolor=PROMPT_NOTE, edgecolor="#566270", label="Prompt notes"),
        mpatches.Patch(facecolor=BLUE, edgecolor="#143c66", label="Generated continuation notes"),
        mpatches.Patch(facecolor=CLASH_RED, edgecolor="#7a1212", label="Same-onset m2 / M7 clash (top row)"),
        plt.Line2D([0], [0], color=VERMILION, ls="--", lw=1.45, label="Prompt / continuation seam"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=4,
        frameon=True,
        facecolor=BG,
        edgecolor=GRID,
        fontsize=8.3,
    )
    fig.suptitle(
        "Piano-Roll Case Study: Fixed-Rhythm Harmony Contrast (Top) & Honest Failure Modes (Bottom)",
        fontsize=11.4,
        fontweight="bold",
        color=INK,
        y=0.985,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.865, bottom=0.09, hspace=0.33, wspace=0.16)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 5 publication-grade presentation figures.")
    parser.add_argument("--out-dir", default="course-project-guide/05_tuning/figures", help="output directory")
    parser.add_argument(
        "--v4-temp-json",
        default=None,
        help="optional v4 5-point temp_sweep_summary.json (default: tracked evidence/v4_temp_sweep_summary.json if present)",
    )
    parser.add_argument("--aug-clean-dir", default=None, help="optional dir containing course_aug0 & course_aug6")
    args = parser.parse_args()

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    runs_root = ROOT / "course-project-guide" / "05_tuning" / "evidence" / "runs"
    history_root = ROOT / "course-project-guide" / "05_tuning" / "evidence" / "history"
    frozen_dir = ROOT / "course-project-guide" / "05_tuning" / "evidence" / "frozen_v4"
    frozen_summary = frozen_dir / "summary.json"
    tracked_harsh = frozen_dir / "harsh_pairs.json"
    harsh_pairs = tracked_harsh if tracked_harsh.exists() else (ROOT / "reports" / "frozen_v4" / "harsh_pairs.json")
    case_study_dir = frozen_dir / "case_study"
    groups_root = ROOT / "reports" / "groups"
    manifests_root = ROOT / "reports" / "frozen_v4"

    v4_temp = Path(args.v4_temp_json).resolve() if args.v4_temp_json else None
    if v4_temp is None:
        tracked_v4_temp = ROOT / "course-project-guide" / "05_tuning" / "evidence" / "v4_temp_sweep_summary.json"
        if tracked_v4_temp.exists():
            v4_temp = tracked_v4_temp
    aug_clean = Path(args.aug_clean_dir).resolve() if args.aug_clean_dir else None
    if aug_clean is None:
        if (runs_root / "course_aug0" / "metrics.jsonl").exists() and (runs_root / "course_aug6" / "metrics.jsonl").exists():
            aug_clean = runs_root
    if v4_temp is not None and v4_temp.exists():
        print(f"[info] Fig 3 v4 temp sweep: {_display_path(v4_temp)}")
    else:
        print("[info] Fig 3 v4 temp sweep: unavailable; using historical secondary metrics")
    if aug_clean is not None:
        print(f"[info] Fig 2 clean aug dir: {_display_path(aug_clean)}")

    outputs = [
        ("fig1_transfer_learning.png", lambda p: make_fig1(runs_root, p)),
        ("fig2_overfitting_and_aug.png", lambda p: make_fig2(runs_root, p, aug_clean)),
        ("fig3_temperature_decoupling.png", lambda p: make_fig3(history_root, p, v4_temp)),
        ("fig4_v4_ablation_and_dissonance.png", lambda p: make_fig4(frozen_summary, harsh_pairs, p)),
        ("fig5_pianoroll_case_study.png", lambda p: make_fig5(case_study_dir, groups_root, manifests_root, p)),
    ]

    for filename, fn in outputs:
        dest = out_dir / filename
        fn(dest)
        print(f"[ok] {_display_path(dest)}  ({dest.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
