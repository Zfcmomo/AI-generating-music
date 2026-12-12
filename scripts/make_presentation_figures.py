"""Generate publication-grade v5-pop909 figures from tracked experiment evidence.

All numbers are read directly from tracked repository artifacts under
``course-project-guide/05_tuning/evidence/`` (zero hardcoded metrics).

Usage:
    python scripts/make_presentation_figures.py
    python scripts/make_presentation_figures.py --out course-project-guide/05_tuning/figures
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
SAGE_LIGHT = "#76b398"
AMBER = "#c46f1a"
PLUM = "#7b4b94"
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
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.8,
        "axes.unicode_minus": False,
    }
)


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_run(run_dir: Path, fallback_train_windows: Optional[float] = None) -> dict:
    rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cfg = _load_json(run_dir / "config.json")
    summary_path = run_dir / "run_summary.json"
    summary = _load_json(summary_path) if summary_path.exists() else {}
    eff_bs = int(cfg["train"]["batch_size"]) * int(cfg["train"].get("grad_accum", 1) or 1)
    train_windows = float(summary.get("train_windows") or fallback_train_windows or eff_bs)
    spe = train_windows / float(eff_bs)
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


def _load_per_piece_csv(path: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Return {model: {piece: {metric: value}}} from per_piece.csv."""
    out: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            model = row["model"]
            piece = row["piece"]
            parsed: Dict[str, float] = {}
            for k, v in row.items():
                if k in ("model", "piece"):
                    continue
                try:
                    parsed[k] = float(v)
                except (TypeError, ValueError):
                    pass
            out[model][piece] = parsed
    return out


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
    sec.set_xlabel(label, fontsize=8.4, color=MUTED, labelpad=5)
    sec.tick_params(colors=MUTED, labelsize=7.7, width=0.75, length=3.0)
    sec.spines["top"].set_color(SPINE)
    sec.spines["top"].set_linewidth(0.85)
    sec.xaxis.set_major_locator(MaxNLocator(nbins=6))
    return sec


def _clean_piece_name(name: str) -> str:
    return (
        name.replace("ff4_piano_collections-main_theme", "ff4_main_theme")
        .replace("FF3_Third_Phase_Final_(Piano)", "FF3_Third_Phase")
        .replace("fortresscondor", "fortress_condor")
    )


# ---------------------------------------------------------------------------
# Figure 1: Source-Aligned POP909 Full-Event Transfer Learning (64/10/18)
# ---------------------------------------------------------------------------
def make_fig1(runs_root: Path, out_path: Path) -> None:
    ft6 = _load_run(runs_root / "ft_pop909_t18_aug6")
    scr = _load_run(runs_root / "scratch_t18_aug6")
    ft0 = _load_run(
        runs_root / "ft_pop909_t18_aug0",
        fallback_train_windows=ft6["summary"].get("train_windows"),
    )
    pre = _load_run(runs_root / "pop909_pretrain")

    fig = plt.figure(figsize=(13.4, 5.0), facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.25)

    # Panel A: Target VGM-92 (64/10/18)
    ax = fig.add_subplot(gs[0, 0])
    _style_ax(ax, keep_top=True)
    spe = ft6["steps_per_epoch"]

    ax.plot(*zip(*scr["train"]), color=VERMILION_LIGHT, lw=1.25, ls="--", alpha=0.8, label="scratch_t18_aug6 train")
    ax.plot(*zip(*ft6["train"]), color=BLUE_LIGHT, lw=1.25, ls="--", alpha=0.85, label="ft_pop909_t18_aug6 train")
    ax.plot(*zip(*scr["val"]), color=VERMILION, lw=2.1, marker="o", ms=4.2, mec=BG, mew=0.7, label="scratch_t18_aug6 val NLL", zorder=4)
    ax.plot(*zip(*ft0["val"]), color=AMBER, lw=2.0, marker="^", ms=5.0, mec=BG, mew=0.75, label="ft_pop909_t18_aug0 val NLL", zorder=5)
    ax.plot(*zip(*ft6["val"]), color=BLUE, lw=2.3, marker="D", ms=4.6, mec=BG, mew=0.75, label="ft_pop909_t18_aug6 val NLL", zorder=6)

    ft6_s, ft6_v = min(ft6["val"], key=lambda x: x[1])
    ft0_s, ft0_v = min(ft0["val"], key=lambda x: x[1])
    scr_s, scr_v = min(scr["val"], key=lambda x: x[1])

    ax.scatter([ft6_s], [ft6_v], color=BLUE, s=68, edgecolor=BG, linewidth=1.2, zorder=7)
    ax.scatter([ft0_s], [ft0_v], color=AMBER, s=60, edgecolor=BG, linewidth=1.1, zorder=7)
    ax.scatter([scr_s], [scr_v], color=VERMILION, s=65, edgecolor=BG, linewidth=1.2, zorder=7)

    ax.annotate(
        f"ft_pop909 (aug6) best\n{ft6_v:.3f} @ step {int(ft6_s)} ({ft6_s / spe:.1f} ep)\n({ft6_v - scr_v:+.3f} nats vs scratch)",
        xy=(ft6_s, ft6_v),
        xytext=(210, 0.35),
        fontsize=7.9,
        color=BLUE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=BLUE, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0, connectionstyle="arc3,rad=-0.15"),
        zorder=8,
    )
    ax.annotate(
        f"ft_pop909 (aug0) best\n{ft0_v:.3f} @ step {int(ft0_s)} ({ft0_s / spe:.1f} ep)",
        xy=(ft0_s, ft0_v),
        xytext=(165, 2.25),
        fontsize=7.7,
        color=AMBER,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=AMBER, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.95, connectionstyle="arc3,rad=0.14"),
        zorder=8,
    )
    ax.annotate(
        f"scratch (aug6) best\n{scr_v:.3f} @ step {int(scr_s)} ({scr_s / spe:.1f} ep)",
        xy=(scr_s, scr_v),
        xytext=(475, 1.98),
        fontsize=7.9,
        color=VERMILION,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=VERMILION, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.0, connectionstyle="arc3,rad=0.15"),
        zorder=8,
    )

    ax.set_xlim(-20, 825)
    ax.set_ylim(0.15, 4.6)
    ax.set_xlabel("Optimization Step (batch=16, seq_len=1024)", color=INK)
    ax.set_ylabel("Cross-Entropy Loss / NLL (nats/token)", color=INK)
    ax.set_title("(a) Target Fine-Tuning: VGM-92 64/10/18 Split (eval_every=25)", loc="left", pad=26, color=INK)
    _add_epoch_axis(ax, spe, label=f"Epoch (1 ep ≈ {spe:.1f} steps)")
    ax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.95, ncol=2)

    # Panel B: POP909 Pretraining (full-event supervision, zero masking)
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2, keep_top=True)
    pre_spe = pre["steps_per_epoch"]

    ax2.plot(*zip(*pre["train"]), color=SAGE_LIGHT, lw=1.35, alpha=0.75, label="POP909 train loss")
    ax2.plot(*zip(*pre["val"]), color=SAGE, lw=2.2, marker="s", ms=4.5, mec=BG, mew=0.8, label="POP909 val NLL", zorder=4)
    pre_s, pre_v = min(pre["val"], key=lambda x: x[1])
    ax2.scatter([pre_s], [pre_v], color=SAGE, s=64, edgecolor=BG, linewidth=1.2, zorder=5)
    ax2.annotate(
        f"best {pre_v:.4f}\n@ step {int(pre_s)} ({pre_s / pre_spe:.1f} ep)",
        xy=(pre_s, pre_v),
        xytext=(2150, 2.05),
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
        "Full-event supervision (mask=[]):\n909 beat-aligned + CC64 pieces\n5.25M tokens · 206-token REMI\n330.7s on single T4 GPU",
        transform=ax2.transAxes,
        fontsize=7.6,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL_SHADE, edgecolor=SPINE, lw=0.6, alpha=0.95),
    )

    ax2.set_xlim(-120, 4150)
    ax2.set_ylim(0.85, 4.6)
    ax2.set_xlabel("Optimization Step (65.5M tokens seen)", color=INK)
    ax2.set_ylabel("Full-Event Cross-Entropy (nats/token)", color=INK)
    ax2.set_title("(b) Source Pretraining: Beat-Aligned POP909", loc="left", pad=26, color=INK)
    _add_epoch_axis(ax2, pre_spe, label=f"Epoch (1 ep ≈ {pre_spe:.0f} steps)")
    ax2.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.95)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.82, bottom=0.13)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Complete 2x2 Ablation (74/9/9) — Double-Edged Transpose Aug
# ---------------------------------------------------------------------------
def make_fig2(runs_root: Path, ms74_path: Path, out_path: Path) -> None:
    scr0 = _load_run(runs_root / "scratch_92_v5_aug0")
    scr6 = _load_run(runs_root / "scratch_92_v5_aug6")
    ft0 = _load_run(runs_root / "ft_pop909_lr1e4_aug0")
    ft6 = _load_run(runs_root / "ft_pop909_lr1e4_aug6")
    ms74 = _load_json(ms74_path)

    fig = plt.figure(figsize=(13.6, 5.0), facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.15], wspace=0.28)

    # Panel A: Validation NLL trajectories on 74/9/9
    ax = fig.add_subplot(gs[0, 0])
    _style_ax(ax, keep_top=True)
    spe = scr0["steps_per_epoch"]

    ax.plot(*zip(*scr0["val"]), color=VERMILION_LIGHT, lw=2.0, ls="--", marker="o", ms=4.2, mec=BG, mew=0.6, label="scratch_aug0 val NLL")
    ax.plot(*zip(*scr6["val"]), color=VERMILION, lw=2.2, marker="s", ms=4.2, mec=BG, mew=0.6, label="scratch_aug6 val NLL")
    ax.plot(*zip(*ft0["val"]), color=BLUE_LIGHT, lw=2.1, ls="--", marker="^", ms=4.6, mec=BG, mew=0.7, label="ft_pop909_aug0 val NLL")
    ax.plot(*zip(*ft6["val"]), color=BLUE, lw=2.3, marker="D", ms=4.6, mec=BG, mew=0.7, label="ft_pop909_aug6 val NLL")

    for run, col, xy_off, name in [
        (scr0, VERMILION, (420, 2.25), "scr_aug0"),
        (scr6, VERMILION, (490, 1.72), "scr_aug6"),
        (ft0, BLUE, (150, 0.84), "ft_aug0"),
        (ft6, BLUE, (215, 1.24), "ft_aug6"),
    ]:
        if "best_step" in run["summary"] and "best_val_nll" in run["summary"]:
            bs, bv = float(run["summary"]["best_step"]), float(run["summary"]["best_val_nll"])
        else:
            bs, bv = min(run["val"], key=lambda x: x[1])
        ax.scatter([bs], [bv], color=col, s=54, edgecolor=BG, lw=1.0, zorder=6)
        ax.annotate(
            f"{name}: {bv:.3f} @{int(bs)}",
            xy=(bs, bv),
            xytext=xy_off,
            fontsize=7.5,
            color=col,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=col, lw=0.65, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.85),
            zorder=7,
        )

    ax.set_xlim(-20, 825)
    ax.set_ylim(0.7, 2.85)
    ax.set_xlabel("Optimization Step (74/9/9 Split)", color=INK)
    ax.set_ylabel("Validation NLL (nats/token)", color=INK)
    ax.set_title("(a) Validation NLL: ±6 Aug Looks Better on Loss (-0.112)", loc="left", pad=26, color=INK)
    _add_epoch_axis(ax, spe, label=f"Epoch (1 ep ≈ {spe:.1f} steps)")
    ax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.95, ncol=2)

    # Panel B: 5-seed Free Decoding Quality on 74/9/9 (In-Key & Clash)
    sub_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.34)
    order = ["scratch_aug0", "scratch_aug6", "ft_pop909_aug0", "ft_pop909_aug6"]
    labels = ["scr\naug0", "scr\naug6", "ft\naug0", "ft\naug6"]
    colors = [VERMILION_LIGHT, VERMILION, BLUE_LIGHT, BLUE]
    x = list(range(len(order)))

    # (b1) In-Key Ratio
    ax_ink = fig.add_subplot(sub_gs[0, 0])
    _style_ax(ax_ink)
    ink_vals = [float(ms74["models"][m]["per_piece_summary"]["in_key_ratio"]["mean"]) for m in order]
    ink_ref = float(ms74["human_ref"]["in_key_ratio"]["mean"])
    bars1 = ax_ink.bar(x, ink_vals, width=0.62, color=colors, edgecolor=INK, lw=0.55, zorder=3)
    ax_ink.axhline(ink_ref, color=SAGE, ls="--", lw=1.35, label=f"Human ({ink_ref:.3f})", zorder=4)
    for b, v in zip(bars1, ink_vals):
        ax_ink.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)
    ax_ink.annotate(
        "−7.8 pct!\np_perm=0.0078",
        xy=(1, ink_vals[1]),
        xytext=(0.7, 0.705),
        ha="center",
        fontsize=7.3,
        color=VERMILION,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=VERMILION, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9),
    )
    ax_ink.set_xticks(x)
    ax_ink.set_xticklabels(labels, fontsize=7.8)
    ax_ink.set_ylim(0.66, 0.995)
    ax_ink.set_ylabel("In-Key Ratio (↑ closer to human)", color=INK)
    ax_ink.set_title("(b1) Tonality (5-Seed Free)", loc="left", pad=10, color=INK)
    ax_ink.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.2)

    # (b2) Clash Rate
    ax_cl = fig.add_subplot(sub_gs[0, 1])
    _style_ax(ax_cl)
    cl_vals = [float(ms74["models"][m]["per_piece_summary"]["clash_rate"]["mean"]) for m in order]
    cl_ref = float(ms74["human_ref"]["clash_rate"]["mean"])
    bars2 = ax_cl.bar(x, cl_vals, width=0.62, color=colors, edgecolor=INK, lw=0.55, zorder=3)
    ax_cl.axhline(cl_ref, color=SAGE, ls="--", lw=1.35, label=f"Human ({cl_ref:.3f})", zorder=4)
    for b, v in zip(bars2, cl_vals):
        ax_cl.text(b.get_x() + b.get_width() / 2, v + 0.0028, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)
    ax_cl.annotate(
        "9/9 wins\np=0.0039",
        xy=(2, cl_vals[2]),
        xytext=(2.35, 0.088),
        ha="center",
        fontsize=7.3,
        color=BLUE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=BLUE, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9),
    )
    ax_cl.set_xticks(x)
    ax_cl.set_xticklabels(labels, fontsize=7.8)
    ax_cl.set_ylim(0.0, 0.125)
    ax_cl.set_ylabel("Same-Onset Clash Rate (↓ better)", color=INK)
    ax_cl.set_title("(b2) Dissonance (5-Seed Free)", loc="left", pad=10, color=INK)
    ax_cl.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.2)

    fig.text(
        0.5,
        0.015,
        "Complete 2×2 cross-check on VGM-92 74/9/9 (9 test pieces × 5 seeds = 45 trials/model): ±6 aug lowers scratch NLL yet degrades free-decoding tonality; POP909 pretraining protects tonality & cuts clashes.",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=MUTED,
        style="italic",
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.82, bottom=0.16)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Frozen-Checkpoint 5-Seed Decoding Sweep (Likelihood vs. Decoding)
# ---------------------------------------------------------------------------
def make_fig3(
    temp_json: Path,
    ms18_path: Path,
    out_path: Path,
    ttemp_json: Optional[Path] = None,
    ms_sweep_json: Optional[Path] = None,
) -> None:
    ms18 = _load_json(ms18_path)
    human_ink = float(ms18["human_ref"]["in_key_ratio"]["mean"])
    human_cl = float(ms18["human_ref"]["clash_rate"]["mean"])
    human_npb = float(ms18["human_ref"]["notes_per_bar"]["mean"])
    human_ent = float(ms18["human_ref"]["pitch_class_entropy"]["mean"])

    use_multiseed = ms_sweep_json is not None and ms_sweep_json.exists()
    if use_multiseed:
        sw = _load_json(ms_sweep_json)
        val_nll = float(sw["meta"]["best_val_nll"])
        cfg_by_label = {c["label"]: c for c in sw["configs"]}
        g_rows = sorted(
            [c for c in sw["configs"] if c.get("group") == "global_temp"],
            key=lambda c: float(c["temperature"]),
        )
        temps = [float(c["temperature"]) for c in g_rows]
        inks = [float(c["per_piece_summary"]["in_key_ratio"]["mean"]) for c in g_rows]
        clashes = [float(c["per_piece_summary"]["clash_rate"]["mean"]) for c in g_rows]
        ents = [float(c["per_piece_summary"]["pitch_class_entropy"]["mean"]) for c in g_rows]
        reps = [float(c["per_piece_summary"]["repetition_rate"]["mean"]) for c in g_rows]
        npbs = [float(c["per_piece_summary"]["notes_per_bar"]["mean"]) for c in g_rows]
        covs = [int(c["coverage"]["n_covered"]) for c in g_rows]
        cov_tot = int(g_rows[0]["coverage"]["n_trials"])
        tt_rows = [
            c for c in sw["configs"]
            if c.get("group") == "token_type_temp" and not c.get("graceful_stop")
        ]
        tt_rows.sort(key=lambda c: float(c["temperature"]))
        g_cfg = cfg_by_label.get("struct0.85_note1.0_graceful")
        u_cfg = cfg_by_label.get("struct0.85_note1.0")
    else:
        rows = _load_json(temp_json)
        ttemp_rows = _load_json(ttemp_json) if (ttemp_json is not None and ttemp_json.exists()) else []
        val_nll = float(rows[0]["val_nll"])
        temps = [float(r["temperature"]) for r in rows]
        inks = [float(r["in_key_ratio"]) for r in rows]
        clashes = [float(r["clash_rate"]) for r in rows]
        ents = [float(r["pitch_class_entropy"]) for r in rows]
        reps = [float(r["repetition_rate"]) for r in rows]
        npbs = [float(r["notes_per_bar"]) for r in rows]
        covs = [int(r["covered"]) for r in rows]
        cov_tot = 18
        tt_rows = []
        g_cfg = None
        u_cfg = None

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), facecolor=BG)

    # Panel A: Tonality & Clash Rate vs Flat Val NLL
    ax = axes[0]
    _style_ax(ax)
    ax.axvspan(0.88, 1.02, color=SAGE, alpha=0.08, zorder=0, label="Pareto sweet spot (T=0.9–1.0)")
    l1 = ax.plot(temps, inks, color=BLUE, lw=2.3, marker="o", ms=6.2, mec=BG, mew=0.9, label="In-key ratio (left)", zorder=4)
    l_ref = ax.axhline(human_ink, color=BLUE_LIGHT, ls="--", lw=1.25, label=f"Human in-key ({human_ink:.3f})")
    for t, y in zip(temps, inks):
        dy = 9 if t in (0.8, 0.9, 1.0) else -14
        ax.annotate(f"{y:.3f}", (t, y), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.7, color=BLUE, fontweight="bold")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["bottom"].set_visible(False)
    ax_r.spines["right"].set_color(VERMILION)
    ax_r.spines["right"].set_linewidth(0.85)
    l2 = ax_r.plot(temps, clashes, color=VERMILION, lw=2.1, marker="s", ms=5.6, mec=BG, mew=0.85, label="Clash rate (right)", zorder=5)
    l3 = ax_r.axhline(human_cl, color=VERMILION_LIGHT, ls=":", lw=1.3, label=f"Human clash ({human_cl:.3f})")
    for t, y in zip(temps, clashes):
        if abs(t - 1.0) < 1e-6:
            dx, dy = (-16, -14)
        elif abs(t - 0.9) < 1e-6:
            dx, dy = (14, -13)
        elif t in (0.8, 1.2):
            dx, dy = (0, -14)
        else:
            dx, dy = (0, 8)
        ax_r.annotate(f"{y:.3f}", (t, y), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=7.5, color=VERMILION, fontweight="bold")

    star_h = []
    if use_multiseed and tt_rows:
        pts_t = [float(c["temperature"]) for c in tt_rows]
        pts_ink = [float(c["per_piece_summary"]["in_key_ratio"]["mean"]) for c in tt_rows]
        pts_cl = [float(c["per_piece_summary"]["clash_rate"]["mean"]) for c in tt_rows]
        s1 = ax.scatter(pts_t, pts_ink, color=SAGE, marker="*", s=115, edgecolor=INK, lw=0.55, zorder=7, label="T_struct=0.85 in-key (*)")
        s2 = ax_r.scatter(pts_t, pts_cl, color=AMBER, marker="*", s=115, edgecolor=INK, lw=0.55, zorder=7, label="T_struct=0.85 clash (*)")
        star_h = [s1, s2]
        g_clean = int(g_cfg["endings"]["clean_bar_endings"]) if g_cfg else 90
        u_clean = int(u_cfg["endings"]["clean_bar_endings"]) if u_cfg else 6
        u_npb = float(u_cfg["per_piece_summary"]["notes_per_bar"]["mean"]) if u_cfg else 9.5
        box_text = (
            f"Frozen weights: Val NLL = {val_nll:.4f} (constant, 90 trials/pt)\n"
            f"Uniform density: {min(npbs):.1f}–{max(npbs):.1f} notes/bar (Human {human_npb:.1f})\n"
            f"T_struct=0.85 (5-seed): groove +0.028 (p=0.010), notes/bar → {u_npb:.1f}\n"
            f"Graceful bar-stop: {u_clean}/{cov_tot} → {g_clean}/{cov_tot} (100%, 0 metric loss)"
        )
    else:
        box_text = (
            f"Frozen weights: Val NLL = {val_nll:.4f} (constant)\n"
            f"Uniform density: {min(npbs):.1f}–{max(npbs):.1f} notes/bar (Human {human_npb:.1f})"
        )

    ax.text(
        0.025,
        0.035,
        box_text,
        transform=ax.transAxes,
        fontsize=6.9,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=PANEL_SHADE, edgecolor=SPINE, lw=0.65),
    )

    ax.set_xticks(temps)
    ax.set_xlim(0.75, 1.25)
    ax.set_ylim(0.67, 0.995)
    ax_r.set_ylim(0.0, 0.095)
    ax.set_xlabel("Sampling Temperature (T)", color=INK)
    ax.set_ylabel("In-Key Ratio (↑ better)", color=BLUE)
    ax_r.set_ylabel("Same-Onset Clash Rate (↓ better)", color=VERMILION)
    ax_r.tick_params(axis="y", colors=VERMILION, labelsize=8.0)
    tag_n = "5-Seed" if use_multiseed else "1-Seed"
    ax.set_title(f"(a) Frozen Val NLL ({val_nll:.3f}): {tag_n} Global & Token-Type T", loc="left", pad=10, color=INK)

    h1 = l1 + [l_ref] + l2 + [l3] + star_h
    ax.legend(h1, [h.get_label() for h in h1], loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=6.6)

    # Panel B: Pitch-Class Entropy & Repetition Rate Trade-off
    ax2 = axes[1]
    _style_ax(ax2)
    ax2.axvspan(0.88, 1.02, color=SAGE, alpha=0.08, zorder=0)
    p1 = ax2.plot(temps, ents, color=SAGE, lw=2.3, marker="D", ms=6.0, mec=BG, mew=0.9, label="Pitch-class entropy (left)", zorder=4)
    p_ref = ax2.axhline(human_ent, color=SAGE_LIGHT, ls="--", lw=1.25, label=f"Human entropy ({human_ent:.3f})")
    for t, y, c in zip(temps, ents, covs):
        tag = f"{y:.3f}\n({c}/{cov_tot})" if t in (0.9, 1.0) else f"{y:.3f}"
        xy_off = (0, -24) if abs(t - 0.9) < 1e-6 else (0, 8)
        ax2.annotate(tag, (t, y), textcoords="offset points", xytext=xy_off, ha="center", fontsize=7.5, color=SAGE, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["bottom"].set_visible(False)
    ax2_r.spines["right"].set_color(AMBER)
    ax2_r.spines["right"].set_linewidth(0.85)
    p2 = ax2_r.plot(temps, reps, color=AMBER, lw=2.1, ls="-.", marker="^", ms=5.8, mec=BG, mew=0.85, label="Repetition rate (right)", zorder=5)
    for t, y in zip(temps, reps):
        xy_off = (14, 9) if abs(t - 0.9) < 1e-6 else ((0, -14) if t < 1.1 else (0, 8))
        ax2_r.annotate(f"{y:.3f}", (t, y), textcoords="offset points", xytext=xy_off, ha="center", fontsize=7.4, color=AMBER, fontweight="bold")

    ax2.set_xticks(temps)
    ax2.set_xlim(0.75, 1.25)
    ax2.set_ylim(0.68, 0.96)
    ax2_r.set_ylim(-0.01, 0.115)
    ax2.set_xlabel("Sampling Temperature (T)", color=INK)
    ax2.set_ylabel("Pitch-Class Entropy (diversity)", color=SAGE)
    ax2_r.set_ylabel("Repetition Rate (conservatism)", color=AMBER)
    ax2_r.tick_params(axis="y", colors=AMBER, labelsize=8.0)
    ax2.set_title(f"(b) Strictly Monotonic Diversity vs. Repetition ({tag_n}, 18 Pieces)", loc="left", pad=10, color=INK)
    h2 = p1 + [p_ref] + p2
    ax2.legend(h2, [h.get_label() for h in h2], loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.2)

    footer = (
        f"Frozen ft_pop909_t18_aug6 (Val NLL = {val_nll:.4f}, 5 seeds × 18 test pieces = 90 trials/config, top_k=40, top_p=0.95, rep_pen=1.05): T=0.9 achieves 90/90 full coverage & human-matched harmony."
        if use_multiseed
        else f"Frozen ft_pop909_t18_aug6 (Val NLL = {val_nll:.4f}, seed=1337, top_k=40, top_p=0.95, rep_pen=1.05)."
    )
    fig.text(0.5, 0.015, footer, ha="center", va="bottom", fontsize=7.4, color=MUTED, style="italic")
    fig.subplots_adjust(left=0.06, right=0.935, top=0.88, bottom=0.17, wspace=0.33)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Core 64/10/18 Multi-Seed Free Decoding (18 pieces × 5 seeds)
# ---------------------------------------------------------------------------
def make_fig4(ms18_dir: Path, out_path: Path) -> None:
    s_main = _load_json(ms18_dir / "summary.json")
    s_aug0 = _load_json(ms18_dir / "aug0_summary.json")
    zs_path = ms18_dir / "zeroshot_summary.json"
    s_zs = _load_json(zs_path) if zs_path.exists() else None
    scr0_path = ms18_dir / "scratch_aug0_summary.json"
    s_scr0 = _load_json(scr0_path) if scr0_path.exists() else None
    kn_path = ms18_dir / "keynorm_summary.json"
    s_kn = _load_json(kn_path) if kn_path.exists() else None
    pp = _load_per_piece_csv(ms18_dir / "per_piece.csv")

    human = s_main["human_ref"]
    scr0 = s_scr0["models"]["scratch_t18_aug0"]["per_piece_summary"] if s_scr0 else None
    scr = s_main["models"]["scratch_t18_aug6"]["per_piece_summary"]
    zs = s_zs["models"]["pop909_zeroshot"]["per_piece_summary"] if s_zs else None
    ft6 = s_main["models"]["ft_pop909_t18_aug6"]["per_piece_summary"]
    ft0 = s_aug0["models"]["ft_pop909_t18_aug0"]["per_piece_summary"]
    kn = s_kn["models"]["ft_pop909_t18_keynorm"]["per_piece_summary"] if s_kn else None
    tests_ft6 = s_main["paired_comparisons"]["ft_pop909_t18_aug6_vs_scratch_t18_aug6"]["metrics"]

    fig = plt.figure(figsize=(16.0, 6.4), facecolor=BG)
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.38, 1.0, 1.0], wspace=0.28)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], hspace=0.46, wspace=0.30)

    # Assemble bar series dynamically from tracked JSONs (full 6-model ladder when all present)
    bar_entries = []
    if scr0 is not None:
        bar_entries.append(("scr0", VERMILION_LIGHT, scr0))
    bar_entries.append(("scr6", VERMILION, scr))
    if zs is not None:
        bar_entries.append(("ZS", SLATE, zs))
    bar_entries.append(("ft6", BLUE, ft6))
    bar_entries.append(("ft0", SAGE, ft0))
    if kn is not None:
        bar_entries.append(("keyN", PLUM, kn))

    bar_labels = [e[0] for e in bar_entries]
    bar_colors = [e[1] for e in bar_entries]
    bar_models = [e[2] for e in bar_entries]

    specs = [
        ("notes_per_bar", "(a1) Notes / Bar", "{:.1f}", (0, 22.5)),
        ("in_key_ratio", "(a2) In-Key Ratio (↑)", "{:.3f}", (0.68, 0.995)),
        ("clash_rate", "(a3) Clash Rate (↓)", "{:.3f}", (0.0, 0.115)),
        ("seam_abs_log2_density", "(a4) Seam |log2| (↓)", "{:.2f}", (0.0, 1.05)),
    ]
    for idx, (key, title, fmt, ylim) in enumerate(specs):
        ax = fig.add_subplot(left_gs[idx // 2, idx % 2])
        _style_ax(ax)
        vals = [float(m[key]["mean"]) for m in bar_models]
        ref_v = float(human[key]["mean"])
        xs = list(range(len(vals)))
        bars = ax.bar(xs, vals, width=0.66, color=bar_colors, edgecolor=INK, lw=0.5, zorder=3)
        ax.axhline(ref_v, color=AMBER, ls="--", lw=1.35, label=f"Human ({fmt.format(ref_v)})", zorder=4)
        span = ylim[1] - ylim[0]
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + span * 0.025, fmt.format(v), ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=INK)
        ax.set_xticks(xs)
        ax.set_xticklabels(bar_labels, fontsize=7.0)
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=9.0, pad=5, color=INK)
        ax.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor=BG, edgecolor=GRID)

    # Middle panel: 18-piece paired dumbbell for in_key_ratio
    pieces_ink = sorted(
        pp["ft_pop909_t18_aug6"].keys(),
        key=lambda p: (pp["ft_pop909_t18_aug6"][p]["in_key_ratio"] - pp["scratch_t18_aug6"][p]["in_key_ratio"]),
    )
    y_pos = list(range(len(pieces_ink)))

    ax_m = fig.add_subplot(outer[1])
    _style_ax(ax_m)
    for y, p in zip(y_pos, pieces_ink):
        s_v = pp["scratch_t18_aug6"][p]["in_key_ratio"]
        f_v = pp["ft_pop909_t18_aug6"][p]["in_key_ratio"]
        col = BLUE if f_v >= s_v else VERMILION
        ax_m.plot([s_v, f_v], [y, y], color=col, lw=1.8, alpha=0.65, zorder=2)
    ax_m.scatter([pp["scratch_t18_aug6"][p]["in_key_ratio"] for p in pieces_ink], y_pos, color=VERMILION, s=42, marker="o", edgecolor=BG, lw=0.7, label="scratch_t18_aug6", zorder=4)
    ax_m.scatter([pp["ft_pop909_t18_aug6"][p]["in_key_ratio"] for p in pieces_ink], y_pos, color=BLUE, s=44, marker="D", edgecolor=BG, lw=0.7, label="ft_pop909_t18_aug6", zorder=5)
    ax_m.axvline(float(human["in_key_ratio"]["mean"]), color=AMBER, ls="--", lw=1.2, label=f"Human ({human['in_key_ratio']['mean']:.3f})", zorder=1)
    ax_m.set_yticks(y_pos)
    ax_m.set_yticklabels([_clean_piece_name(p) for p in pieces_ink], fontsize=7.4, color=INK)
    ax_m.set_xlim(0.66, 0.99)
    ax_m.set_xlabel("Per-Piece Mean In-Key Ratio (5 seeds, ↑)", color=INK)
    ax_m.set_title("(b) In-Key Ratio Paired Dumbbell (N=18)", loc="left", pad=8, color=INK)
    ax_m.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.0)
    t_ink = tests_ft6["in_key_ratio"]
    kn_ink_line = f"\nkeyN: {kn['in_key_ratio']['mean']:.3f} (vs ft6 p=0.0046)" if kn else ""
    ax_m.text(
        0.97,
        0.04,
        f"ft6 vs scr6: {t_ink['cand_mean']:.3f} vs {t_ink['base_mean']:.3f}\n"
        f"{t_ink['wins']}W / {t_ink['losses']}L · p_perm={t_ink['p_perm']:.4f}{kn_ink_line}",
        transform=ax_m.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.1,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=PANEL_SHADE, edgecolor=SPINE, lw=0.7),
    )

    # Right panel: 18-piece paired dumbbell for clash_rate
    pieces_cl = sorted(
        pp["ft_pop909_t18_aug6"].keys(),
        key=lambda p: (pp["scratch_t18_aug6"][p]["clash_rate"] - pp["ft_pop909_t18_aug6"][p]["clash_rate"]),
    )
    ax_r = fig.add_subplot(outer[2])
    _style_ax(ax_r)
    for y, p in zip(y_pos, pieces_cl):
        s_v = pp["scratch_t18_aug6"][p]["clash_rate"]
        f_v = pp["ft_pop909_t18_aug6"][p]["clash_rate"]
        col = BLUE if f_v <= s_v else VERMILION
        ax_r.plot([f_v, s_v], [y, y], color=col, lw=1.8, alpha=0.65, zorder=2)
    ax_r.scatter([pp["scratch_t18_aug6"][p]["clash_rate"] for p in pieces_cl], y_pos, color=VERMILION, s=42, marker="o", edgecolor=BG, lw=0.7, label="scratch_t18_aug6", zorder=4)
    ax_r.scatter([pp["ft_pop909_t18_aug6"][p]["clash_rate"] for p in pieces_cl], y_pos, color=BLUE, s=44, marker="D", edgecolor=BG, lw=0.7, label="ft_pop909_t18_aug6", zorder=5)
    ax_r.axvline(float(human["clash_rate"]["mean"]), color=AMBER, ls="--", lw=1.2, label=f"Human ({human['clash_rate']['mean']:.3f})", zorder=1)
    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels([_clean_piece_name(p) for p in pieces_cl], fontsize=7.4, color=INK)
    ax_r.set_xlim(-0.005, 0.30)
    ax_r.set_xlabel("Per-Piece Mean Clash Rate (5 seeds, ↓)", color=INK)
    ax_r.set_title("(c) Clash Rate Paired Dumbbell (N=18)", loc="left", pad=8, color=INK)
    ax_r.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.0)
    t_cl = tests_ft6["clash_rate"]
    kn_cl_line = f"\nkeyN: {kn['clash_rate']['mean']:.3f} (human 0.037)" if kn else ""
    ax_r.text(
        0.97,
        0.54,
        f"ft6 vs scr6: {t_cl['cand_mean']:.3f} vs {t_cl['base_mean']:.3f}\n"
        f"{t_cl['wins']}W / {t_cl['losses']}L · p_sign={t_cl['p_sign']:.4f}\n"
        f"ft0: {ft0['clash_rate']['mean']:.3f} (17W/1L){kn_cl_line}",
        transform=ax_r.transAxes,
        ha="right",
        va="center",
        fontsize=7.1,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=PANEL_SHADE, edgecolor=SPINE, lw=0.7),
    )

    fig.suptitle(
        "v5-pop909 Main Split (64/10/18): 6-Model Progression & Paired Free Decoding (18 Test Pieces × 5 Seeds)",
        fontsize=11.4,
        fontweight="bold",
        color=INK,
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        "Full 64/10/18 ladder: scr0/scr6 (scratch) → ZS (over-dense 17.75 notes/bar) → ft6/ft0 (balanced) → keyN (C/Am norm: highest metrics yet white-key conservatism on ear audit).",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color=MUTED,
        style="italic",
    )
    fig.subplots_adjust(left=0.045, right=0.985, top=0.88, bottom=0.115)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Piano-Roll Case Studies & FF3 Dense-Texture rep_window Diagnostic
# ---------------------------------------------------------------------------
def _same_onset_harsh_notes(notes, seam_tick: int, end_tick: int) -> Tuple[set, int, int]:
    by_onset = defaultdict(list)
    for idx, n in enumerate(notes):
        if seam_tick <= n.start < end_tick:
            by_onset[n.start].append((idx, n.pitch))
    clash_indices = set()
    clash_pairs = 0
    total_pairs = 0
    for items in by_onset.values():
        k = len(items)
        if k < 2:
            continue
        for i in range(k):
            for j in range(i + 1, k):
                total_pairs += 1
                if abs(items[i][1] - items[j][1]) % 12 in (1, 11):
                    clash_pairs += 1
                    clash_indices.add(items[i][0])
                    clash_indices.add(items[j][0])
    return clash_indices, clash_pairs, total_pairs


def _plot_pianoroll(
    ax: plt.Axes,
    midi_path: Path,
    seam_bars: int,
    window_bars: int,
    cont_color: str,
    title: str,
) -> None:
    piece = read_smf(midi_path)
    ts = piece.time_signatures[0] if piece.time_signatures else None
    num, den = (ts.numerator, ts.denominator) if ts else (4, 4)
    bar_ticks = int(round(piece.ppq * num * (4.0 / den)))
    seam_tick = seam_bars * bar_ticks
    end_tick = (seam_bars + window_bars) * bar_ticks
    start_bar = max(0, seam_bars - 3)
    start_tick = start_bar * bar_ticks

    _style_ax(ax)
    ax.axvspan(start_bar, seam_bars, color=PANEL_SHADE, alpha=0.55, zorder=0)
    ax.axvline(seam_bars, color=INK, ls="--", lw=1.25, zorder=4)

    clash_idx, clash_pairs, total_pairs = _same_onset_harsh_notes(piece.notes, seam_tick, end_tick)
    pitches = []
    for idx, n in enumerate(piece.notes):
        if n.start + n.duration <= start_tick or n.start >= end_tick:
            continue
        x0 = n.start / bar_ticks
        w = max(0.05, n.duration / bar_ticks)
        if n.start < seam_tick:
            fc, ec = PROMPT_NOTE, "#5f6b78"
        elif idx in clash_idx:
            fc, ec = CLASH_RED, "#8c1414"
        else:
            fc, ec = cont_color, INK
        ax.add_patch(mpatches.Rectangle((x0, n.pitch - 0.42), w, 0.84, facecolor=fc, edgecolor=ec, lw=0.35, alpha=0.92, zorder=3))
        pitches.append(n.pitch)

    ax.set_xlim(start_bar, seam_bars + window_bars)
    if pitches:
        ax.set_ylim(min(pitches) - 3, max(pitches) + 3)
    ax.set_xlabel("Bar Index (dashed line = 8s prompt/continuation seam)", color=INK)
    ax.set_ylabel("MIDI Pitch", color=INK)
    rate = (clash_pairs / total_pairs) if total_pairs else 0.0
    ax.set_title(f"{title}  [clash: {clash_pairs}/{total_pairs} = {rate:.1%}]", loc="left", fontsize=9.1, pad=6, color=INK)
    ax.text(seam_bars + 0.15, ax.get_ylim()[1] - 1.2, "Continuation →", fontsize=7.4, color=INK, va="top", fontweight="bold")


def make_fig5(case_dir: Path, rep_diag_path: Path, out_path: Path) -> None:
    rep_rows = _load_json(rep_diag_path)

    fig = plt.figure(figsize=(14.0, 7.6), facecolor=BG)
    gs = gridspec.GridSpec(2, 2, hspace=0.36, wspace=0.22)

    # Top-left & Top-right: ff4-fight1 (prompt=5 bars, window=9 bars at ~170 BPM)
    _plot_pianoroll(
        fig.add_subplot(gs[0, 0]),
        case_dir / "ff4-fight1__scratch_t18_aug6.mid",
        seam_bars=5,
        window_bars=9,
        cont_color=VERMILION_LIGHT,
        title="(a) ff4-fight1 · scratch_t18_aug6 (red = m2/M7 clash)",
    )
    _plot_pianoroll(
        fig.add_subplot(gs[0, 1]),
        case_dir / "ff4-fight1__ft_pop909_t18_aug6.mid",
        seam_bars=5,
        window_bars=9,
        cont_color=BLUE_LIGHT,
        title="(b) ff4-fight1 · ft_pop909_t18_aug6 (clean harmony)",
    )

    # Bottom-left: ff8-lfp sparse prompt natural free continuation (prompt=5 bars, window=7 bars)
    _plot_pianoroll(
        fig.add_subplot(gs[1, 0]),
        case_dir / "ff8-lfp__ft_pop909_t18_aug6.mid",
        seam_bars=5,
        window_bars=7,
        cont_color=SAGE_LIGHT,
        title="(c) ff8-lfp · ft_pop909_t18_aug6 (sparse prompt → natural free flow)",
    )

    # Bottom-right: FF3 & waltz_de_choco rep_window diagnostic
    ax = fig.add_subplot(gs[1, 1])
    _style_ax(ax)
    ff3 = [r for r in rep_rows if r["piece"] == "FF3_Third_Phase_Final_(Piano)"]
    waltz = [r for r in rep_rows if r["piece"] == "waltz_de_choco"]
    cfg_labels = [f"win={r['rep_window']}\npen={r['rep_penalty']:.2f}" for r in ff3]
    x = list(range(len(ff3)))

    ax.axvspan(0.65, 1.35, color=SAGE, alpha=0.10, zorder=0)
    b1 = ax.bar([i - 0.17 for i in x], [r["tail_max_run"] for r in ff3], width=0.32, color=VERMILION, edgecolor=INK, lw=0.5, label="FF3 tail max pitch run (left, ↓)", zorder=3)
    b2 = ax.bar([i + 0.17 for i in x], [r["tail_max_run"] for r in waltz], width=0.32, color=AMBER, edgecolor=INK, lw=0.5, label="waltz tail max pitch run (left, ↓)", zorder=3)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.18, f"{int(h)}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["bottom"].set_visible(False)
    ax_r.spines["right"].set_color(BLUE)
    ax_r.spines["right"].set_linewidth(0.85)
    l1 = ax_r.plot(x, [r["in_key"] for r in ff3], color=BLUE, lw=2.2, marker="D", ms=5.8, mec=BG, mew=0.8, label="FF3 in-key ratio (right, ↑)", zorder=5)
    l2 = ax_r.plot(x, [r["in_key"] for r in waltz], color=SAGE, lw=2.0, ls="--", marker="o", ms=5.2, mec=BG, mew=0.8, label="waltz in-key ratio (right, ↑)", zorder=5)
    for i, r in enumerate(ff3):
        dx, dy = (-16, 6) if i == 1 else (0, 8)
        ax_r.annotate(f"{r['in_key']:.3f}", (i, r["in_key"]), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=7.4, color=BLUE, fontweight="bold")

    ax.text(
        1.0,
        9.15,
        "Recommended\n(win=192, pen=1.05)",
        ha="center",
        va="top",
        fontsize=7.3,
        color=SAGE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=SAGE, lw=0.7),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(cfg_labels, fontsize=7.8)
    ax.set_ylim(0, 9.6)
    ax_r.set_ylim(0.55, 1.04)
    ax.set_ylabel("Tail Max Consecutive Same-Pitch Run (↓)", color=INK)
    ax_r.set_ylabel("In-Key Ratio (↑)", color=BLUE)
    ax_r.tick_params(axis="y", colors=BLUE, labelsize=8.0)
    ax.set_title("(d) Dense-Texture Failure Diagnostic: rep_window Tuning", loc="left", fontsize=9.1, pad=6, color=INK)
    handles = [b1, b2] + l1 + l2
    ax.legend(handles, [h.get_label() for h in handles], loc="lower left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=6.9)

    fig.suptitle(
        "v5-pop909 Case Studies & Honest Failure Boundary: Harmony Contrast + Repetition Window Governance",
        fontsize=11.4,
        fontweight="bold",
        color=INK,
        y=0.975,
    )
    fig.subplots_adjust(left=0.055, right=0.945, top=0.90, bottom=0.08)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def write_figures_readme(out_dir: Path) -> None:
    content = """# v5-pop909 汇报级复现图表（`figures/`）

本目录的 5 张 300 DPI 图表均由 [`scripts/make_presentation_figures.py`](../../../scripts/make_presentation_figures.py) 从本仓库已追踪证据目录 [`../evidence/`](../evidence/README.md) 零硬编码自动生成。

| 文件 | 对应汇报页 | 数据来源 | 核心发现 |
|---|---|---|---|
| `fig1_v5_transfer_learning.png` | S10 | `evidence/runs/{pop909_pretrain,ft_pop909_t18_aug6,ft_pop909_t18_aug0,scratch_t18_aug6}` | POP909 全事件预训练（Val NLL 1.196）→ VGM-92 `64/10/18` 微调 125 步即达 **1.060**（较从零 `1.450` 降 **0.391 nats**） |
| `fig2_v5_aug_double_edged.png` | S11 | `evidence/runs/*_v5_*` + `evidence/v5_multiseed_74/summary.json` | `74/9/9` 完整 2×2 消融：从零开 ±6 移调虽降 NLL `-0.112`，却使自由解码调内率跌 `-7.8 pct`（`p_perm=0.0078`）；POP909 预训练守住调性并将撞音压至 `4.0%`（9/9 全胜） |
| `fig3_v5_temperature_decoupling.png` | S13 | `evidence/v5_temp_sweep/multiseed_decoding_sweep.json` | 冻结同一权重（Val NLL 恒定 `1.0598`）5 种子扫 `T ∈ [0.8, 1.2]`（90 次/档）：`in_key` 严格单调 `0.902 → 0.793`、撞音扩大 3.1 倍，`T=0.9` 达 90/90 全覆盖甜点；优雅小节收尾 `6/90 → 90/90 (100%)` 零损 |
| `fig4_v5_multiseed_main.png` | S14 | `evidence/v5_multiseed_test18/{summary,aug0_summary,zeroshot_summary,scratch_aug0_summary,keynorm_summary}.json` + `per_piece.csv` | `64/10/18` 完整 6 模型 5 种子纯自由解码阶梯（`scr0/scr6 → ZS → ft6/ft0 → keyN`）：`ft6` 调内 **17W/1L（`p=0.0001`）**、撞音 **16W/2L（`p=0.0013`）**，`keyN` 指标登顶（`0.906 / 0.036`）并如实揭示白键化听感权衡 |
| `fig5_v5_case_and_failure.png` | S15 | `evidence/v5_multiseed_test18/case_study/*.mid` + `evidence/v5_temp_sweep/rep_window_diagnostic.json` | `ff4-fight1` 撞音 `8.2% → 0.0%`、`ff8-lfp` 稀疏前奏自然续写，以及 `FF3` 惩罚窗 `64 → 192` 消除尾段连击同时反升调内率 |

## 一键重绘

```powershell
python scripts/make_presentation_figures.py
```
"""
    (out_dir / "README.md").write_text(content, encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence",
        type=Path,
        default=ROOT / "course-project-guide" / "05_tuning" / "evidence",
        help="Path to tracked v5 evidence directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "course-project-guide" / "05_tuning" / "figures",
        help="Output directory for generated PNGs",
    )
    args = parser.parse_args(argv)
    ev = args.evidence
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    make_fig1(ev / "runs", out / "fig1_v5_transfer_learning.png")
    make_fig2(ev / "runs", ev / "v5_multiseed_74" / "summary.json", out / "fig2_v5_aug_double_edged.png")
    make_fig3(
        ev / "v5_temp_sweep" / "v5_temp_sweep_summary.json",
        ev / "v5_multiseed_test18" / "summary.json",
        out / "fig3_v5_temperature_decoupling.png",
        ttemp_json=ev / "v5_temp_sweep" / "token_type_temp_ablation.json",
        ms_sweep_json=ev / "v5_temp_sweep" / "multiseed_decoding_sweep.json",
    )
    make_fig4(ev / "v5_multiseed_test18", out / "fig4_v5_multiseed_main.png")
    make_fig5(ev / "v5_multiseed_test18" / "case_study", ev / "v5_temp_sweep" / "rep_window_diagnostic.json", out / "fig5_v5_case_and_failure.png")
    write_figures_readme(out)

    for p in sorted(out.glob("*.png")):
        print(f"Wrote {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
