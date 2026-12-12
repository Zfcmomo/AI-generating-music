"""多随机种子纯自由解码配对评测 + 原曲节奏延续性实证诊断。

两种用法：

1. 多随机种子纯自由解码评测（主模式，自动附带原曲延续性诊断）：
   python scripts/eval_multiseed.py \
       --models scratch=runs/scratch_92_v5/checkpoints/best.pt \
                ft_pop909=runs/ft_pop909_lr1e4_aug6/checkpoints/best.pt \
       --data data/processed --split test \
       --seeds 1337,2024,3407,42,777 \
       --out reports/multiseed_eval

2. 原曲节奏延续性独立审计（不需要模型权重）：
   python scripts/eval_multiseed.py --audit-continuity \
       --data data/processed --out reports/continuity_audit

设计原则：
- 自由解码生成契约：完整小节切 prompt、自由解码显式强制首个 ``Bar`` 进入下一小节、校验模型与数据词表一致、严格检查续写覆盖目标窗口且绝不补静音；
- 指标口径与 ``musicgen.metrics.core`` 严格一致，所有指标都在固定窗 ``[seam_bar, seam_bar + window_bars)`` 上计算，同时计算 ``human_ref`` 真曲续写基线；
- 统计检验先按曲目聚合跨所有成功种子的均值（消除同曲多种子的伪重复），再在逐曲均值上做
  精确双侧符号检验 ``p_sign``、精确/蒙特卡洛配对置换检验 ``p_perm``、以及 2,000 次固定种子
  Bootstrap 95% 置信区间（零 scipy 依赖，仅用 numpy + 标准库）。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.generate import cut_prompt, load_generator  # noqa: E402
from musicgen.metrics.core import PieceFeatures, compute_metrics, pitch_class_js_divergence  # noqa: E402
from musicgen.midi_io import Note, Piece, TempoChange, TimeSignature, write_smf  # noqa: E402


# ---------------------------------------------------------------------------
# 指标目录与方向定义
# ---------------------------------------------------------------------------
CORE_METRICS: Tuple[str, ...] = (
    "notes_per_bar",
    "mean_duration_steps",
    "in_key_ratio",
    "pitch_class_entropy",
    "clash_rate",
    "groove_consistency",
    "seam_abs_log2_density",
    "prompt_cont_pc_js",
)

HUMAN_DIST_METRICS: Tuple[str, ...] = (
    "abs_err_notes_per_bar",
    "abs_err_seam_abs_log2_density",
    "abs_err_groove_consistency",
    "abs_err_mean_duration_steps",
    "abs_err_pitch_class_entropy",
)

METRIC_DIRECTIONS: Dict[str, Optional[bool]] = {
    "notes_per_bar": None,
    "mean_duration_steps": None,
    "in_key_ratio": True,
    "pitch_class_entropy": None,
    "clash_rate": False,
    "groove_consistency": None,
    "seam_abs_log2_density": False,
    "prompt_cont_pc_js": False,
    "abs_err_notes_per_bar": False,
    "abs_err_seam_abs_log2_density": False,
    "abs_err_groove_consistency": False,
    "abs_err_mean_duration_steps": False,
    "abs_err_pitch_class_entropy": False,
}

METRIC_LABELS: Dict[str, str] = {
    "notes_per_bar": "每小节音符数 (notes/bar)",
    "mean_duration_steps": "平均时值 (1/16格)",
    "in_key_ratio": "调内音比例 (in_key_ratio)",
    "pitch_class_entropy": "音级分布熵 (pc_entropy)",
    "clash_rate": "同起音撞音率 (clash_rate)",
    "groove_consistency": "节奏型一致性 (groove)",
    "seam_abs_log2_density": "接缝密度跳变 |log2|",
    "prompt_cont_pc_js": "前后音级JS散度 (prompt_cont_pc_js)",
    "abs_err_notes_per_bar": "|notes_per_bar - human|",
    "abs_err_seam_abs_log2_density": "|seam_|log2| - human|",
    "abs_err_groove_consistency": "|groove - human|",
    "abs_err_mean_duration_steps": "|mean_dur - human|",
    "abs_err_pitch_class_entropy": "|pc_entropy - human|",
}


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def _sha12(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def _code_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for relative in (
        "src/musicgen/prompt_cut.py",
        "src/musicgen/generate.py",
        "src/musicgen/sampling.py",
        "src/musicgen/tokenizer.py",
        "src/musicgen/midi_io.py",
        "src/musicgen/metrics/core.py",
        "scripts/eval_multiseed.py",
    ):
        path = root / relative
        digest.update(relative.encode("utf-8"))
        digest.update(path.read_bytes() if path.exists() else b"")
    return digest.hexdigest()[:12]


def _note_keys(piece: Piece) -> List[Tuple[int, int, int, int]]:
    return sorted((n.start, n.pitch, n.duration, n.velocity) for n in piece.notes)


def _clean_json(obj: Any) -> Any:
    """递归把 numpy 标量/数组及 NaN/Inf 转成严格合法 JSON 值。"""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    return obj


def _fmt(val: Optional[float], digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "-"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "-"
    if math.isnan(f) or math.isinf(f):
        return "-"
    return f"{f:+.{digits}f}" if signed else f"{f:.{digits}f}"


def _csv_val(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return "" if (math.isnan(f) or math.isinf(f)) else round(f, 6)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    return val


def summarize_distribution(values: Sequence[float]) -> Dict[str, Any]:
    """对有限数值做稳健描述统计：n, mean, std, median, q25, q75, iqr, p90, min, max。"""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "p90": None,
            "min": None,
            "max": None,
        }
    q25, med, q75, p90 = np.percentile(arr, [25.0, 50.0, 75.0, 90.0])
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 6),
        "median": round(float(med), 6),
        "q25": round(float(q25), 6),
        "q75": round(float(q75), 6),
        "iqr": round(float(q75 - q25), 6),
        "p90": round(float(p90), 6),
        "min": round(float(arr.min()), 6),
        "max": round(float(arr.max()), 6),
    }


# ---------------------------------------------------------------------------
# 统计检验（零 scipy 依赖：精确符号检验 + 精确/蒙特卡洛配对置换 + Bootstrap CI）
# ---------------------------------------------------------------------------
def exact_sign_test_pvalue(wins: int, losses: int) -> float:
    """精确双侧符号检验 p 值（二项分布 p=0.5，剔除平局）。

    例：6W 0L 3T → n=6, k=0 → 2 * C(6,0) / 2^6 = 0.03125
        4W 1L 4T → n=5, k=1 → 2 * (C(5,0) + C(5,1)) / 2^5 = 0.375
    """
    n = int(wins) + int(losses)
    if n <= 0:
        return 1.0
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1))
    # 精确计算 2 * tail / 2^n，避免极大 n 时浮点溢出
    if n <= 1000:
        return float(min(1.0, math.ldexp(float(tail), 1 - n)))
    log2_p = 1.0 + math.log2(tail) - float(n)
    return float(min(1.0, 2.0 ** log2_p)) if log2_p > -1074.0 else 0.0


def _paired_finite(cand: Sequence[float], base: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    a = np.asarray(cand, dtype=np.float64)
    b = np.asarray(base, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"配对数组长度不一致: {a.shape} vs {b.shape}")
    mask = np.isfinite(a) & np.isfinite(b)
    return a[mask], b[mask]


def paired_sign_test(
    cand: Sequence[float],
    base: Sequence[float],
    *,
    higher_is_better: Optional[bool] = True,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """逐曲配对精确双侧符号检验。

    - ``higher_is_better=True``：``cand > base + tol`` 记为胜 (win)
    - ``higher_is_better=False``：``cand < base - tol`` 记为胜 (win)
    - ``higher_is_better=None``：``cand > base + tol`` 记为胜 (正向差值数)，仅表方向
    """
    a, b = _paired_finite(cand, base)
    diff = a - b
    n_pos = int(np.sum(diff > tol))
    n_neg = int(np.sum(diff < -tol))
    ties = int(diff.size - n_pos - n_neg)
    if higher_is_better is False:
        wins, losses = n_neg, n_pos
    else:
        wins, losses = n_pos, n_neg
    return {
        "n": int(diff.size),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "n_nonzero": wins + losses,
        "p_sign": exact_sign_test_pvalue(wins, losses),
    }


def paired_permutation_test(
    cand: Sequence[float],
    base: Sequence[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 1337,
    exact_threshold: int = 13,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """双侧配对符号翻转置换检验（无正态假设，零 scipy 依赖）。

    当有效配对数 ``n <= exact_threshold``（如 n=9 时 2^9=512）直接做**精确**全部
    ``2^n`` 符号翻转枚举；当 ``n > exact_threshold``（如 n=18）做固定种子
    ``n_resamples`` 次蒙特卡洛符号翻转置换（含 Phipson-Smyth +1 校正）。
    """
    a, b = _paired_finite(cand, base)
    n = int(a.size)
    if n == 0:
        return {
            "n": 0,
            "mean_diff": None,
            "p_perm": 1.0,
            "method": "empty",
            "n_resamples": 0,
        }
    diff = a - b
    mean_diff = float(diff.mean())
    obs = abs(mean_diff)
    if obs <= tol and float(np.max(np.abs(diff))) <= tol:
        return {
            "n": n,
            "mean_diff": mean_diff,
            "p_perm": 1.0,
            "method": "degenerate",
            "n_resamples": 0,
        }

    if n <= exact_threshold:
        n_total = 1 << n
        # 构造 (2^n, n) 的 {-1, +1} 符号矩阵
        ints = np.arange(n_total, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(n, dtype=np.uint32)[None, :]) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_abs = np.abs((signs @ diff) / float(n))
        exceed = int(np.sum(perm_abs >= obs - tol))
        return {
            "n": n,
            "mean_diff": mean_diff,
            "p_perm": float(exceed / n_total),
            "method": "exact",
            "n_resamples": n_total,
        }

    rng = np.random.default_rng(seed)
    exceed = 0
    chunk = 2000
    remaining = int(n_resamples)
    while remaining > 0:
        batch = min(chunk, remaining)
        signs = rng.integers(0, 2, size=(batch, n), dtype=np.int8) * 2 - 1
        perm_abs = np.abs((signs.astype(np.float64) @ diff) / float(n))
        exceed += int(np.sum(perm_abs >= obs - tol))
        remaining -= batch
    p_val = float((1 + exceed) / (int(n_resamples) + 1))
    return {
        "n": n,
        "mean_diff": mean_diff,
        "p_perm": p_val,
        "method": "monte_carlo",
        "n_resamples": int(n_resamples),
    }


def paired_bootstrap_ci(
    cand: Sequence[float],
    base: Sequence[float],
    *,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 1337,
) -> Dict[str, Any]:
    """配对差值 ``cand - base`` 的均值 Bootstrap 置信区间（固定种子，零 scipy）。"""
    a, b = _paired_finite(cand, base)
    n = int(a.size)
    if n == 0:
        return {
            "n": 0,
            "mean_diff": None,
            "ci_low": None,
            "ci_high": None,
            "significant": False,
        }
    diff = a - b
    mean_diff = float(diff.mean())
    if n == 1:
        return {
            "n": 1,
            "mean_diff": mean_diff,
            "ci_low": mean_diff,
            "ci_high": mean_diff,
            "significant": False,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diff[idx].mean(axis=1)
    alpha = (1.0 - float(ci)) * 50.0
    lo, hi = np.percentile(boot_means, [alpha, 100.0 - alpha])
    lo_f, hi_f = float(lo), float(hi)
    return {
        "n": n,
        "mean_diff": mean_diff,
        "ci_low": lo_f,
        "ci_high": hi_f,
        "significant": bool(lo_f > 0.0 or hi_f < 0.0),
    }


def paired_compare_vectors(
    cand: Sequence[float],
    base: Sequence[float],
    *,
    higher_is_better: Optional[bool] = None,
    tol: float = 1e-9,
    n_perm: int = 10_000,
    n_boot: int = 2000,
    seed: int = 1337,
) -> Dict[str, Any]:
    """对逐曲均值向量执行全套非参数配对检验（符号 + 置换 + Bootstrap CI）。"""
    a, b = _paired_finite(cand, base)
    diff = a - b
    sign = paired_sign_test(a, b, higher_is_better=higher_is_better, tol=tol)
    perm = paired_permutation_test(a, b, n_resamples=n_perm, seed=seed)
    boot = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed + 17)
    return {
        "n_paired": int(diff.size),
        "higher_is_better": higher_is_better,
        "cand_mean": round(float(a.mean()), 6) if a.size else None,
        "cand_median": round(float(np.median(a)), 6) if a.size else None,
        "base_mean": round(float(b.mean()), 6) if b.size else None,
        "base_median": round(float(np.median(b)), 6) if b.size else None,
        "mean_diff": round(float(diff.mean()), 6) if diff.size else None,
        "median_diff": round(float(np.median(diff)), 6) if diff.size else None,
        "wins": sign["wins"],
        "losses": sign["losses"],
        "ties": sign["ties"],
        "p_sign": round(float(sign["p_sign"]), 6),
        "p_perm": round(float(perm["p_perm"]), 6),
        "perm_method": perm["method"],
        "perm_resamples": perm["n_resamples"],
        "ci_low": round(float(boot["ci_low"]), 6) if boot["ci_low"] is not None else None,
        "ci_high": round(float(boot["ci_high"]), 6) if boot["ci_high"] is not None else None,
        "ci_significant": bool(boot["significant"]),
    }


# ---------------------------------------------------------------------------
# 固定窗口音乐指标 & 接缝/节奏网格计算
# ---------------------------------------------------------------------------
def _bar_onset_matrix(
    notes: Sequence[Note],
    *,
    start_tick: int,
    n_bars: int,
    bar_steps: int,
    step_ticks: int,
) -> np.ndarray:
    """返回 shape=(n_bars, bar_steps) 的 0/1 起音网格矩阵。"""
    mat = np.zeros((max(0, int(n_bars)), max(1, int(bar_steps))), dtype=np.int8)
    if n_bars <= 0 or bar_steps <= 0:
        return mat
    bar_ticks = bar_steps * step_ticks
    end_tick = start_tick + n_bars * bar_ticks
    for note in notes:
        if note.start < start_tick or note.start >= end_tick:
            continue
        rel_step = (note.start - start_tick) // step_ticks
        bar_idx = int(rel_step // bar_steps)
        pos = int(rel_step % bar_steps)
        if 0 <= bar_idx < n_bars and 0 <= pos < bar_steps:
            mat[bar_idx, pos] = 1
    return mat


def groove_from_onset_matrix(mat: np.ndarray) -> float:
    """与 musicgen.metrics.core._groove_consistency 同口径：1 - 相邻小节归一化 Hamming 距离。"""
    if mat.shape[0] < 2 or mat.shape[1] <= 0:
        return float("nan")
    diffs = np.abs(mat[:-1].astype(np.int16) - mat[1:].astype(np.int16)).sum(axis=1)
    return float(1.0 - np.mean(diffs / float(mat.shape[1])))


def _density_in_range(notes: Sequence[Note], start_tick: int, bars: int, bar_ticks: int) -> float:
    if bars <= 0 or bar_ticks <= 0:
        return 0.0
    end_tick = start_tick + bars * bar_ticks
    count = sum(1 for n in notes if start_tick <= n.start < end_tick)
    return float(count / float(bars))


def compute_window_metrics(
    notes: Sequence[Note],
    *,
    seam_tick: int,
    window_ticks: int,
    window_bars: int,
    bar_ticks: int,
    pre_bars: int,
    step_ticks: int,
    ppq: int,
    signature: Tuple[int, int],
    bpm: float,
    steps_per_beat: int = 4,
    pre_notes: Optional[Sequence[Note]] = None,
) -> Dict[str, Any]:
    """在固定窗 ``[seam_tick, seam_tick + window_ticks)`` 上计算与现有仓库口径一致的核心指标。"""
    picked = [n for n in notes if seam_tick <= n.start < seam_tick + window_ticks]
    shifted = [
        Note(
            pitch=n.pitch,
            start=n.start - seam_tick,
            duration=max(1, min(n.duration, seam_tick + window_ticks - n.start)),
            velocity=n.velocity,
            channel=n.channel,
        )
        for n in picked
    ]
    us_per_beat = max(1, int(round(60_000_000.0 / max(1e-6, float(bpm)))))
    win_piece = Piece(
        notes=shifted,
        ppq=ppq,
        tempos=[TempoChange(0, us_per_beat)],
        time_signatures=[TimeSignature(0, int(signature[0]), int(signature[1]))],
    )
    core = compute_metrics(PieceFeatures(win_piece, steps_per_beat=steps_per_beat))

    count = len(picked)
    notes_per_bar = float(count / max(1, int(window_bars)))
    if picked:
        durations = [max(1, int(round(n.duration / max(1, step_ticks)))) for n in picked]
        mean_duration_steps = float(sum(durations) / len(durations))
    else:
        mean_duration_steps = 0.0

    pre_src = notes if pre_notes is None else pre_notes
    eff_pre_bars = max(1, int(pre_bars))
    pre_start = max(0, seam_tick - eff_pre_bars * bar_ticks)
    actual_pre_bars = max(1, (seam_tick - pre_start) // max(1, bar_ticks))
    pre_density = _density_in_range(pre_src, pre_start, actual_pre_bars, bar_ticks)

    local_bars = min(2, max(1, int(window_bars)))
    post_2bar_density = _density_in_range(notes, seam_tick, local_bars, bar_ticks)

    seam_abs_log2 = (
        abs(math.log2(notes_per_bar / pre_density))
        if (notes_per_bar > 0.0 and pre_density > 0.0)
        else float("nan")
    )
    seam_2bar_abs_log2 = (
        abs(math.log2(post_2bar_density / pre_density))
        if (post_2bar_density > 0.0 and pre_density > 0.0)
        else float("nan")
    )

    prompt_notes = [n for n in pre_src if n.start < seam_tick]
    prompt_piece = Piece(
        notes=prompt_notes,
        ppq=ppq,
        tempos=[TempoChange(0, us_per_beat)],
        time_signatures=[TimeSignature(0, int(signature[0]), int(signature[1]))],
    )
    prompt_cont_pc_js = (
        pitch_class_js_divergence(prompt_piece, win_piece)
        if (prompt_notes and shifted)
        else float("nan")
    )

    return {
        "notes_in_window": count,
        "notes_per_bar": notes_per_bar,
        "mean_duration_steps": mean_duration_steps,
        "in_key_ratio": float(core["scale_consistency"]),
        "pitch_class_entropy": float(core["pitch_class_entropy"]),
        "clash_rate": float(core["harsh_interval_rate"]),
        "groove_consistency": float(core["groove_consistency"]),
        "onset_polyphony": float(core["mean_polyphony"]),
        "pre_density": pre_density,
        "seam_abs_log2_density": seam_abs_log2,
        "seam_2bar_abs_log2_density": seam_2bar_abs_log2,
        "prompt_cont_pc_js": prompt_cont_pc_js,
    }


# ---------------------------------------------------------------------------
# 模式 2：原曲节奏延续性审计
# ---------------------------------------------------------------------------
def audit_piece_continuity(
    name: str,
    source: Piece,
    tokens: Sequence[int],
    *,
    vocab,
    tokenizer,
    prefix_seconds: float = 8.0,
    seconds: float = 12.0,
    prompt_tokens: int = 320,
    steps_per_beat: int = 4,
    last_bars: int = 2,
    sparse_threshold: float = 4.0,
) -> Dict[str, Any]:
    """对单首原曲在真实接缝前后做节奏延续性与「硬复制末 2 小节模板」重叠审计。"""
    sig = source.time_signatures[0] if source.time_signatures else None
    signature = (sig.numerator, sig.denominator) if sig else (4, 4)
    bpm = float(source.tempo_bpm_at(0))

    cut = cut_prompt(
        tokens,
        vocab=vocab,
        tokenizer=tokenizer,
        time_signature=signature,
        default_bpm=bpm,
        steps_per_beat=steps_per_beat,
        max_tokens=prompt_tokens,
        min_bars=1,
        prefer_seconds=prefix_seconds,
    )
    bar_steps = cut.bar_steps
    step_ticks = cut.step_ticks
    bar_ticks = bar_steps * step_ticks
    seam_bar = cut.bars
    seam_tick = cut.end_tick
    window_bars = max(1, int(seconds // max(1e-6, cut.bar_seconds)))
    window_ticks = window_bars * bar_ticks
    pre_bars = min(max(1, int(last_bars)), seam_bar)

    pre_start_tick = seam_tick - pre_bars * bar_ticks
    pre_density = _density_in_range(source.notes, pre_start_tick, pre_bars, bar_ticks)
    post_density = _density_in_range(source.notes, seam_tick, window_bars, bar_ticks)
    local_bars = min(2, window_bars)
    post_2bar_density = _density_in_range(source.notes, seam_tick, local_bars, bar_ticks)

    seam_abs_log2 = (
        abs(math.log2(post_density / pre_density))
        if (pre_density > 0.0 and post_density > 0.0)
        else float("nan")
    )
    seam_2bar_abs_log2 = (
        abs(math.log2(post_2bar_density / pre_density))
        if (pre_density > 0.0 and post_2bar_density > 0.0)
        else float("nan")
    )
    density_ratio = (post_density / pre_density) if pre_density > 0.0 else float("nan")

    # 真实前后小节的 0/1 起音网格
    prompt_mat = _bar_onset_matrix(
        source.notes, start_tick=0, n_bars=seam_bar, bar_steps=bar_steps, step_ticks=step_ticks
    )
    pre_mat = _bar_onset_matrix(
        source.notes, start_tick=pre_start_tick, n_bars=pre_bars, bar_steps=bar_steps, step_ticks=step_ticks
    )
    cont_mat = _bar_onset_matrix(
        source.notes, start_tick=seam_tick, n_bars=window_bars, bar_steps=bar_steps, step_ticks=step_ticks
    )
    span_mat = np.vstack([pre_mat, cont_mat]) if (pre_mat.size and cont_mat.size) else cont_mat

    groove_prompt = groove_from_onset_matrix(prompt_mat)
    groove_cont = groove_from_onset_matrix(cont_mat)
    groove_seam_span = groove_from_onset_matrix(span_mat)
    groove_boundary = (
        float(1.0 - np.abs(pre_mat[-1].astype(np.int16) - cont_mat[0].astype(np.int16)).sum() / float(bar_steps))
        if (pre_mat.shape[0] >= 1 and cont_mat.shape[0] >= 1)
        else float("nan")
    )

    # 硬复制末 pre_bars 小节模板铺满 window_bars 小节
    template_mat = np.stack([pre_mat[b % pre_bars] for b in range(window_bars)], axis=0)
    inter = int(np.sum((template_mat == 1) & (cont_mat == 1)))
    union = int(np.sum((template_mat == 1) | (cont_mat == 1)))
    pred_onsets = int(np.sum(template_mat == 1))
    true_onsets = int(np.sum(cont_mat == 1))

    tpl_recall = (inter / float(true_onsets)) if true_onsets > 0 else float("nan")
    tpl_precision = (inter / float(pred_onsets)) if pred_onsets > 0 else float("nan")
    tpl_f1 = (2.0 * inter / float(pred_onsets + true_onsets)) if (pred_onsets + true_onsets) > 0 else float("nan")
    tpl_jaccard = (inter / float(union)) if union > 0 else float("nan")
    tpl_hamming_sim = (
        float(1.0 - np.abs(template_mat.astype(np.int16) - cont_mat.astype(np.int16)).sum() / float(template_mat.size))
        if template_mat.size > 0
        else float("nan")
    )
    tpl_exact_bar_rate = float(np.mean(np.all(template_mat == cont_mat, axis=1))) if window_bars > 0 else 0.0

    source_end = max((n.start + n.duration for n in source.notes), default=0)
    covered_window = bool(source_end - seam_tick >= window_ticks - 1 and true_onsets > 0)

    pre_is_empty = bool(pre_density == 0.0)
    pre_is_sparse = bool(pre_density < float(sparse_threshold))
    major_jump_2x = bool(
        (pre_is_empty and post_density > 0.0)
        or (not math.isnan(seam_abs_log2) and seam_abs_log2 >= 1.0)
    )
    sparse_intro_surge = bool(
        (pre_is_empty and post_density > 0.0)
        or (pre_density > 0.0 and (post_density / pre_density) >= 2.0)
    )

    return {
        "name": name,
        "bpm": round(bpm, 2),
        "time_signature": f"{signature[0]}/{signature[1]}",
        "prompt_bars": seam_bar,
        "pre_bars": pre_bars,
        "window_bars": window_bars,
        "seam_seconds": round(cut.boundary_seconds, 3),
        "window_seconds": round(window_bars * cut.bar_seconds, 3),
        "covered_window": covered_window,
        "pre_density": round(pre_density, 4),
        "post_density": round(post_density, 4),
        "post_2bar_density": round(post_2bar_density, 4),
        "density_ratio": density_ratio,
        "seam_abs_log2_density": seam_abs_log2,
        "seam_2bar_abs_log2_density": seam_2bar_abs_log2,
        "groove_prompt": groove_prompt,
        "groove_cont": groove_cont,
        "groove_seam_span": groove_seam_span,
        "groove_boundary": groove_boundary,
        "template_onset_recall": tpl_recall,
        "template_onset_precision": tpl_precision,
        "template_onset_f1": tpl_f1,
        "template_onset_jaccard": tpl_jaccard,
        "template_hamming_similarity": tpl_hamming_sim,
        "template_exact_bar_match_rate": tpl_exact_bar_rate,
        "pre_is_empty": pre_is_empty,
        "pre_is_sparse": pre_is_sparse,
        "major_jump_2x": major_jump_2x,
        "sparse_intro_surge": sparse_intro_surge,
    }


def _summarize_continuity_rows(rows: Sequence[Dict[str, Any]], sparse_threshold: float) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_pieces": 0}
    rate = lambda count: round(float(count / n), 4)
    pre_empty = sum(1 for r in rows if r["pre_is_empty"])
    pre_sparse = sum(1 for r in rows if r["pre_is_sparse"])
    major_jump = sum(1 for r in rows if r["major_jump_2x"])
    surge = sum(1 for r in rows if r["sparse_intro_surge"])
    covered = sum(1 for r in rows if r["covered_window"])
    low_jaccard = sum(
        1
        for r in rows
        if r["template_onset_jaccard"] is not None
        and not math.isnan(float(r["template_onset_jaccard"]))
        and float(r["template_onset_jaccard"]) < 0.5
    )

    return {
        "n_pieces": n,
        "covered_window_count": covered,
        "covered_window_rate": rate(covered),
        "sparse_threshold_notes_per_bar": float(sparse_threshold),
        "pre_empty_count": pre_empty,
        "pre_empty_rate": rate(pre_empty),
        "pre_sparse_count": pre_sparse,
        "pre_sparse_rate": rate(pre_sparse),
        "major_jump_2x_count": major_jump,
        "major_jump_2x_rate": rate(major_jump),
        "sparse_intro_surge_count": surge,
        "sparse_intro_surge_rate": rate(surge),
        "low_template_overlap_lt50_count": low_jaccard,
        "low_template_overlap_lt50_rate": rate(low_jaccard),
        "pre_density": summarize_distribution([r["pre_density"] for r in rows]),
        "post_density": summarize_distribution([r["post_density"] for r in rows]),
        "seam_abs_log2_density": summarize_distribution([r["seam_abs_log2_density"] for r in rows]),
        "seam_2bar_abs_log2_density": summarize_distribution([r["seam_2bar_abs_log2_density"] for r in rows]),
        "groove_prompt": summarize_distribution([r["groove_prompt"] for r in rows]),
        "groove_cont": summarize_distribution([r["groove_cont"] for r in rows]),
        "groove_seam_span": summarize_distribution([r["groove_seam_span"] for r in rows]),
        "groove_boundary": summarize_distribution([r["groove_boundary"] for r in rows]),
        "template_onset_recall": summarize_distribution([r["template_onset_recall"] for r in rows]),
        "template_onset_precision": summarize_distribution([r["template_onset_precision"] for r in rows]),
        "template_onset_f1": summarize_distribution([r["template_onset_f1"] for r in rows]),
        "template_onset_jaccard": summarize_distribution([r["template_onset_jaccard"] for r in rows]),
        "template_hamming_similarity": summarize_distribution([r["template_hamming_similarity"] for r in rows]),
        "template_exact_bar_match_rate": summarize_distribution(
            [r["template_exact_bar_match_rate"] for r in rows]
        ),
    }


def render_continuity_markdown(report: Dict[str, Any]) -> str:
    cfg = report["config"]
    splits = report["splits"]
    all_s = splits.get("all", {})
    lines = [
        "# 原曲节奏延续性实证诊断（Continuity Audit）",
        "",
        f"- 语料目录：`{cfg['data']}` | 有效曲目数：**{all_s.get('n_pieces', 0)}** 首",
        f"- 切缝口径：前奏目标 `{cfg['prefix_seconds']}s`（完整小节边界，上限 `{cfg['prompt_tokens']}` token），"
        f"对比接缝前末 `{cfg['last_bars']}` 小节 vs 接缝后 `{cfg['seconds']}s` 固定小节窗口",
        f"- 稀疏前奏阈值：接缝前末 `{cfg['last_bars']}` 小节平均密度 `< {cfg['sparse_threshold']}` 音/小节",
        "",
        "## 分划分统计汇总（train / val / test / all）",
        "",
        "| 划分 | 曲数 | 接缝密度跳变 \\|log2\\| 中位 [IQR] / p90 | 局部2小节 \\|log2\\| 中位 / p90 | 真实连续 Groove 中位 [IQR] | 硬复制模板起音 Recall 中位 [IQR] | 硬复制模板 Jaccard 中位 [IQR] | 完整小节逐格一致率 | 稀疏前奏占比 | 密度≥2×跳变占比 | 稀疏转密突增(≥2×)占比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split_name in ("train", "val", "test", "all"):
        s = splits.get(split_name)
        if not s or not s.get("n_pieces"):
            continue
        sd = s["seam_abs_log2_density"]
        s2 = s["seam_2bar_abs_log2_density"]
        gr = s["groove_seam_span"]
        rc = s["template_onset_recall"]
        jc = s["template_onset_jaccard"]
        ex = s["template_exact_bar_match_rate"]
        lines.append(
            f"| {split_name} | {s['n_pieces']} "
            f"| {_fmt(sd['median'], 3)} [{_fmt(sd['iqr'], 3)}] / {_fmt(sd['p90'], 3)} "
            f"| {_fmt(s2['median'], 3)} / {_fmt(s2['p90'], 3)} "
            f"| {_fmt(gr['median'], 3)} [{_fmt(gr['iqr'], 3)}] "
            f"| {_fmt(rc['median'], 3)} [{_fmt(rc['iqr'], 3)}] "
            f"| {_fmt(jc['median'], 3)} [{_fmt(jc['iqr'], 3)}] "
            f"| {_fmt(ex['mean'], 3)} "
            f"| {s['pre_sparse_count']}/{s['n_pieces']} ({s['pre_sparse_rate']*100:.1f}%) "
            f"| {s['major_jump_2x_count']}/{s['n_pieces']} ({s['major_jump_2x_rate']*100:.1f}%) "
            f"| {s['sparse_intro_surge_count']}/{s['n_pieces']} ({s['sparse_intro_surge_rate']*100:.1f}%) |"
        )

    if all_s.get("n_pieces"):
        sd = all_s["seam_abs_log2_density"]
        rc = all_s["template_onset_recall"]
        jc = all_s["template_onset_jaccard"]
        ex = all_s["template_exact_bar_match_rate"]
        gr_cont = all_s["groove_cont"]
        gr_span = all_s["groove_seam_span"]
        lines += [
            "",
            "## 核心诊断结论（全体曲目）",
            "",
            f"1. **原曲在 8s 接缝处天然存在显著密度变化**：全体 {all_s['n_pieces']} 首的真实 `seam_abs_log2_density` "
            f"中位数为 **{_fmt(sd['median'], 3)}**（IQR = {_fmt(sd['iqr'], 3)}，Q25={_fmt(sd['q25'], 3)}，"
            f"Q75={_fmt(sd['q75'], 3)}，p90 = **{_fmt(sd['p90'], 3)}**）；有 **{all_s['major_jump_2x_count']}/{all_s['n_pieces']}** "
            f"（**{all_s['major_jump_2x_rate']*100:.1f}%**）的曲目在接缝处发生 ≥2 倍（或 ≤0.5 倍）密度跳变。",
            f"2. **稀疏前奏与段落进入占比高**：接缝前末 {cfg['last_bars']} 小节完全空小节占比 "
            f"**{all_s['pre_empty_count']}/{all_s['n_pieces']}**（{all_s['pre_empty_rate']*100:.1f}%），"
            f"稀疏前奏（<{cfg['sparse_threshold']} 音/小节）占比 **{all_s['pre_sparse_count']}/{all_s['n_pieces']}** "
            f"（**{all_s['pre_sparse_rate']*100:.1f}%**），其中接缝后密度突增 ≥2 倍的占比 "
            f"**{all_s['sparse_intro_surge_count']}/{all_s['n_pieces']}**（**{all_s['sparse_intro_surge_rate']*100:.1f}%**）。"
            "固定节奏模板会把稀疏前奏永久锁死为稀疏复读。",
            f"3. **原曲并不机械复读末 {cfg['last_bars']} 小节**：真实相邻小节 `groove_consistency` "
            f"中位数为 {_fmt(gr_span['median'], 3)}（后续窗内 {_fmt(gr_cont['median'], 3)}），"
            f"但若硬复制末 {cfg['last_bars']} 小节起音模板铺满后续 {cfg['seconds']}s，模板仅能解释真实起音的 "
            f"Recall 中位数 **{_fmt(rc['median'], 3)}**（IQR = {_fmt(rc['iqr'], 3)}）、"
            f"Jaccard 重合度中位数 **{_fmt(jc['median'], 3)}**（IQR = {_fmt(jc['iqr'], 3)}，其中 Jaccard<0.5 的曲目占 "
            f"**{all_s['low_template_overlap_lt50_count']}/{all_s['n_pieces']}** = {all_s['low_template_overlap_lt50_rate']*100:.1f}%），"
            f"后续小节与硬复制模板完全一致的小节比例均值仅为 **{_fmt(ex['mean'], 3)}**。",
            "",
            "## 典型高跳变曲目 Top-10（按 `seam_abs_log2_density` 降序）",
            "",
            "| 曲目 | 划分 | 前2小节密度 | 后12s密度 | \\|log2\\| | 模板Jaccard | 模板Recall | 真实Groove |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        piece_rows = list(report.get("pieces", []))
        piece_rows.sort(
            key=lambda r: (
                1 if r["pre_is_empty"] and r["post_density"] > 0 else 0,
                -1.0 if (r["seam_abs_log2_density"] is None or math.isnan(float(r["seam_abs_log2_density"]))) else float(r["seam_abs_log2_density"]),
            ),
            reverse=True,
        )
        for r in piece_rows[:10]:
            lines.append(
                f"| {r['name']} | {r.get('split', '-')} | {_fmt(r['pre_density'], 2)} | {_fmt(r['post_density'], 2)} "
                f"| {_fmt(r['seam_abs_log2_density'], 3)} | {_fmt(r['template_onset_jaccard'], 3)} "
                f"| {_fmt(r['template_onset_recall'], 3)} | {_fmt(r['groove_seam_span'], 3)} |"
            )
    return "\n".join(lines) + "\n"


def run_continuity_audit(
    data: ProcessedData,
    *,
    data_label: str = "data/processed",
    out_dir: Optional[Path] = None,
    prefix_seconds: float = 8.0,
    seconds: float = 12.0,
    prompt_tokens: int = 320,
    steps_per_beat: Optional[int] = None,
    last_bars: int = 2,
    sparse_threshold: float = 4.0,
) -> Dict[str, Any]:
    """对 ProcessedData 全体曲目（按 train / val / test / all）运行原曲节奏延续性审计。"""
    tokenizer = data.tokenizer()
    vocab = tokenizer.vocab
    spb = int(steps_per_beat if steps_per_beat is not None else data.tokenizer_config.get("steps_per_beat", 4))

    split_of: Dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for pname in data.splits.get(split_name, []):
            split_of[pname] = split_name

    all_names = sorted(set(data.tokens.keys()) & set(data.pieces.keys()))
    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    for name in all_names:
        try:
            row = audit_piece_continuity(
                name,
                data.pieces[name],
                data.tokens[name],
                vocab=vocab,
                tokenizer=tokenizer,
                prefix_seconds=prefix_seconds,
                seconds=seconds,
                prompt_tokens=prompt_tokens,
                steps_per_beat=spb,
                last_bars=last_bars,
                sparse_threshold=sparse_threshold,
            )
            row["split"] = split_of.get(name, "unassigned")
            rows.append(row)
        except Exception as exc:
            skipped.append({"name": name, "reason": str(exc)})

    splits_summary: Dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        sub = [r for r in rows if r["split"] == split_name]
        if sub:
            splits_summary[split_name] = _summarize_continuity_rows(sub, sparse_threshold)
    splits_summary["all"] = _summarize_continuity_rows(rows, sparse_threshold)

    report = _clean_json(
        {
            "config": {
                "data": str(data_label),
                "prefix_seconds": float(prefix_seconds),
                "seconds": float(seconds),
                "prompt_tokens": int(prompt_tokens),
                "steps_per_beat": spb,
                "last_bars": int(last_bars),
                "sparse_threshold": float(sparse_threshold),
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
            "splits": splits_summary,
            "skipped": skipped,
            "pieces": rows,
        }
    )

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "continuity_audit.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        (out_dir / "continuity_audit.md").write_text(
            render_continuity_markdown(report), encoding="utf-8"
        )
    return report


# ---------------------------------------------------------------------------
# 模式 1：多随机种子纯自由解码配对评测
# ---------------------------------------------------------------------------
def parse_model_specs(specs: Sequence[str]) -> List[Tuple[str, Path]]:
    parsed: List[Tuple[str, Path]] = []
    seen = set()
    for raw in specs:
        if "=" not in raw:
            raise ValueError(f"--models 项格式应为 label=checkpoint_path，收到：{raw!r}")
        label, path_str = raw.split("=", 1)
        label = label.strip()
        path_str = path_str.strip()
        if not label or not path_str:
            raise ValueError(f"--models 项的 label 或路径为空：{raw!r}")
        if label == "human_ref":
            raise ValueError("模型标签不能使用保留名 'human_ref'")
        if label in seen:
            raise ValueError(f"模型标签重复：{label!r}")
        seen.add(label)
        parsed.append((label, Path(path_str)))
    return parsed


def parse_seeds(raw: str) -> List[int]:
    seeds = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not seeds:
        raise ValueError("--seeds 不能为空")
    return seeds


def _prepare_eval_pieces(
    data: ProcessedData,
    *,
    split: str,
    n_limit: int,
    prefix_seconds: float,
    seconds: float,
    prompt_tokens: int,
    steps_per_beat: int,
) -> List[Dict[str, Any]]:
    tokenizer = data.tokenizer()
    vocab = tokenizer.vocab
    names = list(data.splits.get(split) or [])
    if not names:
        raise ValueError(f"split={split!r} 在 {list(data.splits)} 中为空或不存在")
    names = sorted(names)
    if n_limit and n_limit > 0:
        names = names[: int(n_limit)]

    prepared: List[Dict[str, Any]] = []
    for name in names:
        source = data.pieces.get(name)
        tokens = data.tokens.get(name)
        if source is None or tokens is None:
            continue
        sig = source.time_signatures[0] if source.time_signatures else None
        signature = (sig.numerator, sig.denominator) if sig else (4, 4)
        bpm = float(source.tempo_bpm_at(0))
        cut = cut_prompt(
            tokens,
            vocab=vocab,
            tokenizer=tokenizer,
            time_signature=signature,
            default_bpm=bpm,
            steps_per_beat=steps_per_beat,
            max_tokens=prompt_tokens,
            min_bars=1,
            prefer_seconds=prefix_seconds,
        )
        bar_ticks = cut.bar_steps * cut.step_ticks
        window_bars = max(1, int(seconds // max(1e-6, cut.bar_seconds)))
        window_ticks = window_bars * bar_ticks
        pre_bars = min(2, cut.bars)

        human_metrics = compute_window_metrics(
            source.notes,
            seam_tick=cut.end_tick,
            window_ticks=window_ticks,
            window_bars=window_bars,
            bar_ticks=bar_ticks,
            pre_bars=pre_bars,
            step_ticks=cut.step_ticks,
            ppq=source.ppq,
            signature=signature,
            bpm=bpm,
            steps_per_beat=steps_per_beat,
            pre_notes=source.notes,
        )
        src_end = max((n.start + n.duration for n in source.notes), default=cut.end_tick)
        human_covered = bool(src_end - cut.end_tick >= window_ticks - 1 and human_metrics["notes_in_window"] > 0)

        prepared.append(
            {
                "name": name,
                "source": source,
                "signature": signature,
                "bpm": bpm,
                "cut": cut,
                "bar_ticks": bar_ticks,
                "seam_bar": cut.bars,
                "seam_tick": cut.end_tick,
                "pre_bars": pre_bars,
                "window_bars": window_bars,
                "window_ticks": window_ticks,
                "window_seconds": window_bars * cut.bar_seconds,
                "human_metrics": human_metrics,
                "human_covered": human_covered,
            }
        )
    return prepared


def render_eval_markdown(summary: Dict[str, Any]) -> str:
    meta = summary["meta"]
    model_labels = list(meta["models"].keys())
    baseline = meta["reference_baseline"]
    human = summary["human_ref"]
    lines = [
        "# 多随机种子纯自由解码配对评测报告",
        "",
        "## 评测配置",
        "",
        f"- 数据目录：`{meta['data']}`（split=`{meta['split']}`，曲目数=`{meta['n_pieces']}`）",
        f"- 随机种子：`{meta['seeds']}`（每模型 `{meta['n_pieces'] * len(meta['seeds'])}` 次自由解码试验）",
        f"- 续写窗口：前奏目标 `{meta['prefix_seconds']}s`（完整小节边界，上限 `{meta['prompt_tokens']}` token），"
        f"续写目标 `{meta['seconds']}s`（固定小节窗口 `[seam_bar, seam_bar + window_bars)`，不补静音）",
        f"- 采样超参：`T={meta['sampling']['temperature']}`, `top_k={meta['sampling']['top_k']}`, "
        f"`top_p={meta['sampling']['top_p']}`, `rep_pen={meta['sampling']['repetition_penalty']}` "
        f"(win={meta['sampling']['repetition_window']}), `constrained={meta['sampling']['constrained']}`",
        f"- 配对检验基准模型：`{baseline}` | 代码哈希：`{meta['code_hash']}`",
        "",
        "| 模型标签 | Checkpoint | SHA256(12) | 窗口覆盖率 (covered/total) | 至少1种子覆盖曲数 |",
        "|---|---|---|---:|---:|",
    ]
    for label in model_labels:
        minfo = meta["models"][label]
        cov = summary["models"][label]["coverage"]
        lines.append(
            f"| {label} | `{minfo['checkpoint']}` | `{minfo['checkpoint_sha256_12']}` "
            f"| {cov['n_covered']}/{cov['n_trials']} ({cov['coverage_rate']*100:.1f}%) "
            f"| {cov['n_pieces_covered']}/{meta['n_pieces']} |"
        )

    # 主表：逐曲均值汇总（消除伪重复）
    lines += [
        "",
        "## 核心指标汇总（逐曲跨成功种子均值 → 再跨曲均值，无伪重复）",
        "",
        "| 模型 | notes/bar | mean_dur | in_key ↑ | pc_ent | clash ↓ | groove | seam \\|log2\\| | pc_js ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _row_line(name: str, stats_dict: Dict[str, Any], field: str = "mean") -> str:
        vals = [stats_dict.get(m, {}).get(field) for m in CORE_METRICS]
        return f"| {name} | " + " | ".join(_fmt(v, 3) for v in vals) + " |"

    lines.append(_row_line("**human_ref (真曲)**", human, "mean"))
    for label in model_labels:
        lines.append(_row_line(label, summary["models"][label]["per_piece_summary"], "mean"))

    # 全样本（pieces × seeds）均值/中位数
    lines += [
        "",
        "## 全样本参考汇总（全部成功试验 pieces × seeds，均值 / 中位数）",
        "",
        "| 模型 | notes/bar | mean_dur | in_key ↑ | pc_ent | clash ↓ | groove | seam \\|log2\\| | pc_js ↓ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label in model_labels:
        ps = summary["models"][label]["pooled_trial_summary"]
        cells = [f"{_fmt(ps.get(m, {}).get('mean'), 3)} / {_fmt(ps.get(m, {}).get('median'), 3)}" for m in CORE_METRICS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    # 贴近人类真曲对比
    lines += [
        "",
        "## 与人类真实续写（human_ref）的贴近度（逐曲均值）",
        "",
        "重点关注 `|notes_per_bar - human_ref|` 与 `seam_abs_log2_density` 是否贴近人类真曲分布：",
        "",
        "| 模型 | notes/bar (vs human Δ) | \\|notes/bar - human\\| MAE ↓ | seam \\|log2\\| (vs human Δ) | \\|seam \\|log2\\| - human\\| MAE ↓ | \\|groove - human\\| MAE ↓ | \\|mean_dur - human\\| MAE ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in model_labels:
        vh = summary["models"][label]["vs_human_ref"]
        npb = vh["notes_per_bar"]
        sm = vh["seam_abs_log2_density"]
        gr = vh["groove_consistency"]
        md = vh["mean_duration_steps"]
        lines.append(
            f"| {label} "
            f"| {_fmt(npb['model_mean'], 3)} ({_fmt(npb['delta_vs_human'], 3, signed=True)}) "
            f"| **{_fmt(npb['mae_vs_human'], 3)}** "
            f"| {_fmt(sm['model_mean'], 3)} ({_fmt(sm['delta_vs_human'], 3, signed=True)}) "
            f"| **{_fmt(sm['mae_vs_human'], 3)}** "
            f"| {_fmt(gr['mae_vs_human'], 3)} "
            f"| {_fmt(md['mae_vs_human'], 3)} |"
        )

    # 配对检验表
    if summary["paired_comparisons"]:
        lines += [
            "",
            f"## 逐曲配对非参数检验（候选模型 vs 基准 `{baseline}`）",
            "",
            "检验单元为**逐曲跨成功种子均值**；`W/L/T` 中 `W` 对有方向指标表示候选模型更优（↑更大 / ↓更小），对无方向指标表示 `cand > base`。",
            "显著性采用精确双侧符号检验 `p_sign`、精确/10,000 次置换检验 `p_perm`、以及 2,000 次配对 Bootstrap 95% CI。",
            "",
        ]
        for comp_key, comp in summary["paired_comparisons"].items():
            lines += [
                f"### {comp['candidate']} vs {comp['baseline']}",
                "",
                "| 指标 | 方向 | N | 候选均值 | 基准均值 | 均差 Δ | W / L / T | p_sign | p_perm | Bootstrap 95% CI | CI显著 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
            for metric in CORE_METRICS + HUMAN_DIST_METRICS:
                r = comp["metrics"].get(metric)
                if not r:
                    continue
                d_str = "↑好" if r["higher_is_better"] is True else ("↓好" if r["higher_is_better"] is False else "参考")
                wlt = f"{r['wins']}/{r['losses']}/{r['ties']}"
                ci_str = f"[{_fmt(r['ci_low'], 4, signed=True)}, {_fmt(r['ci_high'], 4, signed=True)}]"
                sig = "是" if r["ci_significant"] else "否"
                lines.append(
                    f"| {METRIC_LABELS.get(metric, metric)} | {d_str} | {r['n_paired']} "
                    f"| {_fmt(r['cand_mean'], 4)} | {_fmt(r['base_mean'], 4)} "
                    f"| {_fmt(r['mean_diff'], 4, signed=True)} | {wlt} "
                    f"| {_fmt(r['p_sign'], 4)} | {_fmt(r['p_perm'], 4)} | {ci_str} | {sig} |"
                )
            lines.append("")

    if summary.get("continuity_audit_summary"):
        ca = summary["continuity_audit_summary"]
        lines += [
            "## 原曲节奏延续性附注",
            "",
            "详细统计已同步输出至同目录 `continuity_audit.json` 与 `continuity_audit.md`。",
            f"- 全体原曲（N={ca.get('all_n_pieces', 0)}）：真实 `seam_abs_log2_density` 中位="
            f"{_fmt(ca.get('all_seam_median'), 3)}（IQR={_fmt(ca.get('all_seam_iqr'), 3)}，p90={_fmt(ca.get('all_seam_p90'), 3)}），"
            f"硬复制末2小节模板起音 Jaccard 中位={_fmt(ca.get('all_template_jaccard_median'), 3)}，"
            f"稀疏前奏占比={_fmt(ca.get('all_pre_sparse_rate', 0.0) * 100.0 if ca.get('all_pre_sparse_rate') is not None else None, 1)}%。",
            "",
        ]
    return "\n".join(lines) + "\n"


def run_multiseed_eval(
    *,
    model_specs: Sequence[Tuple[str, Path]],
    data_dir: str | Path,
    split: str = "test",
    seeds: Sequence[int] = (1337, 2024, 3407, 42, 777),
    out_dir: str | Path = "reports/multiseed_eval",
    n_limit: int = 0,
    prefix_seconds: float = 8.0,
    seconds: float = 12.0,
    prompt_tokens: int = 320,
    temperature: float = 1.0,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.05,
    repetition_window: int = 64,
    device: str = "auto",
    save_midis: bool = False,
    reference_baseline: Optional[str] = None,
    n_perm: int = 10_000,
    n_boot: int = 2000,
    stat_seed: int = 1337,
    also_audit_continuity: bool = True,
) -> Dict[str, Any]:
    if not model_specs:
        raise ValueError("至少需要提供一个 --models 项")
    labels = [label for label, _ in model_specs]
    baseline_label = reference_baseline or labels[0]
    if baseline_label not in labels:
        raise ValueError(f"--reference-baseline={baseline_label!r} 不在 --models 标签 {labels} 中")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = ProcessedData.load(data_dir)
    data_tokenizer = data.tokenizer()
    data_vocab = data_tokenizer.vocab
    steps_per_beat = int(data.tokenizer_config.get("steps_per_beat", 4))

    prepared = _prepare_eval_pieces(
        data,
        split=split,
        n_limit=n_limit,
        prefix_seconds=prefix_seconds,
        seconds=seconds,
        prompt_tokens=prompt_tokens,
        steps_per_beat=steps_per_beat,
    )
    if not prepared:
        raise RuntimeError(f"split={split!r} 中没有可用曲目（需包含 pieces.json 与 tokens.npz）")

    human_by_piece: Dict[str, Dict[str, Any]] = {p["name"]: p["human_metrics"] for p in prepared}

    trial_rows: List[Dict[str, Any]] = []
    model_meta: Dict[str, Any] = {}
    sampling_snapshot: Optional[Dict[str, Any]] = None
    actual_device = str(device)

    for label, ckpt_path in model_specs:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"找不到 checkpoint：{ckpt_path}")
        generator = load_generator(ckpt_path, device)
        if list(data_vocab.tokens) != list(generator.vocab.tokens):
            raise SystemExit(
                f"模型 {label!r} 的词表（{len(generator.vocab)}）与数据词表（{len(data_vocab)}）不一致，"
                "token id 含义不同，不能直接解码"
            )
        if int(generator.cfg.data.steps_per_beat) != steps_per_beat:
            raise SystemExit(
                f"模型 {label!r} 的 steps_per_beat={generator.cfg.data.steps_per_beat} "
                f"与数据 steps_per_beat={steps_per_beat} 不一致"
            )

        sampling = generator.cfg.sampling
        sampling.temperature = float(temperature)
        sampling.top_k = int(top_k)
        sampling.top_p = float(top_p)
        sampling.repetition_penalty = float(repetition_penalty)
        sampling.repetition_window = int(repetition_window)
        if sampling_snapshot is None:
            sampling_snapshot = {
                "temperature": sampling.temperature,
                "top_k": sampling.top_k,
                "top_p": sampling.top_p,
                "repetition_penalty": sampling.repetition_penalty,
                "repetition_window": sampling.repetition_window,
                "constrained": sampling.constrained,
            }

        max_len = int(generator.cfg.model.max_seq_len)
        gen_device = next(generator.model.parameters()).device
        actual_device = str(gen_device)
        n_params = sum(p.numel() for p in generator.model.parameters())
        model_meta[label] = {
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256_12": _sha12(ckpt_path),
            "params": int(n_params),
            "max_seq_len": max_len,
            "vocab_size": len(generator.vocab),
        }

        if save_midis:
            (out / "midis" / label).mkdir(parents=True, exist_ok=True)

        bar_id = data_vocab.id("Bar")
        for p_idx, item in enumerate(prepared):
            name = item["name"]
            cut = item["cut"]
            signature = item["signature"]
            bpm = item["bpm"]
            source = item["source"]
            tick_seconds = 60.0 / (max(1e-6, bpm) * max(1, source.ppq))
            human_m = item["human_metrics"]
            budget_tokens = max_len - len(cut.tokens) - 2

            for seed in seeds:
                row: Dict[str, Any] = {
                    "model": label,
                    "piece": name,
                    "seed": int(seed),
                    "split": split,
                    "bpm": round(bpm, 2),
                    "time_signature": f"{signature[0]}/{signature[1]}",
                    "prompt_bars": cut.bars,
                    "prompt_tokens": len(cut.tokens),
                    "seam_bar": item["seam_bar"],
                    "seam_tick": item["seam_tick"],
                    "window_bars": item["window_bars"],
                    "window_ticks": item["window_ticks"],
                    "generated_tokens": 0,
                    "elapsed_seconds": 0.0,
                    "merged_ok": False,
                    "covered_window": False,
                    "cover_seconds": 0.0,
                    "window_seconds": round(item["window_seconds"], 3),
                    "notes_in_window": 0,
                    "notes_per_bar": float("nan"),
                    "mean_duration_steps": float("nan"),
                    "in_key_ratio": float("nan"),
                    "pitch_class_entropy": float("nan"),
                    "clash_rate": float("nan"),
                    "groove_consistency": float("nan"),
                    "onset_polyphony": float("nan"),
                    "pre_density": float("nan"),
                    "seam_abs_log2_density": float("nan"),
                    "seam_2bar_abs_log2_density": float("nan"),
                    "prompt_cont_pc_js": float("nan"),
                    "abs_err_notes_per_bar": float("nan"),
                    "abs_err_seam_abs_log2_density": float("nan"),
                    "failure_reason": "",
                }

                if budget_tokens < 64:
                    row["failure_reason"] = f"prompt_too_long(budget={budget_tokens})"
                    trial_rows.append(row)
                    continue

                t0 = time.time()
                generated = generator.generate_continuation(
                    prompt=cut.tokens,
                    n_tokens=budget_tokens,
                    sampling=sampling,
                    seed=int(seed),
                    eos=False,
                    first_token=bar_id,
                )
                elapsed = time.time() - t0
                row["generated_tokens"] = len(generated)
                row["elapsed_seconds"] = round(elapsed, 3)

                full = generator.full_piece(
                    cut.tokens, generated, name=f"{name}_{label}_s{seed}", time_signature=signature, bpm=bpm
                )
                cont = generator.continuation_piece(
                    generated,
                    prompt_bars=cut.bars,
                    name=f"{name}_{label}_s{seed}_cont",
                    time_signature=signature,
                    bpm=bpm,
                )
                merged_ok = _note_keys(full) == sorted(
                    (n.start, n.pitch, n.duration, n.velocity)
                    for n in list(cut.piece.notes) + list(cont.notes)
                )
                row["merged_ok"] = merged_ok
                if not merged_ok:
                    row["failure_reason"] = "full_decode_mismatch"
                    trial_rows.append(row)
                    continue

                cont_end = max((n.start + n.duration for n in cont.notes), default=cut.end_tick)
                cover_ticks = max(0, cont_end - cut.end_tick)
                covered = bool(cover_ticks >= item["window_ticks"] - 1 and bool(cont.notes))
                row["covered_window"] = covered
                row["cover_seconds"] = round(cover_ticks * tick_seconds, 3)
                if not covered:
                    row["failure_reason"] = "short_continuation"

                if save_midis:
                    write_smf(full, out / "midis" / label / f"{name}_seed{seed}.mid")

                metrics = compute_window_metrics(
                    full.notes,
                    seam_tick=item["seam_tick"],
                    window_ticks=item["window_ticks"],
                    window_bars=item["window_bars"],
                    bar_ticks=item["bar_ticks"],
                    pre_bars=item["pre_bars"],
                    step_ticks=cut.step_ticks,
                    ppq=source.ppq,
                    signature=signature,
                    bpm=bpm,
                    steps_per_beat=steps_per_beat,
                    pre_notes=cut.piece.notes,
                )
                row.update(metrics)
                row["abs_err_notes_per_bar"] = abs(
                    float(metrics["notes_per_bar"]) - float(human_m["notes_per_bar"])
                )
                if not math.isnan(float(metrics["seam_abs_log2_density"])) and not math.isnan(
                    float(human_m["seam_abs_log2_density"])
                ):
                    row["abs_err_seam_abs_log2_density"] = abs(
                        float(metrics["seam_abs_log2_density"]) - float(human_m["seam_abs_log2_density"])
                    )
                trial_rows.append(row)

            print(
                f"[{label}] ({p_idx + 1:02d}/{len(prepared):02d}) {name[:32]:32s} "
                f"covered={sum(1 for r in trial_rows if r['model']==label and r['piece']==name and r['covered_window'])}/{len(seeds)}"
            )

        del generator
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 聚合：逐曲跨成功种子均值（消除伪重复） + human_ref 基线
    # -----------------------------------------------------------------------
    piece_names = [p["name"] for p in prepared]
    per_piece_rows: List[Dict[str, Any]] = []
    # model_piece_map[label][piece_name] -> dict of per-piece means
    model_piece_map: Dict[str, Dict[str, Dict[str, Any]]] = {label: {} for label in labels}

    # human_ref 行
    for item in prepared:
        name = item["name"]
        hm = item["human_metrics"]
        per_piece_rows.append(
            {
                "model": "human_ref",
                "piece": name,
                "n_seeds_total": 1,
                "n_seeds_covered": 1 if item["human_covered"] else 0,
                "coverage_rate": 1.0 if item["human_covered"] else 0.0,
                **{m: hm[m] for m in CORE_METRICS},
                "onset_polyphony": hm["onset_polyphony"],
                "pre_density": hm["pre_density"],
                "seam_2bar_abs_log2_density": hm["seam_2bar_abs_log2_density"],
                "abs_err_notes_per_bar": 0.0,
                "abs_err_seam_abs_log2_density": 0.0,
                "abs_err_groove_consistency": 0.0,
                "abs_err_mean_duration_steps": 0.0,
                "abs_err_pitch_class_entropy": 0.0,
            }
        )

    for label in labels:
        for name in piece_names:
            sub_all = [r for r in trial_rows if r["model"] == label and r["piece"] == name]
            sub_ok = [r for r in sub_all if r["covered_window"]]
            hm = human_by_piece[name]

            def _mean_col(col: str) -> float:
                vals = [float(r[col]) for r in sub_ok if r[col] is not None and not math.isnan(float(r[col]))]
                return float(np.mean(vals)) if vals else float("nan")

            agg: Dict[str, Any] = {
                "model": label,
                "piece": name,
                "n_seeds_total": len(sub_all),
                "n_seeds_covered": len(sub_ok),
                "coverage_rate": float(len(sub_ok) / max(1, len(sub_all))),
            }
            for col in list(CORE_METRICS) + ["onset_polyphony", "pre_density", "seam_2bar_abs_log2_density"]:
                agg[col] = _mean_col(col)

            # 逐曲均值到 human_ref 的绝对误差
            def _abs_err(m_key: str) -> float:
                mv, hv = agg[m_key], hm[m_key]
                if math.isnan(float(mv)) or math.isnan(float(hv)):
                    return float("nan")
                return abs(float(mv) - float(hv))

            agg["abs_err_notes_per_bar"] = _abs_err("notes_per_bar")
            agg["abs_err_seam_abs_log2_density"] = _abs_err("seam_abs_log2_density")
            agg["abs_err_groove_consistency"] = _abs_err("groove_consistency")
            agg["abs_err_mean_duration_steps"] = _abs_err("mean_duration_steps")
            agg["abs_err_pitch_class_entropy"] = _abs_err("pitch_class_entropy")

            per_piece_rows.append(agg)
            model_piece_map[label][name] = agg

    # -----------------------------------------------------------------------
    # 汇总统计与逐曲配对检验
    # -----------------------------------------------------------------------
    human_summary = {
        m: summarize_distribution([human_by_piece[name][m] for name in piece_names])
        for m in list(CORE_METRICS) + ["onset_polyphony", "pre_density", "seam_2bar_abs_log2_density"]
    }

    models_summary: Dict[str, Any] = {}
    for label in labels:
        m_trials = [r for r in trial_rows if r["model"] == label]
        m_ok = [r for r in m_trials if r["covered_window"]]
        m_pieces = [model_piece_map[label][name] for name in piece_names]
        n_pieces_covered = sum(1 for row in m_pieces if row["n_seeds_covered"] > 0)

        per_piece_summary = {
            m: summarize_distribution([row[m] for row in m_pieces])
            for m in list(CORE_METRICS) + list(HUMAN_DIST_METRICS) + ["onset_polyphony"]
        }
        pooled_summary = {
            m: summarize_distribution([row[m] for row in m_ok])
            for m in list(CORE_METRICS) + ["onset_polyphony"]
        }
        vs_human: Dict[str, Any] = {}
        for m in CORE_METRICS:
            m_vals = np.asarray([model_piece_map[label][name][m] for name in piece_names], dtype=np.float64)
            h_vals = np.asarray([human_by_piece[name][m] for name in piece_names], dtype=np.float64)
            mask = np.isfinite(m_vals) & np.isfinite(h_vals)
            if np.any(mask):
                mv, hv = m_vals[mask], h_vals[mask]
                abs_e = np.abs(mv - hv)
                vs_human[m] = {
                    "n_paired": int(mask.sum()),
                    "model_mean": round(float(mv.mean()), 6),
                    "human_mean": round(float(hv.mean()), 6),
                    "delta_vs_human": round(float((mv - hv).mean()), 6),
                    "mae_vs_human": round(float(abs_e.mean()), 6),
                    "median_abs_err_vs_human": round(float(np.median(abs_e)), 6),
                }
            else:
                vs_human[m] = {
                    "n_paired": 0,
                    "model_mean": None,
                    "human_mean": None,
                    "delta_vs_human": None,
                    "mae_vs_human": None,
                    "median_abs_err_vs_human": None,
                }

        models_summary[label] = {
            "coverage": {
                "n_trials": len(m_trials),
                "n_covered": len(m_ok),
                "coverage_rate": round(float(len(m_ok) / max(1, len(m_trials))), 6),
                "n_pieces_covered": n_pieces_covered,
            },
            "per_piece_summary": per_piece_summary,
            "pooled_trial_summary": pooled_summary,
            "vs_human_ref": vs_human,
        }

    paired_comparisons: Dict[str, Any] = {}
    for cand_idx, label in enumerate(labels):
        if label == baseline_label:
            continue
        metrics_cmp: Dict[str, Any] = {}
        for m_idx, metric in enumerate(CORE_METRICS + HUMAN_DIST_METRICS):
            cand_vec = [model_piece_map[label][name][metric] for name in piece_names]
            base_vec = [model_piece_map[baseline_label][name][metric] for name in piece_names]
            metrics_cmp[metric] = paired_compare_vectors(
                cand_vec,
                base_vec,
                higher_is_better=METRIC_DIRECTIONS.get(metric),
                n_perm=n_perm,
                n_boot=n_boot,
                seed=stat_seed + cand_idx * 1000 + m_idx,
            )
        paired_comparisons[f"{label}_vs_{baseline_label}"] = {
            "candidate": label,
            "baseline": baseline_label,
            "metrics": metrics_cmp,
        }

    # 顺手输出原曲节奏延续性审计
    continuity_brief: Optional[Dict[str, Any]] = None
    if also_audit_continuity:
        ca_report = run_continuity_audit(
            data,
            data_label=str(data_dir),
            out_dir=out,
            prefix_seconds=prefix_seconds,
            seconds=seconds,
            prompt_tokens=prompt_tokens,
            steps_per_beat=steps_per_beat,
        )
        all_ca = ca_report["splits"].get("all", {})
        if all_ca.get("n_pieces"):
            continuity_brief = {
                "all_n_pieces": all_ca["n_pieces"],
                "all_seam_median": all_ca["seam_abs_log2_density"]["median"],
                "all_seam_iqr": all_ca["seam_abs_log2_density"]["iqr"],
                "all_seam_p90": all_ca["seam_abs_log2_density"]["p90"],
                "all_groove_span_median": all_ca["groove_seam_span"]["median"],
                "all_template_recall_median": all_ca["template_onset_recall"]["median"],
                "all_template_jaccard_median": all_ca["template_onset_jaccard"]["median"],
                "all_pre_sparse_rate": all_ca["pre_sparse_rate"],
                "all_major_jump_2x_rate": all_ca["major_jump_2x_rate"],
            }

    summary = _clean_json(
        {
            "meta": {
                "data": str(data_dir),
                "split": split,
                "n_pieces": len(prepared),
                "piece_names": piece_names,
                "seeds": [int(s) for s in seeds],
                "prefix_seconds": float(prefix_seconds),
                "seconds": float(seconds),
                "prompt_tokens": int(prompt_tokens),
                "steps_per_beat": steps_per_beat,
                "sampling": sampling_snapshot or {},
                "device": actual_device,
                "torch": torch.__version__,
                "code_hash": _code_hash(),
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "reference_baseline": baseline_label,
                "n_perm": int(n_perm),
                "n_boot": int(n_boot),
                "models": model_meta,
            },
            "human_ref": human_summary,
            "models": models_summary,
            "paired_comparisons": paired_comparisons,
            "continuity_audit_summary": continuity_brief,
        }
    )

    # -----------------------------------------------------------------------
    # 写盘：per_trial.csv, per_piece.csv, summary.json, summary.md
    # -----------------------------------------------------------------------
    trial_fields = [
        "model",
        "piece",
        "seed",
        "split",
        "bpm",
        "time_signature",
        "prompt_bars",
        "prompt_tokens",
        "seam_bar",
        "seam_tick",
        "window_bars",
        "window_ticks",
        "generated_tokens",
        "elapsed_seconds",
        "merged_ok",
        "covered_window",
        "cover_seconds",
        "window_seconds",
        "notes_in_window",
        "notes_per_bar",
        "mean_duration_steps",
        "in_key_ratio",
        "pitch_class_entropy",
        "clash_rate",
        "groove_consistency",
        "onset_polyphony",
        "pre_density",
        "seam_abs_log2_density",
        "seam_2bar_abs_log2_density",
        "prompt_cont_pc_js",
        "abs_err_notes_per_bar",
        "abs_err_seam_abs_log2_density",
        "failure_reason",
    ]
    with (out / "per_trial.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=trial_fields)
        writer.writeheader()
        for row in trial_rows:
            writer.writerow({k: _csv_val(row.get(k)) for k in trial_fields})

    piece_fields = [
        "model",
        "piece",
        "n_seeds_total",
        "n_seeds_covered",
        "coverage_rate",
        "notes_per_bar",
        "mean_duration_steps",
        "in_key_ratio",
        "pitch_class_entropy",
        "clash_rate",
        "groove_consistency",
        "onset_polyphony",
        "pre_density",
        "seam_abs_log2_density",
        "seam_2bar_abs_log2_density",
        "prompt_cont_pc_js",
        "abs_err_notes_per_bar",
        "abs_err_seam_abs_log2_density",
        "abs_err_groove_consistency",
        "abs_err_mean_duration_steps",
        "abs_err_pitch_class_entropy",
    ]
    with (out / "per_piece.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=piece_fields)
        writer.writeheader()
        for row in per_piece_rows:
            writer.writerow({k: _csv_val(row.get(k)) for k in piece_fields})

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    (out / "summary.md").write_text(render_eval_markdown(summary), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="多随机种子纯自由解码配对评测 + 原曲节奏延续性实证诊断"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        action="extend",
        default=None,
        help="待评测模型列表，格式 label=checkpoint_path（支持 2 个或多个）",
    )
    parser.add_argument("--data", default="data/processed", help="ProcessedData 目录")
    parser.add_argument("--split", default="test", help="评测划分（默认 test）")
    parser.add_argument("--seeds", default="1337,2024,3407,42,777", help="逗号分隔随机种子列表")
    parser.add_argument("--out", default="reports/multiseed_eval", help="输出目录")
    parser.add_argument("--n", type=int, default=0, help="0=全量 split 曲目；>0 截断前 N 首用于调试")
    parser.add_argument("--prefix-seconds", type=float, default=8.0, help="前奏目标秒数")
    parser.add_argument("--seconds", type=float, default=12.0, help="续写评测窗口秒数")
    parser.add_argument("--prompt-tokens", type=int, default=320, help="prompt token 上限")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--repetition-window", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-midis", action="store_true", help="保存生成的 MIDI 供试听")
    parser.add_argument(
        "--reference-baseline",
        default=None,
        help="配对检验基准模型标签（默认取第一个 --models 项）",
    )
    parser.add_argument(
        "--audit-continuity",
        action="store_true",
        help="仅运行原曲节奏延续性审计（不要求 --models）",
    )
    parser.add_argument("--n-perm", type=int, default=10_000, help="蒙特卡洛置换次数（n>13时使用）")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap 重采样次数")
    parser.add_argument("--sparse-threshold", type=float, default=4.0, help="稀疏前奏判定阈值（音/小节）")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.audit_continuity and not args.models:
        data = ProcessedData.load(args.data)
        report = run_continuity_audit(
            data,
            data_label=str(args.data),
            out_dir=Path(args.out),
            prefix_seconds=args.prefix_seconds,
            seconds=args.seconds,
            prompt_tokens=args.prompt_tokens,
            sparse_threshold=args.sparse_threshold,
        )
        all_s = report["splits"].get("all", {})
        sd = all_s.get("seam_abs_log2_density", {})
        jc = all_s.get("template_onset_jaccard", {})
        rc = all_s.get("template_onset_recall", {})
        print(
            f"[continuity-audit] N={all_s.get('n_pieces', 0)} | "
            f"seam |log2| med={_fmt(sd.get('median'), 3)} IQR={_fmt(sd.get('iqr'), 3)} p90={_fmt(sd.get('p90'), 3)} | "
            f"tpl_recall med={_fmt(rc.get('median'), 3)} tpl_jaccard med={_fmt(jc.get('median'), 3)} | "
            f"sparse_pre={all_s.get('pre_sparse_count', 0)}/{all_s.get('n_pieces', 0)} "
            f"({(all_s.get('pre_sparse_rate') or 0.0)*100:.1f}%) -> {args.out}"
        )
        return 0

    if not args.models:
        parser.error("请提供 --models label=checkpoint_path ...，或指定 --audit-continuity 仅运行原曲延续性审计")

    model_specs = parse_model_specs(args.models)
    seeds = parse_seeds(args.seeds)
    summary = run_multiseed_eval(
        model_specs=model_specs,
        data_dir=args.data,
        split=args.split,
        seeds=seeds,
        out_dir=args.out,
        n_limit=args.n,
        prefix_seconds=args.prefix_seconds,
        seconds=args.seconds,
        prompt_tokens=args.prompt_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        repetition_window=args.repetition_window,
        device=args.device,
        save_midis=args.save_midis,
        reference_baseline=args.reference_baseline,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
        also_audit_continuity=True,
    )
    print(
        f"[ok] 多随机种子评测完成：{summary['meta']['n_pieces']} 曲 × {len(seeds)} 种子 "
        f"× {len(model_specs)} 模型 -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
