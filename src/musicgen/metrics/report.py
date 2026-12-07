"""把逐曲指标聚合成可对比的报表：均值/标准差、差值、bootstrap 置信区间、告警。

两个统计上的讲究：
- 92 首的参考集很小，**单次均值差没有意义**，必须给置信区间。这里对「曲目」做 bootstrap：
  有放回重采样生成集与参考集，各自算均值，再取差值的 2.5%/97.5% 分位。
- 方向性不同的指标不能简单相加成一个「总分」。因此只给分组小计（调性/节奏/结构），
  且小计仅用于相对比较，不做绝对结论。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..midi_io import Piece
from .core import (
    METRIC_SPECS,
    PieceFeatures,
    compute_metrics,
    js_divergence,
    pitch_class_histogram,
)

__all__ = [
    "SetReport",
    "summarize",
    "compare",
    "distribution_comparison",
    "to_markdown",
    "ALERTS",
]


@dataclass
class SetReport:
    name: str
    per_piece: List[Dict[str, float]] = field(default_factory=list)
    keys: Dict[str, int] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.per_piece)

    def values(self, metric: str) -> np.ndarray:
        return np.asarray([row.get(metric, float("nan")) for row in self.per_piece], dtype=np.float64)

    def mean(self, metric: str) -> float:
        values = self.values(metric)
        values = values[~np.isnan(values)]
        return float(values.mean()) if values.size else float("nan")

    def std(self, metric: str) -> float:
        values = self.values(metric)
        values = values[~np.isnan(values)]
        return float(values.std(ddof=1)) if values.size > 1 else 0.0

    def metric_names(self) -> List[str]:
        return [name for name in METRIC_SPECS if name in (self.per_piece[0] if self.per_piece else {})]


def summarize(pieces: Sequence[Piece], name: str, n_gram: int = 4) -> SetReport:
    report = SetReport(name=name)
    key_counts: Dict[str, int] = {}
    for piece in pieces:
        features = PieceFeatures(piece)
        metrics = compute_metrics(features, n_gram=n_gram)
        key = metrics.pop("_key", "unknown")
        key_counts[key] = key_counts.get(key, 0) + 1
        report.per_piece.append(metrics)
    report.keys = dict(sorted(key_counts.items(), key=lambda kv: -kv[1]))
    return report


def distribution_comparison(
    generated: Sequence[Piece], reference: Sequence[Piece]
) -> Dict[str, float]:
    """集合级的分布距离：比均值更能反映「整体听感是否跑偏」。"""
    gen_feats = [PieceFeatures(p) for p in generated if p.notes]
    ref_feats = [PieceFeatures(p) for p in reference if p.notes]
    if not gen_feats or not ref_feats:
        return {}

    def pooled(feats, extractor):
        total = None
        for f in feats:
            value = extractor(f)
            total = value if total is None else total + value
        return total

    def pc(f):
        return pitch_class_histogram(f)

    def interval_hist(f):
        hist = np.zeros(49, dtype=np.float64)
        if len(f.melody) >= 2:
            values = np.clip(np.diff(f.melody) + 24, 0, 48)
            for value in values:
                hist[int(value)] += 1
        return hist

    def duration_hist(f):
        hist = np.zeros(65, dtype=np.float64)
        for value in f.duration_steps:
            hist[int(min(64, max(1, value)))] += 1
        return hist

    def velocity_hist(f):
        hist = np.zeros(8, dtype=np.float64)
        for value in f.velocities:
            hist[int(min(7, max(0, value // 16)))] += 1
        return hist

    out = {}
    for name, extractor in (
        ("pc", pc),
        ("interval", interval_hist),
        ("duration", duration_hist),
        ("velocity", velocity_hist),
    ):
        gen_pool = pooled(gen_feats, extractor)
        ref_pool = pooled(ref_feats, extractor)
        out[f"{name}_js"] = round(js_divergence(gen_pool, ref_pool), 4)
    gen_pc = pooled(gen_feats, pc)
    ref_pc = pooled(ref_feats, pc)
    out["pc_hist_intersection"] = round(
        float(np.minimum(gen_pc / gen_pc.sum(), ref_pc / ref_pc.sum()).sum()), 4
    )
    gen_pitches = np.concatenate([f.pitches for f in gen_feats])
    ref_pitches = np.concatenate([f.pitches for f in ref_feats])
    out["mean_pitch_shift"] = round(float(gen_pitches.mean() - ref_pitches.mean()), 2)
    return out


def compare(
    generated: SetReport,
    reference: SetReport,
    *,
    bootstrap: int = 1000,
    seed: int = 0,
    metrics: Optional[Sequence[str]] = None,
    paired: bool = True,
) -> List[Dict]:
    """逐指标给出 gen/ref 均值±标准差、差值及差值的 95% bootstrap 置信区间。"""
    rng = np.random.default_rng(seed)
    rows: List[Dict] = []
    names = list(metrics) if metrics else list(METRIC_SPECS)
    for name in names:
        gen_raw = generated.values(name)
        ref_raw = reference.values(name)
        use_paired = paired and gen_raw.size == ref_raw.size and gen_raw.size > 0
        if use_paired:
            valid = (~np.isnan(gen_raw)) & (~np.isnan(ref_raw))
            gen = gen_raw[valid]
            ref = ref_raw[valid]
        else:
            gen = gen_raw[~np.isnan(gen_raw)]
            ref = ref_raw[~np.isnan(ref_raw)]
        if gen.size == 0 or ref.size == 0:
            continue
        delta = float(gen.mean() - ref.mean())
        deltas = np.empty(bootstrap, dtype=np.float64)
        if use_paired:
            n = gen.size
            for i in range(bootstrap):
                idx = rng.integers(0, n, n)
                deltas[i] = (gen[idx] - ref[idx]).mean()
        else:
            for i in range(bootstrap):
                g = gen[rng.integers(0, gen.size, gen.size)]
                r = ref[rng.integers(0, ref.size, ref.size)]
                deltas[i] = g.mean() - r.mean()
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        spec = METRIC_SPECS[name]
        rows.append(
            {
                "metric": name,
                "group": spec.group,
                "higher_is_better": spec.higher_is_better,
                "gen_mean": round(float(gen.mean()), 4),
                "gen_std": round(float(gen.std(ddof=1)) if gen.size > 1 else 0.0, 4),
                "ref_mean": round(float(ref.mean()), 4),
                "ref_std": round(float(ref.std(ddof=1)) if ref.size > 1 else 0.0, 4),
                "delta": round(delta, 4),
                "ci_low": round(float(lo), 4),
                "ci_high": round(float(hi), 4),
                "significant": bool(lo > 0 or hi < 0),
            }
        )
    return rows


# 失效模式告警：阈值来自 test 集参考分布的经验下界，只用于「明显异常」而非精细排序
ALERTS = [
    ("pitch_class_entropy", "lt", 0.55, "音级过于集中，可能只用了少数几个音（调性崩塌）"),
    ("empty_beat_rate", "gt", 0.55, "空拍过多，生成中大面积静音"),
    ("repetition_rate", "gt", 0.55, "4-gram 重复率过高，进入复读机模式"),
    ("duration_entropy", "lt", 0.15, "时值过于单一，节奏平板"),
    ("harsh_interval_rate", "gt", 0.18, "小二度/大七度同时发声偏多，和声刺耳"),
    ("motif_reuse", "lt", 0.30, "缺少跨小节动机复用，结构松散"),
    ("notes_per_bar", "gt", 40.0, "音符密度异常高，可能出现音簇"),
]


def check_alerts(report: SetReport) -> List[str]:
    warnings: List[str] = []
    for metric, direction, threshold, message in ALERTS:
        value = report.mean(metric)
        if math.isnan(value):
            continue
        if (direction == "lt" and value < threshold) or (direction == "gt" and value > threshold):
            warnings.append(f"{metric}={value:.3f}（阈值 {direction} {threshold}）：{message}")
    return warnings


def to_markdown(rows: Sequence[Dict], title: str = "") -> str:
    lines = []
    if title:
        lines.append(f"### {title}\n")
    lines.append(
        "| 指标 | 组 | 参考集 mean±std | 生成集 mean±std | Δ | 95% CI | 显著 | 方向 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in rows:
        direction = "↑好" if row["higher_is_better"] else ("↓好" if row["higher_is_better"] is False else "—")
        star = "是" if row["significant"] else "否"
        lines.append(
            f"| {row['metric']} | {row['group']} | {row['ref_mean']}±{row['ref_std']} | "
            f"{row['gen_mean']}±{row['gen_std']} | {row['delta']:+.4f} | "
            f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | {star} | {direction} |"
        )
    return "\n".join(lines)
