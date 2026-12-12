"""客观指标：把「像不像音乐」拆成可以复现计算的低层统计量。

设计原则（对应 docs/EVALUATION.md）：

1. **每个指标都有明确的定义与方向**，不引入无法解释的黑箱分数。
2. **能算参考基线**：先算 test 集真值，再算生成集，报差值 + bootstrap 置信区间；
   没有参考的绝对分数很容易自欺。
3. **覆盖三类失效模式**（小数据模型最常见的三种崩塌）：
   - 调性/音高崩塌（只会 C 大调、只在高音区活动）→ 音级分布熵、调性、音域、音程
   - 节奏崩塌（所有音等长、全部挤在每小节第一拍）→ 时值熵、IOI、空拍率、groove
   - 结构崩塌（无止境重复 / 完全随机）→ n-gram 重复率、动机复用、压缩率

所有指标都基于 ``PieceFeatures``（同一套 480 PPQ / 1/16 网格），
与 tokenizer 解耦：token 方案换了也能比较。
"""

from __future__ import annotations

import math
import zlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..events import steps_per_bar as _steps_per_bar
from ..midi_io import Note, Piece, TimeSignature

__all__ = [
    "PieceFeatures",
    "compute_metrics",
    "METRIC_SPECS",
    "MetricSpec",
    "pitch_class_histogram",
    "pitch_class_js_divergence",
    "js_divergence",
    "estimate_key",
    "sounding_harsh_interval_rate",
    "prompt_key_scale_consistency",
]

KRUMHANSL_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
KRUMHANSL_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)
PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)


# ---------------------------------------------------------------------------
# 特征抽取
# ---------------------------------------------------------------------------
@dataclass
class PieceFeatures:
    """把 Piece 展开成指标计算需要的数组。构造一次，所有指标复用。"""

    piece: Piece
    steps_per_beat: int = 4

    def __post_init__(self) -> None:
        self.step = max(1, self.piece.ppq // self.steps_per_beat)
        sig = self.piece.time_signatures[0] if self.piece.time_signatures else TimeSignature(0, 4, 4)
        self.steps_per_bar = max(1, _steps_per_bar(sig, self.steps_per_beat))
        self.notes: List[Note] = sorted(self.piece.notes, key=lambda n: (n.start, n.pitch))
        groups: Dict[int, List[int]] = {}
        vel: Dict[int, List[int]] = {}
        for note in self.notes:
            onset = note.start // self.step
            groups.setdefault(onset, []).append(int(note.pitch))
            vel.setdefault(onset, []).append(int(note.velocity))
        self.onset_steps = np.asarray(sorted(groups), dtype=np.int64)
        self.onset_pitches = [sorted(groups[s]) for s in self.onset_steps]
        self.onset_velocities = [vel[s] for s in self.onset_steps]
        self.pitches = np.asarray([n.pitch for n in self.notes], dtype=np.int64)
        self.pitch_classes = self.pitches % 12 if len(self.pitches) else np.zeros(0, dtype=np.int64)
        self.duration_steps = (
            np.asarray([max(1, int(round(n.duration / self.step))) for n in self.notes], dtype=np.int64)
            if self.notes
            else np.zeros(0, dtype=np.int64)
        )
        self.velocities = np.asarray([n.velocity for n in self.notes], dtype=np.int64)
        self.melody = (
            np.asarray([max(p) for p in self.onset_pitches], dtype=np.int64)
            if self.onset_pitches
            else np.zeros(0, dtype=np.int64)
        )
        end_step = max((n.start + n.duration) // self.step for n in self.notes) if self.notes else 0
        if self.notes:
            self.total_bars = int((end_step - 1) // self.steps_per_bar + 1) if end_step > 0 else 1
            self.total_beats = int((end_step - 1) // self.steps_per_beat + 1) if end_step > 0 else 1
        else:
            self.total_bars = 0
            self.total_beats = 0

    # -- 便捷量 -------------------------------------------------------
    @property
    def has_notes(self) -> bool:
        return bool(self.notes)

    def bar_of(self, onset_step: int) -> int:
        return int(onset_step // self.steps_per_bar)

    def bar_onsets(self) -> List[np.ndarray]:
        """每个小节内的 onset 位置（相对小节起点，单位：格）。"""
        buckets: List[List[int]] = [[] for _ in range(max(1, self.total_bars))]
        for step in self.onset_steps:
            bar = int(step // self.steps_per_bar)
            if bar < len(buckets):
                buckets[bar].append(int(step % self.steps_per_bar))
        return [np.asarray(sorted(b), dtype=np.int64) for b in buckets]

    def bar_pitch_classes(self) -> List[np.ndarray]:
        buckets: List[List[int]] = [[] for _ in range(max(1, self.total_bars))]
        for note in self.notes:
            bar = int((note.start // self.step) // self.steps_per_bar)
            if bar < len(buckets):
                buckets[bar].append(int(note.pitch % 12))
        return [np.asarray(sorted(set(b)), dtype=np.int64) for b in buckets]

    def bar_piano_roll(self) -> np.ndarray:
        """(12, bars*steps_per_bar) 的 0/1 音级-时间矩阵。"""
        t = max(1, self.total_bars) * self.steps_per_bar
        roll = np.zeros((12, t), dtype=np.float32)
        for note in self.notes:
            start = note.start // self.step
            end = max(start + 1, (note.start + note.duration) // self.step)
            roll[note.pitch % 12, start : min(t, end)] = 1.0
        return roll


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _entropy(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _normalized_entropy(counts: np.ndarray, n_categories: int) -> float:
    if counts.sum() <= 0 or n_categories <= 1:
        return 0.0
    return float(_entropy(counts) / math.log2(n_categories))


def pitch_class_histogram(features: PieceFeatures) -> np.ndarray:
    hist = np.zeros(12, dtype=np.float64)
    for pc in features.pitch_classes:
        hist[int(pc)] += 1
    total = hist.sum()
    return hist / total if total > 0 else hist


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> float:
    """Jensen-Shannon 散度（以 2 为底，取值 [0,1]）。"""
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (p * np.log2(p / m)).sum() + 0.5 * (q * np.log2(q / m)).sum())


def pitch_class_js_divergence(
    piece_a: Piece | PieceFeatures,
    piece_b: Piece | PieceFeatures,
    *,
    eps: float = 1e-9,
) -> float:
    """两段音乐 12 维音级分布的 Jensen-Shannon 散度（取值 [0, 1]，越低表示调性/音级漂移越小）。"""
    fa = piece_a if isinstance(piece_a, PieceFeatures) else PieceFeatures(piece_a)
    fb = piece_b if isinstance(piece_b, PieceFeatures) else PieceFeatures(piece_b)
    if not fa.has_notes or not fb.has_notes:
        return float("nan")
    return js_divergence(pitch_class_histogram(fa), pitch_class_histogram(fb), eps=eps)


def histogram_intersection(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> float:
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p, q = p / p.sum(), q / q.sum()
    return float(np.minimum(p, q).sum())


def estimate_key(features: PieceFeatures) -> Tuple[str, float]:
    """Krumhansl-Schmuckler 调性估计，返回 ("C major", 相关系数)。"""
    hist = pitch_class_histogram(features)
    if hist.sum() <= 0:
        return ("unknown", 0.0)
    best = ("unknown", -2.0)
    for tonic in range(12):
        for mode, profile, label in (
            ("major", KRUMHANSL_MAJOR, "major"),
            ("minor", KRUMHANSL_MINOR, "minor"),
        ):
            rotated = np.roll(profile, tonic)
            if rotated.std() < 1e-9 or hist.std() < 1e-9:
                corr = 0.0
            else:
                corr = float(np.corrcoef(rotated, hist)[0, 1])
            if corr > best[1]:
                best = (f"{PITCH_NAMES[tonic]} {label}", corr)
    return best


# ---------------------------------------------------------------------------
# 指标实现
# ---------------------------------------------------------------------------
def _scale_consistency(f: PieceFeatures) -> float:
    """按估计调性计算「时值加权」的调内音比例（1 = 完全在调内）。

    不用「每小节取 24 个调式的最大吻合率」——那个指标在 5-7 个音的小节上几乎恒为 1，
    区分度为零。
    """
    if not f.has_notes:
        return 0.0
    key, _ = estimate_key(f)
    if key == "unknown":
        return 0.0
    tonic_name, mode = key.split()
    tonic = PITCH_NAMES.index(tonic_name)
    base = MAJOR_SCALE if mode == "major" else MINOR_SCALE
    scale = {(int(x) + tonic) % 12 for x in base}
    weights = f.duration_steps.astype(np.float64)
    inside = sum(float(w) for pc, w in zip(f.pitch_classes, weights) if int(pc) in scale)
    total = float(weights.sum())
    return inside / total if total > 0 else 0.0


def _groove_consistency(f: PieceFeatures) -> float:
    """相邻小节 onset 模式的一致性：1 - 归一化 Hamming 距离。

    自建实现（MusPy 的 groove_consistency 语义接近，但公式不同）：
    每小节 → 长度 steps_per_bar 的 0/1 onset 向量，相邻小节距离取平均。
    """
    onsets = f.bar_onsets()
    if len(onsets) < 2:
        return 0.0
    vecs = []
    for positions in onsets:
        vec = np.zeros(f.steps_per_bar, dtype=np.int8)
        vec[np.clip(positions, 0, f.steps_per_bar - 1)] = 1
        vecs.append(vec)
    distances = [
        float(np.abs(vecs[i] - vecs[i + 1]).sum() / f.steps_per_bar)
        for i in range(len(vecs) - 1)
    ]
    return float(1.0 - np.mean(distances))


def _empty_beat_rate(f: PieceFeatures) -> float:
    if not f.has_notes or f.total_beats <= 0:
        return 1.0
    occupied = {int(step // f.steps_per_beat) for step in f.onset_steps}
    return float(1.0 - len(occupied) / f.total_beats)


def _polyphony_stats(f: PieceFeatures) -> Tuple[float, float]:
    if not f.onset_pitches:
        return (0.0, 0.0)
    sizes = np.asarray([len(p) for p in f.onset_pitches], dtype=np.float64)
    chord_rate = float((sizes > 1).mean())
    return float(sizes.mean()), chord_rate


def _harsh_interval_rate(f: PieceFeatures) -> float:
    """同起音（same-onset）的音里，小二度/大七度（音级差 1）占比——刺耳和声的粗略代理。"""
    total = 0
    harsh = 0
    for pitches in f.onset_pitches:
        if len(pitches) < 2:
            continue
        for i in range(len(pitches)):
            for j in range(i + 1, len(pitches)):
                total += 1
                if abs(pitches[i] - pitches[j]) % 12 in (1, 11):
                    harsh += 1
    return float(harsh / total) if total else 0.0


def sounding_harsh_interval_rate(features: PieceFeatures) -> float:
    """跨网格步检查同时发声（含延音跨起音碰撞）的音对里，小二度/大七度占比。"""
    if not features.has_notes:
        return 0.0
    events: Dict[int, List[Tuple[int, int]]] = {}
    for note in features.notes:
        start_step = note.start // features.step
        end_step = max(start_step + 1, (note.start + note.duration) // features.step)
        pitch = int(note.pitch)
        events.setdefault(start_step, []).append((1, pitch))
        events.setdefault(end_step, []).append((-1, pitch))
    times = sorted(events)
    active: Counter = Counter()
    total = 0
    harsh = 0
    for idx in range(len(times) - 1):
        t = times[idx]
        for delta, pitch in events[t]:
            active[pitch] += delta
            if active[pitch] <= 0:
                del active[pitch]
        dt = times[idx + 1] - t
        if dt <= 0:
            continue
        pitches = list(active.elements())
        k = len(pitches)
        if k < 2:
            continue
        step_pairs = 0
        step_harsh = 0
        for i in range(k):
            pi = pitches[i]
            for j in range(i + 1, k):
                step_pairs += 1
                if abs(pi - pitches[j]) % 12 in (1, 11):
                    step_harsh += 1
        total += step_pairs * dt
        harsh += step_harsh * dt
    return float(harsh / total) if total else 0.0


def prompt_key_scale_consistency(
    continuation: PieceFeatures, prompt: PieceFeatures
) -> float:
    """按 prompt 的估计调性，计算 continuation 的时值加权调内音比例（1 = 完全在 prompt 调内）。"""
    if not continuation.has_notes or not prompt.has_notes:
        return 0.0
    key, _ = estimate_key(prompt)
    if key == "unknown":
        return 0.0
    tonic_name, mode = key.split()
    tonic = PITCH_NAMES.index(tonic_name)
    base = MAJOR_SCALE if mode == "major" else MINOR_SCALE
    scale = {(int(x) + tonic) % 12 for x in base}
    weights = continuation.duration_steps.astype(np.float64)
    inside = sum(
        float(w) for pc, w in zip(continuation.pitch_classes, weights) if int(pc) in scale
    )
    total = float(weights.sum())
    return inside / total if total > 0 else 0.0


def _interval_stats(f: PieceFeatures) -> Tuple[float, float, float]:
    """旋律线（每个 onset 的最高音）的音程统计：(平均绝对音程, 跳进率, 音程熵)。"""
    if len(f.melody) < 2:
        return (0.0, 0.0, 0.0)
    intervals = np.diff(f.melody)
    abs_int = np.abs(intervals)
    leap_rate = float((abs_int >= 5).mean())
    counts = np.bincount(np.clip(intervals + 24, 0, 48), minlength=49)
    return (float(abs_int.mean()), leap_rate, _normalized_entropy(counts, 49))


def _duration_stats(f: PieceFeatures) -> Tuple[float, float, float]:
    if len(f.duration_steps) == 0:
        return (0.0, 0.0, 0.0)
    counts = np.bincount(np.clip(f.duration_steps, 1, 64), minlength=65)
    return (
        float(f.duration_steps.mean()),
        _normalized_entropy(counts, 64),
        float(np.percentile(f.duration_steps, 90)),
    )


def _ioi_stats(f: PieceFeatures) -> Tuple[float, float]:
    if len(f.onset_steps) < 2:
        return (0.0, 0.0)
    ioi = np.diff(f.onset_steps)
    counts = np.bincount(np.clip(ioi, 1, 64), minlength=65)
    return (float(ioi.mean()), _normalized_entropy(counts, 64))


def _event_ngrams(f: PieceFeatures, n: int = 4) -> List[Tuple[int, ...]]:
    """以 (相对起音间隔, 音高, 时值) 为原子构造 n-gram，衡量重复与新颖度。

    早先版本把**绝对起点**放进原子，导致同一动机在下一小节重复时被当成不同内容：
    16 小节完全重复的曲子会得到 repetition_rate=0。改成相对间隔后，移位的重复能被识别。
    """
    if not f.has_notes:
        return []
    atoms: List[Tuple[int, int, int]] = []
    prev_onset: Optional[int] = None
    for note in sorted(f.notes, key=lambda x: (x.start, x.pitch)):
        onset = int(round(note.start / f.step))
        delta = onset if prev_onset is None else onset - prev_onset
        atoms.append((delta, int(note.pitch), int(round(note.duration / f.step))))
        prev_onset = onset
    if len(atoms) < n:
        return [tuple(atoms)]
    return [tuple(atoms[i : i + n]) for i in range(len(atoms) - n + 1)]


def _repetition(f: PieceFeatures, n: int = 4) -> Tuple[float, float]:
    grams = _event_ngrams(f, n)
    if not grams:
        return (0.0, 0.0)
    total = len(grams)
    distinct = len(set(grams))
    return (float(1.0 - distinct / total), float(distinct / total))


def _compression_ratio(f: PieceFeatures) -> float:
    """zlib(音高序列) / 原始长度。

    **越低 = 越可压缩 = 越重复**；越高 = 越接近噪声。
    早先把它称作 "compressibility" 并在文档里写「越高越可预测」，方向正好相反。
    """
    if not f.has_notes:
        return 1.0
    raw = bytes([min(255, max(0, note.pitch)) for note in f.notes[:2000]])
    if len(raw) < 8:
        return 1.0
    return float(min(1.0, len(zlib.compress(raw, 6)) / (len(raw) + 1)))


def _self_similarity(f: PieceFeatures) -> Tuple[float, float]:
    """(相邻小节相似度, 动机复用度)。

    每小节特征 = 12 维音级直方图 ++ onset 0/1 向量，做 L2 归一化后取余弦。
    动机复用度 = 每个小节与非相邻（间隔 ≥ 4 小节）小节的最大相似度的均值。
    """
    bars = f.bar_onsets()
    pcs = f.bar_pitch_classes()
    if len(bars) < 2:
        return (0.0, 0.0)
    feats = []
    for positions, pc in zip(bars, pcs):
        hist = np.zeros(12, dtype=np.float64)
        for value in pc:
            hist[int(value)] += 1
        onset_vec = np.zeros(f.steps_per_bar, dtype=np.float64)
        onset_vec[np.clip(positions, 0, f.steps_per_bar - 1)] = 1.0
        feat = np.concatenate([hist, onset_vec])
        norm = np.linalg.norm(feat)
        feats.append(feat / norm if norm > 0 else feat)
    matrix = np.stack(feats)
    sim = matrix @ matrix.T
    adjacent = float(np.mean([sim[i, i + 1] for i in range(len(feats) - 1)]))
    reuse_scores = []
    for i in range(len(feats)):
        candidates = [sim[i, j] for j in range(len(feats)) if abs(i - j) >= 4]
        reuse_scores.append(max(candidates) if candidates else 0.0)
    return (adjacent, float(np.mean(reuse_scores)))


def _velocity_stats(f: PieceFeatures) -> Tuple[float, float, float]:
    if len(f.velocities) == 0:
        return (0.0, 0.0, 0.0)
    counts = np.bincount(np.clip(f.velocities, 1, 127), minlength=128)
    return (
        float(f.velocities.mean()),
        float(f.velocities.std()),
        _normalized_entropy(counts, 127),
    )


@dataclass(frozen=True)
class MetricSpec:
    name: str
    description: str
    higher_is_better: Optional[bool]  # None = 无方向，只做参考
    group: str


METRIC_SPECS: Dict[str, MetricSpec] = {
    "pitch_class_entropy": MetricSpec("pitch_class_entropy", "音级分布熵（0-1），过低=只用少数音", None, "tonal"),
    "scale_consistency": MetricSpec("scale_consistency", "按估计调性的调内音时值占比", True, "tonal"),
    "key_strength": MetricSpec("key_strength", "Krumhansl 调性相关强度（0-1），越高调性越明确", True, "tonal"),
    "groove_consistency": MetricSpec("groove_consistency", "相邻小节节奏模式一致性（1-Hamming）", None, "rhythm"),
    "empty_beat_rate": MetricSpec("empty_beat_rate", "空拍占比，过高=稀疏/中断", None, "rhythm"),
    "duration_entropy": MetricSpec("duration_entropy", "时值分布熵（0-1），过低=音符等长", None, "rhythm"),
    "mean_duration_steps": MetricSpec("mean_duration_steps", "平均时值（1/16 音符格）", None, "rhythm"),
    "ioi_entropy": MetricSpec("ioi_entropy", "起音间隔熵（0-1）", None, "rhythm"),
    "mean_ioi_steps": MetricSpec("mean_ioi_steps", "平均起音间隔（格）", None, "rhythm"),
    "chord_rate": MetricSpec("chord_rate", "多音同击占比（和弦密度）", None, "texture"),
    "mean_polyphony": MetricSpec("mean_polyphony", "每起音平均音数（onset 复调数）", None, "texture"),
    "harsh_interval_rate": MetricSpec("harsh_interval_rate", "同起音小二度/大七度占比", False, "texture"),
    "mean_abs_interval": MetricSpec("mean_abs_interval", "旋律平均绝对音程（半音）", None, "melody"),
    "leap_rate": MetricSpec("leap_rate", "跳进（≥5 半音）占比", None, "melody"),
    "interval_entropy": MetricSpec("interval_entropy", "音程分布熵（0-1）", None, "melody"),
    "repetition_rate": MetricSpec("repetition_rate", "4-gram 事件重复率，过高=复读机", None, "structure"),
    "novelty": MetricSpec("novelty", "4-gram 唯一率", None, "structure"),
    "bar_similarity": MetricSpec("bar_similarity", "相邻小节特征余弦相似度", None, "structure"),
    "motif_reuse": MetricSpec("motif_reuse", "与非相邻小节的最大相似度均值", None, "structure"),
    "compression_ratio": MetricSpec("compression_ratio", "zlib 压缩率：越低=越可压缩=越重复", False, "structure"),
    "notes_per_bar": MetricSpec("notes_per_bar", "每小节平均音符数", None, "density"),
    "pitch_range": MetricSpec("pitch_range", "音域（半音）", None, "tonal"),
    "mean_pitch": MetricSpec("mean_pitch", "平均音高（MIDI 号）", None, "tonal"),
    "velocity_mean": MetricSpec("velocity_mean", "平均力度", None, "expression"),
    "velocity_std": MetricSpec("velocity_std", "力度标准差（表情动态）", None, "expression"),
    "velocity_entropy": MetricSpec("velocity_entropy", "力度分布熵（0-1）", None, "expression"),
}


def compute_metrics(features: PieceFeatures, n_gram: int = 4) -> Dict[str, float]:
    """计算一个 Piece 的全部标量指标。空曲子返回 0 向量并标记 ``empty``。"""
    out: Dict[str, float] = {}
    if not features.has_notes:
        return {"empty": 1.0, **{name: 0.0 for name in METRIC_SPECS}}

    hist12 = pitch_class_histogram(features)
    key, key_strength = estimate_key(features)
    mean_poly, chord_rate = _polyphony_stats(features)
    mean_abs_int, leap_rate, interval_entropy = _interval_stats(features)
    mean_dur, dur_entropy, dur_p90 = _duration_stats(features)
    mean_ioi, ioi_entropy = _ioi_stats(features)
    repetition, novelty = _repetition(features, n_gram)
    bar_sim, motif = _self_similarity(features)
    vel_mean, vel_std, vel_entropy = _velocity_stats(features)

    out.update(
        {
            "empty": 0.0,
            "pitch_class_entropy": _normalized_entropy(hist12 * 1e6, 12),
            "scale_consistency": _scale_consistency(features),
            "key_strength": max(0.0, min(1.0, float(key_strength))),
            "groove_consistency": _groove_consistency(features),
            "empty_beat_rate": _empty_beat_rate(features),
            "duration_entropy": dur_entropy,
            "mean_duration_steps": mean_dur,
            "ioi_entropy": ioi_entropy,
            "mean_ioi_steps": mean_ioi,
            "chord_rate": chord_rate,
            "mean_polyphony": mean_poly,
            "harsh_interval_rate": _harsh_interval_rate(features),
            "mean_abs_interval": mean_abs_int,
            "leap_rate": leap_rate,
            "interval_entropy": interval_entropy,
            "repetition_rate": repetition,
            "novelty": novelty,
            "bar_similarity": bar_sim,
            "motif_reuse": motif,
            "compression_ratio": _compression_ratio(features),
            "notes_per_bar": float(len(features.notes) / max(1, features.total_bars)),
            "pitch_range": float(features.pitches.max() - features.pitches.min()),
            "mean_pitch": float(features.pitches.mean()),
            "velocity_mean": vel_mean,
            "velocity_std": vel_std,
            "velocity_entropy": vel_entropy,
            # 非标量指标单独放（不进入均值表）
            "_key": key,
            "_key_strength": key_strength,
            "_duration_p90": dur_p90,
        }
    )
    return out
