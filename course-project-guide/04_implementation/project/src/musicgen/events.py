"""事件规范化：把来源各异的 MIDI 归一成「同一 PPQ + 同一量化网格 + 单拍号 + 单速度」。

仓库里 92 首曲子的 PPQ 从 48 到 1024 不等，还有 896 个 tempo 变化的自由速度文件。
如果直接送进 tokenizer，词表与时间轴都会被少数异常文件支配，因此必须先做规范化：

    原始 tick ──重采样──> 480 PPQ ──网格吸附──> 1/16 音符网格 ──去重/去重叠──> 干净 Piece

规范化的每一个选择都会写进 ``NormalizeReport``，方便评估时回溯（见 docs/EVALUATION.md）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .midi_io import Note, Piece, TempoChange, TimeSignature

__all__ = [
    "CANONICAL_PPQ",
    "DEFAULT_STEPS_PER_BEAT",
    "NormalizeReport",
    "normalize_piece",
    "main_tempo_bpm",
    "steps_per_bar",
    "grid_ticks",
    "count_grid",
]

CANONICAL_PPQ = 480
DEFAULT_STEPS_PER_BEAT = 4  # 每拍 4 格 => 1/16 音符网格
PITCH_LO, PITCH_HI = 21, 108  # 标准 88 键钢琴
MAX_DURATION_STEPS = 64


@dataclass
class NormalizeReport:
    """记录一首曲子在规范化中被改动了什么，用于数据质量审计。"""

    name: str = ""
    source_ppq: int = 0
    source_notes: int = 0
    kept_notes: int = 0
    dropped_out_of_range: int = 0
    dropped_zero_length: int = 0
    clamped_short_notes: int = 0
    merged_duplicates: int = 0
    truncated_overlaps: int = 0
    dropped_polyphony: int = 0
    clamped_long_notes: int = 0
    tempo_changes: int = 0
    main_bpm: float = 120.0
    time_signature: str = "4/4"
    bars: float = 0.0
    extra: Dict[str, float] = field(default_factory=dict)

    @property
    def keep_ratio(self) -> float:
        return self.kept_notes / self.source_notes if self.source_notes else 0.0


def main_tempo_bpm(piece: Piece) -> float:
    """按「时间占比」加权取主速度，抗自由速度（rubato）与装饰性 tempo 波动。"""
    if not piece.tempos:
        return 120.0
    total = piece.duration_ticks
    if total <= 0:
        return piece.tempos[0].bpm
    weighted: List[Tuple[float, float]] = []
    for i, tempo in enumerate(piece.tempos):
        start = tempo.tick
        end = piece.tempos[i + 1].tick if i + 1 < len(piece.tempos) else total
        span = max(0, min(end, total) - start)
        if span > 0:
            weighted.append((tempo.bpm, span))
    if not weighted:
        return piece.tempos[0].bpm
    weighted.sort(key=lambda x: x[0])
    half = sum(w for _, w in weighted) / 2
    acc = 0.0
    for bpm, weight in weighted:
        acc += weight
        if acc >= half:
            return bpm
    return weighted[-1][0]


def grid_ticks(ppq: int = CANONICAL_PPQ, steps_per_beat: int = DEFAULT_STEPS_PER_BEAT) -> int:
    """一格对应的 tick 数。"""
    return max(1, ppq // steps_per_beat)


def steps_per_bar(signature: TimeSignature, steps_per_beat: int = DEFAULT_STEPS_PER_BEAT) -> int:
    """一小节有多少个网格格。6/8 在 steps_per_beat=4 时是 12 格而不是 24 格。"""
    return max(1, int(round(signature.numerator * 4 / signature.denominator * steps_per_beat)))


def normalize_piece(
    piece: Piece,
    *,
    target_ppq: int = CANONICAL_PPQ,
    steps_per_beat: int = DEFAULT_STEPS_PER_BEAT,
    pitch_lo: int = PITCH_LO,
    pitch_hi: int = PITCH_HI,
    max_polyphony: int = 10,
    max_duration_steps: int = MAX_DURATION_STEPS,
    drop_short_notes: bool = False,
) -> Tuple[Piece, NormalizeReport]:
    """把任意来源的 MIDI 规范成可训练的统一表示。

    - 只用第一个拍号（REMI 系实现的通行做法，92 首里 17 首中途变拍，属已知损失）
    - 只保留一个主速度（原始 tempo map 仍在 MIDI 里，但训练时不建模 rubato）
    - 同一音高、同一网格起点的重复音符合并；同音高重叠截断；超复调上限截断
    """
    step = grid_ticks(target_ppq, steps_per_beat)
    scale = target_ppq / float(piece.ppq or target_ppq)
    sig = piece.time_signatures[0]
    report = NormalizeReport(
        name=piece.name,
        source_ppq=piece.ppq,
        source_notes=len(piece.notes),
        tempo_changes=len(piece.tempos),
        main_bpm=main_tempo_bpm(piece),
        time_signature=f"{sig.numerator}/{sig.denominator}",
    )

    raw: List[Note] = []
    for note in piece.notes:
        if note.velocity <= 0 or not (pitch_lo <= note.pitch <= pitch_hi):
            report.dropped_out_of_range += 1
            continue
        start = int(round(note.start * scale / step)) * step
        dur = int(round(note.duration * scale / step))
        if dur <= 0:
            if drop_short_notes:
                report.dropped_zero_length += 1
                continue
            # 演奏 MIDI（如 MAESTRO）里大量断奏只有几十毫秒，不足一格；
            # 丢掉会让某些文件损失 60% 的音符，因此默认压到一格保留。
            dur = 1
            report.clamped_short_notes += 1
        if dur > max_duration_steps:
            dur = max_duration_steps
            report.clamped_long_notes += 1
        raw.append(
            Note(
                pitch=int(note.pitch),
                start=max(0, start),
                duration=dur * step,
                velocity=int(min(127, max(1, note.velocity))),
            )
        )

    # 同一 (pitch, start) 去重：保留更长、力度更大的那个
    merged: Dict[Tuple[int, int], Note] = {}
    for note in raw:
        key = (note.pitch, note.start)
        prev = merged.get(key)
        if prev is None:
            merged[key] = note
        else:
            report.merged_duplicates += 1
            merged[key] = Note(
                pitch=note.pitch,
                start=note.start,
                duration=max(prev.duration, note.duration),
                velocity=max(prev.velocity, note.velocity),
            )

    notes = sorted(merged.values(), key=lambda n: (n.start, n.pitch))

    # 同音高重叠：把前一个音符截断到后一个的起点，避免 MIDI 播放时挂音
    result: List[Note] = []
    last_end: Dict[int, int] = {}
    for note in notes:
        prev_end = last_end.get(note.pitch)
        if prev_end is not None and prev_end > note.start:
            for i in range(len(result) - 1, -1, -1):
                if result[i].pitch == note.pitch:
                    duration = note.start - result[i].start
                    if duration < step:
                        result.pop(i)
                    else:
                        result[i] = Note(
                            pitch=result[i].pitch,
                            start=result[i].start,
                            duration=duration,
                            velocity=result[i].velocity,
                        )
                    report.truncated_overlaps += 1
                    break
        result.append(note)
        last_end[note.pitch] = note.start + note.duration

    # 复调上限：同一起点音太多时按音高从低到高保留（钢琴上低音承担和声根音）
    by_onset: Dict[int, List[Note]] = {}
    for note in result:
        by_onset.setdefault(note.start, []).append(note)
    kept: List[Note] = []
    for onset in sorted(by_onset):
        group = sorted(by_onset[onset], key=lambda n: n.pitch)
        if len(group) > max_polyphony:
            report.dropped_polyphony += len(group) - max_polyphony
            group = group[:max_polyphony]
        kept.extend(group)

    kept.sort(key=lambda n: (n.start, n.pitch))
    normalized = Piece(
        notes=kept,
        ppq=target_ppq,
        tempos=[TempoChange(0, int(round(60_000_000 / max(20.0, report.main_bpm))))],
        time_signatures=[TimeSignature(0, sig.numerator, sig.denominator)],
        name=piece.name,
        source=piece.source,
    )
    report.kept_notes = len(kept)
    report.bars = round(normalized.duration_ticks / (sig.numerator * 4 * target_ppq / sig.denominator), 2) if kept else 0.0
    return normalized, report


def count_grid(piece: Piece, steps_per_beat: int = DEFAULT_STEPS_PER_BEAT) -> Dict[str, int]:
    """统计量化后落在网格上的情况，用来判断量化是否过粗。"""
    step = grid_ticks(piece.ppq, steps_per_beat)
    on_grid = sum(1 for n in piece.notes if n.start % step == 0 and n.duration % step == 0)
    return {"notes": len(piece.notes), "on_grid": on_grid, "step": step}
