"""完整小节边界上的 prompt 切分与时间-小节换算工具。

用于纯自由解码续写与评估：
  - ``cut_prompt`` 确保 prompt 严格切在完整小节线处（最后一个 token 为 ``Dur`` 或 ``Bar``），
    避免截断在半个音符上导致「模型接缝」与「音频接缝」错位；
  - ``bars_for_seconds`` 按曲目自身速度与拍号换算给定秒数覆盖的完整小节数。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .events import steps_per_bar as _steps_per_bar
from .midi_io import Piece, TimeSignature
from .tokenizer import Vocab

__all__ = [
    "PromptCut",
    "bars_for_seconds",
    "cut_prompt",
]


@dataclass
class PromptCut:
    """在完整小节边界上切出来的 prompt。"""

    tokens: List[int]
    bars: int
    bar_steps: int
    step_ticks: int
    piece: Piece
    bpm: float = 120.0

    @property
    def end_step(self) -> int:
        """续写开始处的绝对格号（= prompt 的完整小节数 × 每小节格数）。"""
        return self.bars * self.bar_steps

    @property
    def end_tick(self) -> int:
        return self.end_step * self.step_ticks

    def _tick_seconds(self, ticks: int) -> float:
        return ticks * 60.0 / (max(1e-6, float(self.bpm)) * max(1, self.piece.ppq))

    @property
    def boundary_seconds(self) -> float:
        """小节边界时刻（= 续写真正进入的时间），作为试听与评估切窗基准。"""
        return self._tick_seconds(self.end_tick)

    @property
    def last_note_seconds(self) -> float:
        return self._tick_seconds(self.piece.duration_ticks)

    @property
    def bar_seconds(self) -> float:
        return self.boundary_seconds / max(1, self.bars)


def _signature(piece: Piece) -> TimeSignature:
    return piece.time_signatures[0] if piece.time_signatures else TimeSignature(0, 4, 4)


def bars_for_seconds(
    piece: Piece,
    seconds: float,
    *,
    steps_per_beat: int = 4,
    minimum: int = 1,
    maximum: int = 64,
) -> int:
    """按曲目自身拍号与速度计算覆盖 ``seconds`` 秒所需的小节数。"""
    sig = _signature(piece)
    beats = int(sig.numerator) * 4.0 / int(sig.denominator)
    bpm = max(1e-6, float(piece.tempo_bpm_at(0)))
    bar_seconds = beats * 60.0 / bpm
    bars = int(math.ceil(float(seconds) / bar_seconds - 1e-9))
    return max(int(minimum), min(int(maximum), bars))


def cut_prompt(
    tokens: Sequence[int],
    *,
    vocab: Vocab,
    tokenizer,
    time_signature: Tuple[int, int] = (4, 4),
    default_bpm: float = 120.0,
    steps_per_beat: int = 4,
    max_tokens: int = 320,
    min_bars: int = 1,
    max_bars: int = 32,
    prefer_seconds: float = 8.0,
) -> PromptCut:
    """把 prompt 切在完整小节边界上（最后一个 token 为 ``Dur`` 或 ``Bar``）。"""
    candidates: List[Tuple[int, int]] = []
    bar = 0
    prev: Optional[str] = None
    last_end = 0
    for index, raw in enumerate(tokens):
        token_id = int(raw)
        kind = vocab.token_types[token_id] if 0 <= token_id < len(vocab.tokens) else "special"
        if kind == "special":
            continue
        last_end = index + 1
        if kind == "bar":
            if prev in ("duration", "bar") and bar + 1 >= int(min_bars):
                candidates.append((index, bar + 1))
            bar += 1
        prev = kind
    if prev == "duration" and bar + 1 >= int(min_bars):
        candidates.append((last_end, bar + 1))
    if not candidates:
        raise ValueError("prompt 里找不到完整小节边界（需要以 Dur 或 Bar 收尾）")

    numerator, denominator = int(time_signature[0]), int(time_signature[1])
    beats = numerator * 4.0 / denominator
    bar_seconds = max(1e-6, beats * 60.0 / max(1e-6, float(default_bpm)))
    ideal = int(math.ceil(float(prefer_seconds) / bar_seconds - 1e-9))
    ideal = max(int(min_bars), min(int(max_bars), ideal))

    fits = [c for c in candidates if c[0] <= int(max_tokens) and c[1] <= int(max_bars)]
    if fits:
        cut, bars = max(fits, key=lambda c: (-abs(c[1] - ideal), c[1], c[0]))
    else:
        cut, bars = min(candidates, key=lambda c: c[0])

    sig = TimeSignature(0, numerator, denominator)
    bar_steps = _steps_per_bar(sig, steps_per_beat)
    piece = tokenizer.decode(
        list(tokens[:cut]), time_signature=time_signature, default_bpm=default_bpm
    )
    return PromptCut(
        tokens=list(int(t) for t in tokens[:cut]),
        bars=bars,
        bar_steps=bar_steps,
        step_ticks=max(1, piece.ppq // steps_per_beat),
        piece=piece,
        bpm=float(default_bpm),
    )
