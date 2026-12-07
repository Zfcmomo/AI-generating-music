"""节奏骨架：从 prompt 里抽出「节奏」，铺到固定长度，作为强制解码计划。

这一层回答一个很具体的问题：**为什么续写一进来节奏就变了？**
因为自由采样时，`Bar / Position / Dur` 和音高一样由模型自己决定；2.7M 参数学不准
小节长度，于是续写的密度、时值与 prompt 不在一个量级。把时间轴从模型手里拿走、
只留音高与力度给它采样，是把「结构」与「内容」分开控制的最小改动。

审计（``reports/audit_20261116``）指出的两个实现错误在这里修掉：

1. **采样槽必须带类型**。计划里只写 ``sample`` 时，通用采样器可以在「音高槽」里
   采到 ``Bar`` / ``Position`` / ``EOS``，时间轴照样被改写（实测 18 段中 0 段
   符合计划）。现在每个槽显式标成 ``pitch`` 或 ``velocity``，解码时按类型掩码。
2. **循环次数按输出小节数算**。旧实现把「模式重复 8 次」当成「输出 8 小节」，
   4 小节模式就变成 32 小节，挤掉上下文后 prompt 被悄悄裁到 10 个 token。
   现在 ``output_bars`` 是输出总小节数，预算不够**报错**，不删上下文。

另外，``cut_prompt`` 把 prompt 切在**完整小节边界**上：audit 发现 9 首里有 6 首的
第 128 个 token 停在 Pitch/Velocity，一个音都没弹完。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .events import steps_per_bar as _steps_per_bar
from .midi_io import Piece, TimeSignature
from .tokenizer import Vocab

__all__ = [
    "FORCE",
    "PITCH",
    "VELOCITY",
    "PlanNote",
    "RhythmPlan",
    "PromptCut",
    "extract_pattern",
    "build_rhythm_plan",
    "bars_for_seconds",
    "cut_prompt",
]

FORCE = "force"
PITCH = "pitch"
VELOCITY = "velocity"

Step = Tuple[str, Optional[int]]


@dataclass(frozen=True)
class PlanNote:
    """计划里的一个音：起点（相对计划开始，单位=格）与时值（格）。"""

    onset_step: int
    duration_steps: int


@dataclass
class RhythmPlan:
    """一条解码计划。

    ``steps`` 是逐步指令：``("force", token_id)`` 强制该 token；
    ``("pitch", None)`` / ``("velocity", None)`` 只允许从对应类型的 token 里采样。
    """

    steps: Tuple[Step, ...]
    notes: Tuple[PlanNote, ...]
    bars: int
    pattern_bars: int
    bar_steps: int
    time_signature: Optional[Tuple[int, int]] = None
    max_duration: int = 64

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def n_notes(self) -> int:
        return len(self.notes)

    def token_names(self, vocab: Vocab) -> List[str]:
        """给 manifest / 复现用的可读计划。"""
        return [vocab.token(int(value)) if kind == FORCE else kind for kind, value in self.steps]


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
        """计划开始处的绝对格号（= prompt 的完整小节数 × 每小节格数）。"""
        return self.bars * self.bar_steps

    @property
    def end_tick(self) -> int:
        return self.end_step * self.step_ticks

    def _tick_seconds(self, ticks: int) -> float:
        return ticks * 60.0 / (max(1e-6, float(self.bpm)) * max(1, self.piece.ppq))

    @property
    def boundary_seconds(self) -> float:
        """**小节边界**的时刻（= 续写真正进入的时间）。

        这才是试听切窗该用的量。``last_note_seconds`` 是最后一个音的结束时刻，
        两者在「延音跨小节」或「末尾休止」时并不相同 ——
        用后者切窗会让接缝整体偏移（实测最多 1.32 秒）。
        """
        return self._tick_seconds(self.end_tick)

    @property
    def last_note_seconds(self) -> float:
        return self._tick_seconds(self.piece.duration_ticks)

    @property
    def bar_seconds(self) -> float:
        return self.boundary_seconds / max(1, self.bars)


# ---------------------------------------------------------------------------
# 骨架提取
# ---------------------------------------------------------------------------
def _signature(piece: Piece) -> TimeSignature:
    return piece.time_signatures[0] if piece.time_signatures else TimeSignature(0, 4, 4)


def extract_pattern(
    prompt_piece: Piece,
    *,
    last_bars: int = 2,
    steps_per_beat: int = 4,
    max_duration: int = 64,
    max_positions: int = 32,
    end_bar: Optional[int] = None,
) -> Tuple[List[List[Tuple[int, List[int]]]], int, Optional[int]]:
    """抽出 prompt 最后 ``last_bars`` 个小节的节奏型。

    返回 ``(pattern, bar_steps, last_bar)``。``pattern`` 每个元素是一个小节：
    ``[(position, [duration, ...]), ...]``，**空小节保留为空列表**（休止也是节奏）。

    ``end_bar`` 必须由调用方用**已知的小节边界**传入（通常是 prompt 的
    ``cut.bars - 1``）。不传时退化成「最后一个起音所在小节」——那会把末尾的
    休止小节吃掉，把「有音＋休止」错抽成「休止＋有音」，整段模式相位偏一小节
    （``ff8-lfp`` 就是这样错的）。
    """
    sig = _signature(prompt_piece)
    bar_steps = _steps_per_bar(sig, steps_per_beat)
    step = max(1, prompt_piece.ppq // steps_per_beat)
    if not prompt_piece.notes:
        return [], bar_steps, None

    if end_bar is None:
        end_bar = max(note.start // step // bar_steps for note in prompt_piece.notes)
    end_bar = max(0, int(end_bar))
    first_bar = max(0, end_bar - max(1, int(last_bars)) + 1)

    pattern: List[List[Tuple[int, List[int]]]] = []
    for bar in range(first_bar, end_bar + 1):
        positions: Dict[int, List[int]] = {}
        for note in prompt_piece.notes:
            onset_steps = note.start // step
            if onset_steps // bar_steps != bar:
                continue
            pos = onset_steps % bar_steps
            if pos >= max_positions:  # 词表装不下这么靠后的位置
                continue
            duration = max(1, min(int(max_duration), note.duration // step))
            positions.setdefault(pos, []).append(duration)
        pattern.append(sorted(positions.items()))
    return pattern, bar_steps, end_bar


def build_rhythm_plan(
    prompt_piece: Piece,
    vocab: Vocab,
    *,
    last_bars: int = 2,
    output_bars: int = 8,
    steps_per_beat: int = 4,
    max_duration: int = 64,
    max_positions: int = 32,
    repeat_bars: Optional[int] = None,
    end_bar: Optional[int] = None,
) -> RhythmPlan:
    """用 prompt 最后 ``last_bars`` 小节的节奏，铺满 ``output_bars`` 个小节。

    ``repeat_bars`` 是旧参数名的兼容别名：旧语义是「模式重复 N 次」，会把 4 小节
    模式放大成 32 小节；现在一律解释成**输出总小节数**，与 ``output_bars`` 等价。

    ``end_bar`` 用已知的小节边界指定「最后一个小节是第几小节」，
    否则末尾的休止小节会被漏掉（模式相位错一小节）。
    """
    if repeat_bars is not None:
        output_bars = int(repeat_bars)
    bars = max(1, int(output_bars))
    signature = _signature(prompt_piece)
    time_signature = (signature.numerator, signature.denominator)

    pattern, bar_steps, _ = extract_pattern(
        prompt_piece,
        last_bars=last_bars,
        steps_per_beat=steps_per_beat,
        max_duration=max_duration,
        max_positions=max_positions,
        end_bar=end_bar,
    )
    if not pattern:
        return RhythmPlan(
            steps=(), notes=(), bars=0, pattern_bars=0, bar_steps=bar_steps,
            time_signature=time_signature, max_duration=max_duration,
        )

    steps: List[Step] = []
    notes: List[PlanNote] = []
    for bar in range(bars):
        # 每一小节（含第一小节）都以 Bar 开头：prompt 停在完整小节线上，
        # 所以计划的第一件事就是「进入下一小节」。漏掉这个 Bar 会让起点退回到
        # prompt 最后一小节里（旧实现的音符堆叠就是这么来的）。
        steps.append((FORCE, vocab.id("Bar")))
        bar_onset = bar * bar_steps
        for pos, durations in pattern[bar % len(pattern)]:
            steps.append((FORCE, vocab.id(f"Pos_{pos}")))
            for duration in durations:
                steps.append((PITCH, None))
                steps.append((VELOCITY, None))
                steps.append((FORCE, vocab.id(f"Dur_{duration}")))
                notes.append(PlanNote(bar_onset + pos, duration))

    return RhythmPlan(
        steps=tuple(steps),
        notes=tuple(notes),
        bars=bars,
        pattern_bars=len(pattern),
        bar_steps=bar_steps,
        time_signature=time_signature,
        max_duration=max_duration,
    )


def bars_for_seconds(
    piece: Piece,
    seconds: float,
    *,
    steps_per_beat: int = 4,
    minimum: int = 1,
    maximum: int = 64,
) -> int:
    """要让 ``seconds`` 秒的音乐铺满多少个小节（按该曲自己速度算，不是拍脑袋 8）。"""
    sig = _signature(piece)
    beats = int(sig.numerator) * 4.0 / int(sig.denominator)
    bpm = max(1e-6, float(piece.tempo_bpm_at(0)))
    bar_seconds = beats * 60.0 / bpm
    bars = int(math.ceil(float(seconds) / bar_seconds - 1e-9))
    return max(int(minimum), min(int(maximum), bars))


# ---------------------------------------------------------------------------
# prompt 切分
# ---------------------------------------------------------------------------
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
    """把 prompt 切在完整小节边界上（最后一个 token 是 ``Dur`` 或 ``Bar``）。

    审计发现 6/9 首的前 128 token 停在 Pitch/Velocity，模型拿到的是半截音；
    音频那边却在放完整前奏，两边的「接缝」根本不是同一个位置。

    选多长：按本曲速度算出「大约 ``prefer_seconds`` 秒需要多少小节」，取最接近
    ``max_tokens`` 预算内那个完整小节数。**不是**「能塞多少塞多少」——旧实现
    动辄吃掉 240 token 的上下文，把生成预算挤到装不下计划。
    """
    candidates: List[Tuple[int, int]] = []  # (cut_len, complete_bars)
    bar = 0  # 当前正在填充的小节序号
    prev: Optional[str] = None
    last_end = 0  # 最后一个非 special token 之后的位置（不含末尾 EOS）
    for index, raw in enumerate(tokens):
        token_id = int(raw)
        kind = vocab.token_types[token_id] if 0 <= token_id < len(vocab.tokens) else "special"
        if kind == "special":
            continue
        last_end = index + 1
        if kind == "bar":
            # 小节线之前的 token 恰好把 0..bar 小节写完整 → 完整小节数 = bar + 1
            if prev in ("duration", "bar") and bar + 1 >= int(min_bars):
                candidates.append((index, bar + 1))
            bar += 1
        prev = kind
    # 序列末尾也是合法边界（整段 prompt 都用上）；只在不以小节线收尾时加，
    # 否则会多算一个空小节。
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
        # 先贴近理想小节数；同样接近时宁可多给一点上下文
        cut, bars = max(fits, key=lambda c: (-abs(c[1] - ideal), c[1], c[0]))
    else:
        cut, bars = min(candidates, key=lambda c: c[0])  # 预算太紧：取最小的完整边界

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
