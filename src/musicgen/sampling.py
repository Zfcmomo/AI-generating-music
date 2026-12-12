"""采样策略与语法约束解码。

音乐生成里，「怎么采样」几乎和「模型多大」一样重要：
    - 贪心/argmax 会让序列在几小节内退化成单音反复（Holtzman et al., 2019 的现象在音乐上更明显）；
    - 纯温度采样又容易跑出不符合语法的事件（有 Pitch 没 Duration、连续两个 Bar）。

本模块提供两层：
1. ``probs``：语法/类型掩码 → 重复惩罚（CTRL 窗口）→ 温度 → top-k → top-p，输出归一化概率；
2. ``constraint``：基于 token 语义类型的状态机，保证 REMI 语法合法
   （Pitch 之后必须跟 Duration、Position 不能超出当前拍号小节长度）。

约束解码是「小数据模型」的性价比最高的补丁：2.7M 参数不可能学会所有语法细节，
但语法是确定的，用代码保证比让模型学更划算。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import SamplingConfig
from .events import steps_per_bar
from .midi_io import TimeSignature
from .tokenizer import Vocab

__all__ = ["Sampler", "REMIStateMachine"]

_STRUCT_TOKEN_TYPES = frozenset({"bar", "position", "timesig", "tempo"})


class REMIStateMachine:
    """跟踪 REMI token 流的语法状态，给出下一步的合法 token 集合。

    状态迁移（与 ``REMITokenizer.encode`` 的输出顺序严格对应）：

        START --Tempo/TimeSig--> START --Bar--> BAR --Position--> SLOT
        SLOT --Pitch--> PITCH --Velocity--> VELOCITY --Duration--> SLOT
        SLOT --Position/Bar--> SLOT/BAR ；SLOT --EOS--> 结束
    """

    def __init__(
        self,
        vocab: Vocab,
        steps_per_beat: int = 4,
        *,
        enabled: bool = True,
        time_signature: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.vocab = vocab
        self.steps_per_beat = steps_per_beat
        self.enabled = enabled
        self.types: List[str] = list(vocab.token_types)
        self.default_bar_steps = steps_per_bar(
            TimeSignature(0, *(time_signature or (4, 4))), steps_per_beat
        )
        self.pitch_values = {
            tid: int(vocab.token(tid).split("_")[1]) for tid in vocab.ids_of_type("pitch")
        }
        self.pitch_ids = sorted(self.pitch_values, key=self.pitch_values.__getitem__)
        self.velocity_ids = set(vocab.ids_of_type("velocity"))
        self.duration_ids = set(vocab.ids_of_type("duration"))
        self.bar_ids = set(vocab.ids_of_type("bar"))
        self.position_ids = set(vocab.ids_of_type("position"))
        self.tempo_ids = set(vocab.ids_of_type("tempo"))
        self.timesig_ids = set(vocab.ids_of_type("timesig"))
        self.eos_id = vocab.eos_id
        self.bos_id = vocab.bos_id
        self.pad_id = vocab.pad_id
        # 每个 Position token 的序号，用于校验 < 当前小节格数
        self.position_values = {
            tid: int(vocab.token(tid).split("_")[1]) for tid in self.position_ids
        }
        self.reset()

    def reset(self) -> None:
        self.state = "start"
        self.bar_steps = self.default_bar_steps
        self.last_pitch_value_at_position: Optional[int] = None
        self.position = 0  # 当前小节内位置（格），用于禁止时间倒流
        self.pitches_at_position: set = set()  # 同一位置上已经发过的音高，避免重复音
        self.bar_index = 0  # 绝对小节号，用来算「这个音还在响」
        self.sounding: Dict[int, int] = {}  # pitch_id -> 结束的绝对格号
        self.last_pitch: Optional[int] = None
        self._allowed: Optional[torch.Tensor] = None

    @property
    def abs_step(self) -> int:
        return self.bar_index * self.bar_steps + self.position

    # -- 状态迁移 -----------------------------------------------------
    def observe(self, token_id: int) -> None:
        if not self.enabled:
            return
        if token_id in self.bar_ids:
            self.state = "bar"
            self.bar_index += 1
            self.position = 0
            self.pitches_at_position.clear()
            self.last_pitch_value_at_position = None
            return
        if token_id in self.position_ids:
            self.state = "slot"
            self.position = self.position_values[token_id]
            self.pitches_at_position.clear()
            self.last_pitch_value_at_position = None
            return
        if token_id in self.timesig_ids:
            _, num, den = self.vocab.token(token_id).split("_")
            self.bar_steps = steps_per_bar(TimeSignature(0, int(num), int(den)), self.steps_per_beat)
            return
        if token_id in self.tempo_ids:
            return
        if token_id in self.pitch_values:
            self.state = "pitch"
            self.pitches_at_position.add(token_id)
            self.last_pitch = token_id
            self.last_pitch_value_at_position = self.pitch_values[token_id]
            return
        if token_id in self.velocity_ids:
            self.state = "velocity"
            return
        if token_id in self.duration_ids:
            # 记下这个音什么时候结束：同一音高不能在还响着的时候再次起音。
            # MIDI 本身表达不了「同音高重叠」，写出去再读回来会把时值配错。
            duration = int(self.vocab.token(token_id).split("_")[1])
            if self.last_pitch is not None:
                self.sounding[self.last_pitch] = self.abs_step + duration
                self.last_pitch = None
            self.state = "slot"
            return
        if token_id in (self.bos_id, self.eos_id, self.pad_id):
            return

    # -- 合法集合 -----------------------------------------------------
    def allowed_mask(
        self,
        device: torch.device,
        allow: Optional[torch.Tensor] = None,
        *,
        remaining_pitches: int = 0,
    ) -> Optional[torch.Tensor]:
        if not self.enabled:
            return None
        if self._allowed is None or self._allowed.device != device:
            self._allowed = torch.zeros(len(self.types), dtype=torch.bool, device=device)
        mask = self._allowed
        mask.zero_()

        def permit(ids) -> None:
            if ids:
                mask[torch.tensor(sorted(ids), device=device, dtype=torch.long)] = True

        if self.state == "start":
            permit(self.tempo_ids)
            permit(self.timesig_ids)
            permit(self.bar_ids)
            permit(self.position_ids)
            mask[self.eos_id] = True
        elif self.state == "bar":
            # 空小节（休止）在小节线之后仍然合法：编码器就是靠连续 Bar 表示休止，
            # 骨架计划也会为休止小节发一个 Bar，所以这里必须放行。
            permit(self.bar_ids)
            permit(self.position_ids)
            mask[self.eos_id] = True
        elif self.state in ("slot", "note"):
            permit(self._available_pitches(allow, remaining_pitches))
            permit(self.bar_ids)
            permit(self.position_ids)
            mask[self.eos_id] = True
        elif self.state == "pitch":
            if self.velocity_ids:
                permit(self.velocity_ids)
            else:
                permit(self.duration_ids)
        elif self.state == "velocity":
            permit(self.duration_ids)
        else:  # 未知状态：不做限制
            return None

        # Position 限制：不能超出当前拍号的小节长度，也不能在同一小节内往回走
        for tid, value in self.position_values.items():
            if value >= self.bar_steps or value < self.position:
                mask[tid] = False
            elif value == self.position and self.state in ("slot", "note"):
                # 回到同一位置没有意义（所有音都已经发完），只会制造重复事件
                mask[tid] = False
        if not bool(mask.any()):
            return None
        return mask

    def _available_pitches(self, allow: Optional[torch.Tensor], remaining: int) -> List[int]:
        allowed_ids = None if allow is None else set(allow.nonzero().flatten().tolist())
        onset = self.abs_step
        pitches = [
            tid for tid in self.pitch_ids
            if (allowed_ids is None or tid in allowed_ids)
            and tid not in self.pitches_at_position
            and self.sounding.get(tid, onset) <= onset
        ]
        last_pitch = self.last_pitch_value_at_position
        if last_pitch is not None:
            ascending = [tid for tid in pitches if self.pitch_values[tid] > last_pitch]
            if len(ascending) > remaining:
                pitches = ascending
        # Reserve enough higher legal pitches to finish the planned chord.
        return pitches[:max(0, len(pitches) - remaining)]


class TSDStateMachine:
    """TSD 词表的语法状态机：``Shift / Pitch / Velocity / Duration``。

    没有 Bar/Position，所以时间只能靠 ``Shift`` 推进。若沿用 REMI 的状态机，
    ``Shift`` 永远不被允许，模型会把所有音符堆在同一个时间点上（实测复调 159），
    这正是 TSD 无节拍先验的典型失效方式。
    """

    def __init__(self, vocab: Vocab, steps_per_beat: int = 4, *, enabled: bool = True) -> None:
        self.vocab = vocab
        self.steps_per_beat = steps_per_beat
        self.enabled = enabled
        self.types: List[str] = list(vocab.token_types)
        self.shift_ids = set(vocab.ids_of_type("shift"))
        self.pitch_ids = set(vocab.ids_of_type("pitch"))
        self.velocity_ids = set(vocab.ids_of_type("velocity"))
        self.duration_ids = set(vocab.ids_of_type("duration"))
        self.eos_id = vocab.eos_id
        self.bos_id = vocab.bos_id
        self.pad_id = vocab.pad_id
        self.reset()

    def reset(self) -> None:
        self.state = "start"
        self._mask: Optional[torch.Tensor] = None

    def observe(self, token_id: int) -> None:
        if not self.enabled:
            return
        if token_id in self.shift_ids or token_id in self.duration_ids:
            self.state = "start"
        elif token_id in self.pitch_ids:
            self.state = "pitch"
        elif token_id in self.velocity_ids:
            self.state = "velocity"

    def allowed_mask(self, device: torch.device) -> Optional[torch.Tensor]:
        if not self.enabled:
            return None
        if self._mask is None or self._mask.device != device:
            self._mask = torch.zeros(len(self.types), dtype=torch.bool, device=device)
        mask = self._mask
        mask.zero_()

        def allow(ids) -> None:
            if ids:
                mask[torch.tensor(sorted(ids), device=device, dtype=torch.long)] = True

        if self.state == "start":
            allow(self.shift_ids)
            allow(self.pitch_ids)
            mask[self.eos_id] = True
        elif self.state == "pitch":
            if self.velocity_ids:
                allow(self.velocity_ids)
            else:
                allow(self.duration_ids)
        elif self.state == "velocity":
            allow(self.duration_ids)
        else:
            return None
        if not bool(mask.any()):
            return None
        return mask


class Sampler:
    """把 logits 变成下一个 token 的采样分布。"""

    def __init__(
        self,
        cfg: SamplingConfig,
        vocab: Vocab,
        *,
        steps_per_beat: int = 4,
        constrained: Optional[bool] = None,
        time_signature: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.cfg = cfg
        self.vocab = vocab
        # 按词表形态选状态机：有 Shift 就是 TSD，有 Bar/Position 就是 REMI
        enabled = cfg.constrained if constrained is None else constrained
        if "shift" in vocab.token_types:
            self.constraint = TSDStateMachine(vocab, steps_per_beat, enabled=enabled)
        else:
            self.constraint = REMIStateMachine(
                vocab, steps_per_beat, enabled=enabled, time_signature=time_signature
            )
        self.pitch_ids = vocab.ids_of_type("pitch")
        self._type_is_struct = torch.tensor(
            [token_type in _STRUCT_TOKEN_TYPES for token_type in vocab.token_types],
            dtype=torch.bool,
        )
        self.generated: List[int] = []

    def reset(self) -> None:
        self.constraint.reset()
        self.generated = []

    def observe(self, token_id: int) -> None:
        """生成循环每采到一个 token 就调用一次，驱动语法状态机前进。"""
        self.constraint.observe(int(token_id))

    def probs(
        self,
        logits: torch.Tensor,
        generated: torch.Tensor,
        allow: Optional[torch.Tensor] = None,
        *,
        remaining_pitches: int = 0,
    ) -> torch.Tensor:
        """logits: (B, V)；generated: (B, T) 已生成序列。返回 (B, V) 概率。

        ``allow`` 是额外的「类型掩码」（长度 V 的 bool）：骨架解码用它把某个槽位
        限制成只能是 Pitch 或只能是 Velocity。语法掩码与类型掩码取交集，
        因此采样器无法在「音高槽」里塞进 Bar/Position/EOS。
        """
        logits = logits.float()

        # 1) 语法约束：把非法 token 的概率压到 -inf
        if allow is not None:
            allow = allow.to(device=logits.device, dtype=torch.bool)
        if isinstance(self.constraint, REMIStateMachine):
            mask = self.constraint.allowed_mask(
                logits.device, allow, remaining_pitches=remaining_pitches
            )
        else:
            mask = self.constraint.allowed_mask(logits.device)
        if allow is not None:
            mask = allow if mask is None else (mask & allow)
            if not bool(mask.any()):
                raise ValueError("No legal token for the requested sampling slot")
        if mask is not None:
            logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))

        # 2) 重复惩罚（CTRL 式）：只惩罚最近窗口内出现过的 token
        window = int(self.cfg.repetition_window)
        if self.cfg.repetition_penalty and self.cfg.repetition_penalty != 1.0 and window > 0:
            logits = logits.clone()
            recent = generated[:, -window:]
            penalty_mask = None
            if self.pitch_ids:
                penalty_mask = torch.zeros(logits.size(1), dtype=torch.bool, device=logits.device)
                penalty_mask[[tid for tid in self.pitch_ids if tid < logits.size(1)]] = True
            for row in range(logits.size(0)):
                ids = torch.unique(recent[row])
                ids = ids[(ids >= 0) & (ids < logits.size(1))]
                if penalty_mask is not None:
                    ids = ids[penalty_mask[ids]]
                values = logits[row, ids]
                logits[row, ids] = torch.where(
                    values < 0,
                    values * self.cfg.repetition_penalty,
                    values / self.cfg.repetition_penalty,
                )

        # 3) 温度（支持按结构 token 与音符 token 解耦温度）
        temperature = max(1e-5, float(self.cfg.temperature))
        struct_temperature = (
            None
            if self.cfg.struct_temperature is None
            else max(1e-5, float(self.cfg.struct_temperature))
        )
        if struct_temperature is None or abs(struct_temperature - temperature) < 1e-12:
            logits = logits / temperature
        else:
            if (
                isinstance(self.constraint, REMIStateMachine)
                and self.constraint.enabled
                and allow is None
                and self.constraint.state in ("start", "bar")
            ):
                logits = logits / struct_temperature
            elif (
                isinstance(self.constraint, REMIStateMachine)
                and self.constraint.enabled
                and allow is None
                and self.constraint.state in ("pitch", "velocity")
            ):
                logits = logits / temperature
            else:
                is_struct = self._type_is_struct
                if is_struct.device != logits.device:
                    self._type_is_struct = is_struct = is_struct.to(device=logits.device)
                if is_struct.numel() != logits.size(-1):
                    is_struct = is_struct[: logits.size(-1)]
                finite = torch.isfinite(logits)
                safe = torch.where(finite, logits, torch.zeros_like(logits))
                counts = finite.sum(dim=-1, keepdim=True).clamp_min(1)
                mean_legal = safe.sum(dim=-1, keepdim=True) / counts
                t_tok = torch.where(
                    is_struct,
                    logits.new_full((), struct_temperature),
                    logits.new_full((), temperature),
                )
                logits = (logits - mean_legal) / t_tok
        probs = F.softmax(logits, dim=-1)

        # 4) top-k
        if self.cfg.top_k and self.cfg.top_k > 0:
            k = min(int(self.cfg.top_k), probs.size(-1))
            kth = torch.topk(probs, k, dim=-1).values[..., -1, None]
            probs = probs.masked_fill(probs < kth, 0.0)

        # 5) top-p（nucleus）
        if self.cfg.top_p and 0.0 < self.cfg.top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            remove = cumulative - sorted_probs > self.cfg.top_p
            sorted_probs = sorted_probs.masked_fill(remove, 0.0)
            probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)

        denom = probs.sum(dim=-1, keepdim=True)
        if mask is None:
            fallback = torch.full_like(probs, 1.0 / probs.size(-1))
        else:
            fallback = mask.to(probs.dtype) / mask.sum()
        probs = torch.where(denom > 0, probs / denom, fallback)
        return probs

    def sample(
        self,
        logits: torch.Tensor,
        generated: torch.Tensor,
        allow: Optional[torch.Tensor] = None,
        *,
        remaining_pitches: int = 0,
    ) -> int:
        """Sample a token from the grammar and caller masks."""
        probs = self.probs(logits, generated, allow=allow, remaining_pitches=remaining_pitches)
        return int(torch.multinomial(probs, 1).item())
