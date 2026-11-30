"""采样策略与语法约束解码。

音乐生成里，「怎么采样」几乎和「模型多大」一样重要：
    - 贪心/argmax 会让序列在几小节内退化成单音反复（Holtzman et al., 2019 的现象在音乐上更明显）；
    - 纯温度采样又容易跑出不符合语法的事件（有 Pitch 没 Duration、连续两个 Bar）。

本模块提供两层：
1. ``probs``：温度 → top-k → top-p → 重复惩罚，输出归一化概率；
2. ``constraint``：基于 token 语义类型的状态机，保证 REMI 语法合法
   （Pitch 之后必须跟 Duration、Position 不能超出当前拍号小节长度）。

约束解码是「小数据模型」的性价比最高的补丁：2.7M 参数不可能学会所有语法细节，
但语法是确定的，用代码保证比让模型学更划算。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set

import torch
import torch.nn.functional as F

from .config import SamplingConfig
from .tokenizer import Vocab

__all__ = ["Sampler", "REMIStateMachine"]


class REMIStateMachine:
    """跟踪 REMI token 流的语法状态，给出下一步的合法 token 集合。

    状态迁移（与 ``REMITokenizer.encode`` 的输出顺序严格对应）：

        START --Tempo/TimeSig--> START --Bar--> BAR --Position--> SLOT
        SLOT --Pitch--> PITCH --Velocity--> VELOCITY --Duration--> SLOT
        SLOT --Position/Bar--> SLOT/BAR ；SLOT --EOS--> 结束
    """

    def __init__(self, vocab: Vocab, steps_per_beat: int = 4, *, enabled: bool = True) -> None:
        self.vocab = vocab
        self.steps_per_beat = steps_per_beat
        self.enabled = enabled
        self.types: List[str] = list(vocab.token_types)
        self.pitch_ids = set(vocab.ids_of_type("pitch"))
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
        self.bar_steps = 16  # 4/4 + steps_per_beat=4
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
            return
        if token_id in self.position_ids:
            self.state = "slot"
            self.position = self.position_values[token_id]
            self.pitches_at_position.clear()
            return
        if token_id in self.timesig_ids:
            _, num, den = self.vocab.token(token_id).split("_")
            self.bar_steps = max(
                1, int(round(int(num) * 4 / int(den) * self.steps_per_beat))
            )
            return
        if token_id in self.tempo_ids:
            return
        if token_id in self.pitch_ids:
            self.state = "pitch"
            self.pitches_at_position.add(token_id)
            self.last_pitch = token_id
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
    def allowed_mask(self, device: torch.device) -> Optional[torch.Tensor]:
        if not self.enabled:
            return None
        if self._allowed is None or self._allowed.device != device:
            self._allowed = torch.zeros(len(self.types), dtype=torch.bool, device=device)
        mask = self._allowed
        mask.zero_()

        def allow(ids) -> None:
            if ids:
                mask[torch.tensor(sorted(ids), device=device, dtype=torch.long)] = True

        if self.state == "start":
            allow(self.tempo_ids)
            allow(self.timesig_ids)
            allow(self.bar_ids)
            allow(self.position_ids)
            mask[self.eos_id] = True
        elif self.state == "bar":
            # 空小节（休止）在小节线之后仍然合法：编码器就是靠连续 Bar 表示休止，
            # 骨架计划也会为休止小节发一个 Bar，所以这里必须放行。
            allow(self.bar_ids)
            allow(self.position_ids)
            mask[self.eos_id] = True
        elif self.state in ("slot", "note"):
            allow(self.pitch_ids)
            allow(self.bar_ids)
            allow(self.position_ids)
            mask[self.eos_id] = True
        elif self.state == "pitch":
            if self.velocity_ids:
                allow(self.velocity_ids)
            else:
                allow(self.duration_ids)
        elif self.state == "velocity":
            allow(self.duration_ids)
        else:  # 未知状态：不做限制
            return None

        # Position 限制：不能超出当前拍号的小节长度，也不能在同一小节内往回走
        for tid, value in self.position_values.items():
            if value >= self.bar_steps or value < self.position:
                mask[tid] = False
            elif value == self.position and self.state in ("slot", "note"):
                # 回到同一位置没有意义（所有音都已经发完），只会制造重复事件
                mask[tid] = False
        # 同一位置不重复发同一个音高（否则会出现两个完全相同的起点+音高）
        if self.state in ("slot", "note") and self.pitches_at_position:
            mask[torch.tensor(sorted(self.pitches_at_position), device=device, dtype=torch.long)] = False
        # 还在响的音高不能重新起音：MIDI 无法区分两个重叠的同音高音符，
        # 写盘再读回来时值会被配错（实测会让骨架输出与计划不一致）
        if self.state in ("slot", "note") and self.sounding:
            still_sounding = [pid for pid, end in self.sounding.items() if end > self.abs_step]
            if still_sounding:
                mask[torch.tensor(sorted(still_sounding), device=device, dtype=torch.long)] = False
        if not bool(mask.any()):
            return None
        return mask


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
    ) -> None:
        self.cfg = cfg
        self.vocab = vocab
        # 按词表形态选状态机：有 Shift 就是 TSD，有 Bar/Position 就是 REMI
        machine_cls = TSDStateMachine if "shift" in vocab.token_types else REMIStateMachine
        self.constraint = machine_cls(
            vocab,
            steps_per_beat,
            enabled=cfg.constrained if constrained is None else constrained,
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
    ) -> torch.Tensor:
        """logits: (B, V)；generated: (B, T) 已生成序列。返回 (B, V) 概率。

        ``allow`` 是额外的「类型掩码」（长度 V 的 bool）：骨架解码用它把某个槽位
        限制成只能是 Pitch 或只能是 Velocity。语法掩码与类型掩码取交集，
        因此采样器无法在「音高槽」里塞进 Bar/Position/EOS。
        """
        logits = logits.float()

        # 1) 语法约束：把非法 token 的概率压到 -inf
        mask = self.constraint.allowed_mask(logits.device)
        if allow is not None:
            allow = allow.to(device=logits.device, dtype=torch.bool)
            mask = allow if mask is None else (mask & allow)
        if mask is not None:
            logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))

        # 2) 重复惩罚（CTRL 式）：只惩罚最近窗口内出现过的 token
        window = int(self.cfg.repetition_window)
        if self.cfg.repetition_penalty and self.cfg.repetition_penalty != 1.0 and window > 0:
            recent = generated[:, -window:]
            for row in range(logits.size(0)):
                ids = torch.unique(recent[row])
                ids = ids[ids < logits.size(1)]
                values = logits[row, ids]
                logits[row, ids] = torch.where(
                    values < 0,
                    values * self.cfg.repetition_penalty,
                    values / self.cfg.repetition_penalty,
                )

        # 3) 温度
        temperature = max(1e-5, float(self.cfg.temperature))
        logits = logits / temperature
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
        # 全部被 mask 掉时退化为均匀分布，避免 nan
        probs = torch.where(denom > 0, probs / denom, torch.full_like(probs, 1.0 / probs.size(-1)))
        return probs

    def sample(
        self,
        logits: torch.Tensor,
        generated: torch.Tensor,
        allow: Optional[torch.Tensor] = None,
    ) -> int:
        """采一个 token，并保证它落在 ``allow`` 与语法掩码的交集里。

        兜底逻辑是必要的：``probs`` 在「全部被 mask」时会退化成均匀分布，
        一旦均匀分布里抽到一个不允许的 token，整条骨架就被污染了（审计里正是
        这样得到 0 个音的）。这里宁可退化成贪心，也不越界。
        """
        probs = self.probs(logits, generated, allow=allow)
        token = int(torch.multinomial(probs, 1).item())
        if allow is None:
            return token
        allow = allow.to(device=probs.device, dtype=torch.bool)
        if token < allow.numel() and bool(allow[token]):
            return token
        constraint = self.constraint.allowed_mask(probs.device)
        if constraint is not None:
            allow = allow & constraint
        index = torch.nonzero(allow, as_tuple=False).flatten()
        if index.numel() == 0:
            return token
        return int(index[torch.argmax(logits[0, index])].item())
