"""生成入口：加载 checkpoint → 采样 → 解码回 Piece / MIDI。

默认做「续写」（给定 test 集真值开头若干 token），而不是无条件生成：
  - 续写难度可控、可比较（同一个 prompt 上比不同模型/不同解码策略）；
  - 无条件生成只能看「像不像音乐」，很难判断是模型好还是采样参数好。

prompt 过长时保留**尾部**并重新加 BOS：RoPE 是相对的，位置整体平移不影响相对关系。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .checkpoint import load_checkpoint_dict
from .config import Config, SamplingConfig
from .dataset import ProcessedData
from .midi_io import Piece, TimeSignature
from .model import build_model
from .plan import (
    FORCE,
    PITCH,
    VELOCITY,
    PromptCut,
    RhythmPlan,
    bars_for_seconds,
    build_rhythm_plan,
    cut_prompt,
    extract_pattern,
)
from .sampling import Sampler
from .tokenizer import Vocab, build_tokenizer

__all__ = [
    "load_generator",
    "make_prompt",
    "generate_tokens",
    "tokens_to_piece",
    "generate_pieces",
    "build_rhythm_plan",
    "cut_prompt",
    "bars_for_seconds",
    "RhythmPlan",
    "PromptCut",
]


class Generator:
    def __init__(self, model: torch.nn.Module, cfg: Config, tokenizer) -> None:
        self.model = model
        self.cfg = cfg
        self.tokenizer = tokenizer
        # 上一次生成的真实情况（prompt 是否被裁、用了多少 token），写 manifest 时要用
        self.last_run: Dict[str, int] = {}

    @property
    def vocab(self) -> Vocab:
        return self.tokenizer.vocab

    def generate(
        self,
        *,
        prompt: Optional[Sequence[int]] = None,
        n_tokens: Optional[int] = None,
        sampling: Optional[SamplingConfig] = None,
        seed: Optional[int] = None,
        eos: bool = True,
    ) -> List[int]:
        tokens, _ = self._generate(
            prompt=prompt, n_tokens=n_tokens, sampling=sampling, seed=seed, eos=eos
        )
        return tokens

    def generate_continuation(
        self,
        *,
        prompt: Optional[Sequence[int]] = None,
        n_tokens: Optional[int] = None,
        sampling: Optional[SamplingConfig] = None,
        seed: Optional[int] = None,
        eos: bool = True,
        first_token: Optional[int] = None,
    ) -> List[int]:
        """只返回新生成的 token（不含 prompt），评估时与参考片段对齐用。

        ``first_token`` 强制第一个新 token（例如 ``Bar``）：prompt 是在小节线之前
        切断的，续写必须明确「进入下一小节」，否则同一个音在「完整流解码」里
        落在旧小节、在「片段解码」里却会被搬到下一小节，两种时间轴对不上。
        """
        tokens, prompt_len = self._generate(
            prompt=prompt,
            n_tokens=n_tokens,
            sampling=sampling,
            seed=seed,
            eos=eos,
            first_token=first_token,
        )
        return tokens[prompt_len:]

    def _generate(
        self,
        *,
        prompt: Optional[Sequence[int]],
        n_tokens: Optional[int],
        sampling: Optional[SamplingConfig],
        seed: Optional[int],
        eos: bool = True,
        first_token: Optional[int] = None,
    ) -> Tuple[List[int], int]:
        sampling = sampling or self.cfg.sampling
        if seed is not None:
            torch.manual_seed(int(seed))
        max_len = self.cfg.model.max_seq_len
        n_tokens = int(n_tokens or sampling.max_new_tokens)
        prompt_input = 0 if prompt is None else len(prompt)
        prompt_content_len = 0 if prompt is None else sum(
            int(token) != self.vocab.bos_id for token in prompt
        )
        prompt_tokens = make_prompt(self.vocab, prompt, max_len - n_tokens - int(first_token is not None))
        device = next(self.model.parameters()).device
        sampler = Sampler(sampling, self.vocab, steps_per_beat=self.cfg.data.steps_per_beat)
        sampler.reset()
        for token in prompt_tokens:
            sampler.constraint.observe(token)

        forced: List[int] = []
        if first_token is not None:
            token = int(first_token)
            allowed = sampler.constraint.allowed_mask(device)
            if allowed is not None and not bool(allowed[token]):
                raise ValueError(
                    f"强制首 token {self.vocab.token(token)} 在状态 "
                    f"{sampler.constraint.state} 下非法"
                )
            forced.append(token)
            sampler.constraint.observe(token)

        self.last_run = {
            "prompt_input": int(prompt_input),
            "prompt_used": len(prompt_tokens),
            "prompt_dropped": max(0, prompt_content_len - (len(prompt_tokens) - 1)),
            "n_tokens": int(min(n_tokens, max_len - len(prompt_tokens) - len(forced))),
            "forced_first": forced[0] if forced else None,
        }
        idx = torch.tensor([list(prompt_tokens) + forced], dtype=torch.long, device=device)
        out = self.model.generate(
            idx,
            max_new_tokens=min(n_tokens, max_len - len(prompt_tokens) - len(forced)),
            sampler=sampler,
            eos_id=self.vocab.eos_id if eos else None,
        )
        return out[0].tolist(), len(prompt_tokens)

    def to_piece(
        self,
        tokens: Sequence[int],
        name: str = "generated",
        *,
        time_signature: Optional[tuple] = None,
        bpm: Optional[float] = None,
        start_bar: int = 0,
    ) -> Piece:
        """token → Piece。

        ``start_bar=-1`` 把续写片段放回**自己的**时间轴（第一小节 = 第 0 小节）：
        续写流的第一个 token 是 ``Bar``，它本来就代表「进入下一小节」。
        ``start_bar=prompt_bars-1`` 则把片段放到**整曲**时间轴上，可以直接与 prompt 拼接。
        """
        return self.tokenizer.decode(
            tokens,
            name=name,
            time_signature=time_signature,
            default_bpm=bpm if bpm else 120.0,
            start_bar=start_bar,
        )

    def continuation_piece(
        self,
        tokens: Sequence[int],
        *,
        prompt_bars: int,
        name: str = "continuation",
        time_signature: Optional[tuple] = None,
        bpm: Optional[float] = None,
    ) -> Piece:
        """续写 token → Piece，放在**整曲**时间轴上（第一小节 = 第 ``prompt_bars`` 小节）。

        前提是续写流以 ``Bar`` 开头（两种条件都由生成端保证）。这里强制检查：
        若续写其实还在 prompt 的最后一小节里，直接报错，而不是猜一个偏移把它
        「搬到」下一小节 —— 那会让模型的时间轴与听到的时间轴不一致。
        """
        lead = _leading_kind(self.vocab, tokens)
        if lead != "bar":
            raise ValueError(
                f"续写流以 {lead!r} 开头，而不是 Bar：它属于 prompt 的最后一小节，"
                "不能直接放到边界之后"
            )
        return self.tokenizer.decode(
            tokens,
            name=name,
            time_signature=time_signature,
            default_bpm=bpm if bpm else 120.0,
            start_bar=int(prompt_bars) - 1,
        )

    def full_piece(
        self,
        prompt: Sequence[int],
        generated: Sequence[int],
        *,
        name: str = "full",
        time_signature: Optional[tuple] = None,
        bpm: Optional[float] = None,
    ) -> Piece:
        """prompt + 续写 → 一条完整时间轴上的 Piece（验收用：必须与拼接逐音相等）。"""
        return self.tokenizer.decode(
            list(prompt) + list(generated),
            name=name,
            time_signature=time_signature,
            default_bpm=bpm if bpm else 120.0,
            start_bar=0,
        )

    def generate_with_plan(
        self,
        *,
        prompt: Optional[Sequence[int]] = None,
        plan: RhythmPlan,
        sampling: Optional[SamplingConfig] = None,
        seed: Optional[int] = None,
    ) -> List[int]:
        """按「节奏骨架」生成：Bar / Position / Dur 强制给定，只采样音高与力度。

        这一层替代了「模型自己决定小节线」的自由采样，所以它是本研究里唯一能
        直接断言「节奏按计划」的地方。三条硬约束，违反就抛错、绝不静默降级
        （审计里 18 段 MIDI 没有一段符合计划，正是静默降级的结果）：

        1. prompt 必须完整进上下文；装不下就报错，**不许裁 prompt**；
        2. 每个强制 token 必须被当前语法状态允许；
        3. 每个采样槽只能在同一类型的 token 里抽（音高槽抽不到 Bar / Position / EOS）。
        """
        return self._decode_plan(prompt=prompt, plan=plan, sampling=sampling, seed=seed)

    def _decode_plan(
        self,
        *,
        prompt: Optional[Sequence[int]],
        plan: RhythmPlan,
        sampling: Optional[SamplingConfig] = None,
        seed: Optional[int] = None,
        anchors: Optional[Dict[int, int]] = None,
        strength: float = 0.0,
    ) -> List[int]:
        sampling = sampling or self.cfg.sampling
        device = next(self.model.parameters()).device
        max_len = self.cfg.model.max_seq_len

        prompt_tokens = _as_prompt(self.vocab, prompt)
        if len(prompt_tokens) + len(plan) + 1 > max_len:
            raise ValueError(
                f"上下文装不下 (Context): prompt {len(prompt_tokens)} + 计划 {len(plan)} + 1 > "
                f"max_seq_len {max_len}；应当减少 output_bars，而不是裁掉 prompt"
            )
        if not plan.steps:
            raise ValueError("空计划：prompt 里没有可提取的节奏")

        if seed is not None:
            torch.manual_seed(int(seed))

        sampler = Sampler(
            sampling, self.vocab, steps_per_beat=self.cfg.data.steps_per_beat,
            time_signature=plan.time_signature,
        )
        sampler.reset()
        for token in prompt_tokens:
            sampler.constraint.observe(int(token))

        pitch_allow = _type_mask(self.vocab, "pitch", device)
        velocity_allow = _type_mask(self.vocab, "velocity", device)

        generated = list(prompt_tokens)
        model = self.model
        model.eval()
        steps = plan.steps
        remaining = 0
        pitch_slots = {}
        for index in range(len(steps) - 1, -1, -1):
            kind, value = steps[index]
            if kind == PITCH:
                pitch_slots[index] = remaining
                remaining += 1
            elif kind == FORCE and self.vocab.token_types[int(value)] in ("bar", "position"):
                remaining = 0

        anchor_pitches = {}
        if anchors and strength:
            pitch_ids = self.vocab.ids_of_type("pitch")
            pitch_values = torch.tensor(
                [int(self.vocab.token(tid).split("_")[1]) for tid in pitch_ids], device=device
            )
            anchor_pitches = {
                index: strength * (pitch_values - pitch).abs() for index, pitch in anchors.items()
            }
        with torch.no_grad():
            logits, _, past = model(
                torch.tensor([generated], dtype=torch.long, device=device),
                past_kv=None,
                use_cache=True,
            )
            for index, (kind, value) in enumerate(steps):
                if kind == FORCE:
                    token = int(value)
                    allowed = sampler.constraint.allowed_mask(device)
                    if allowed is not None and not bool(allowed[token]):
                        raise ValueError(
                            f"计划第 {index} 步要求 {self.vocab.token(token)}，"
                            f"但语法状态 {sampler.constraint.state} 不允许它"
                        )
                else:
                    allow = pitch_allow if kind == PITCH else velocity_allow
                    if allow is None:
                        raise ValueError(f"词表里没有 {kind} token，无法按骨架采样")
                    scores = logits[:, -1, :]
                    if index in anchor_pitches:
                        scores = scores.float().clone()
                        scores[:, pitch_ids] -= anchor_pitches[index]
                    token = sampler.sample(
                        scores,
                        torch.tensor([generated], dtype=torch.long, device=device),
                        allow=allow,
                        remaining_pitches=pitch_slots.get(index, 0),
                    )
                generated.append(token)
                sampler.constraint.observe(token)
                if index + 1 < len(steps):
                    logits, _, past = model(
                        torch.tensor([[token]], dtype=torch.long, device=device),
                        past_kv=past,
                        use_cache=True,
                    )
        self.last_run = {
            "prompt_input": 0 if prompt is None else len(prompt),
            "prompt_used": len(prompt_tokens),
            "prompt_dropped": 0,
            "plan_steps": len(plan),
            "plan_notes": len(plan.notes),
            "plan_bars": plan.bars,
        }
        return generated[len(prompt_tokens):]


def _as_prompt(vocab: Vocab, prompt: Optional[Sequence[int]]) -> List[int]:
    """prompt → 以 BOS 起头、**不裁剪**的 token 序列。"""
    if prompt is None or len(prompt) == 0:
        return [vocab.bos_id]
    tokens = [int(t) for t in prompt if int(t) != vocab.bos_id]
    return [vocab.bos_id] + tokens


def _leading_kind(vocab: Vocab, tokens: Sequence[int]) -> str:
    """续写流的第一个非 special token 的类型（用于检查「是否真的进了下一小节」）。"""
    for token in tokens:
        kind = vocab.token_types[int(token)]
        if kind == "special":
            continue
        return kind
    return "empty"


def _type_mask(vocab: Vocab, kind: str, device: torch.device) -> Optional[torch.Tensor]:
    """某一类 token（pitch / velocity）的 bool 掩码；词表里没有这类时返回 None。"""
    ids = vocab.ids_of_type(kind)
    if not ids:
        return None
    mask = torch.zeros(len(vocab), dtype=torch.bool, device=device)
    mask[torch.tensor(ids, device=device, dtype=torch.long)] = True
    return mask


def make_prompt(vocab: Vocab, prompt: Optional[Sequence[int]], budget: int) -> List[int]:
    """Fit the prompt into the context budget, including BOS and leading meter."""
    tokens = _as_prompt(vocab, prompt)
    if len(tokens) <= budget:
        return tokens

    header = []
    header_end = 1
    for token in tokens[1:]:
        if vocab.token_types[token] not in ("timesig", "tempo"):
            break
        header.append(token)
        header_end += 1
    header.sort(key=lambda token: vocab.token_types[token] != "timesig")
    content_budget = max(0, budget - 1)
    header = header[:content_budget]
    tail_budget = content_budget - len(header)
    tail = tokens[max(header_end, len(tokens) - tail_budget):]
    return [vocab.bos_id, *header, *tail]


def load_generator(checkpoint: str | Path, device: str | torch.device = "auto") -> Generator:
    if isinstance(device, str):
        device = torch.device("cuda" if torch.cuda.is_available() and device == "auto" else device)
    blob = load_checkpoint_dict(checkpoint, map_location=device)
    cfg = Config.from_dict(blob["config"])
    vocab = Vocab.from_dict(blob["vocab"])
    tokenizer = build_tokenizer(blob["tokenizer"], vocab=vocab)
    model = build_model(len(vocab), cfg.model).to(device)
    model.load_state_dict(blob["model"])
    model.eval()
    return Generator(model, cfg, tokenizer)


def tokens_to_piece(tokenizer, tokens: Sequence[int], name: str = "generated") -> Piece:
    return tokenizer.decode(tokens, name=name)


def generate_pieces(
    generator: Generator,
    *,
    prompts: Optional[List[Tuple[str, List[int]]]] = None,
    n_tokens: int = 768,
    sampling: Optional[SamplingConfig] = None,
    seed: int = 0,
    verbose: bool = False,
) -> List[Tuple[str, Piece, List[int]]]:
    """按给定 prompts 逐条续写，返回 (name, piece, tokens)。"""
    results = []
    for index, (name, prompt) in enumerate(prompts or [("unconditioned", [])]):
        tokens = generator.generate(
            prompt=prompt, n_tokens=n_tokens, sampling=sampling, seed=seed + index
        )
        piece = generator.to_piece(tokens, name=f"{name}_gen")
        results.append((name, piece, tokens))
        if verbose:
            print(f"  generated {name}: {len(tokens)} tokens, {len(piece.notes)} notes")
    return results
