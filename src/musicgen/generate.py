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
from .prompt_cut import (
    PromptCut,
    bars_for_seconds,
    cut_prompt,
)
from .sampling import Sampler
from .tokenizer import Vocab, build_tokenizer

__all__ = [
    "load_generator",
    "make_prompt",
    "generate_tokens",
    "tokens_to_piece",
    "generate_pieces",
    "cut_prompt",
    "bars_for_seconds",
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
        stop_at_bar_after: Optional[int] = None,
    ) -> List[int]:
        """只返回新生成的 token（不含 prompt），评估时与参考片段对齐用。

        ``first_token`` 强制第一个新 token（例如 ``Bar``）：prompt 是在小节线之前
        切断的，续写必须明确「进入下一小节」，否则同一个音在「完整流解码」里
        落在旧小节、在「片段解码」里却会被搬到下一小节，两种时间轴对不上。
        ``stop_at_bar_after`` 指定生成至少该数量的新 token 后，在模型输出下一个
        ``Bar`` 时优雅停机（不追加该空末尾 ``Bar``），避免把音符或小节截成一半。
        """
        tokens, prompt_len = self._generate(
            prompt=prompt,
            n_tokens=n_tokens,
            sampling=sampling,
            seed=seed,
            eos=eos,
            first_token=first_token,
            stop_at_bar_after=stop_at_bar_after,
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
        stop_at_bar_after: Optional[int] = None,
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

        max_new = min(n_tokens, max_len - len(prompt_tokens) - len(forced))
        self.last_run = {
            "prompt_input": int(prompt_input),
            "prompt_used": len(prompt_tokens),
            "prompt_dropped": max(0, prompt_content_len - (len(prompt_tokens) - 1)),
            "n_tokens": int(max_new),
            "forced_first": forced[0] if forced else None,
        }
        idx = torch.tensor([list(prompt_tokens) + forced], dtype=torch.long, device=device)
        if stop_at_bar_after is None:
            out = self.model.generate(
                idx,
                max_new_tokens=max_new,
                sampler=sampler,
                eos_id=self.vocab.eos_id if eos else None,
            )
            return out[0].tolist(), len(prompt_tokens)

        bar_ids = set(self.vocab.ids_of_type("bar"))
        stop_after = max(0, int(stop_at_bar_after))
        eos_id = self.vocab.eos_id if eos else None
        prompt_len = len(prompt_tokens)
        self.model.eval()
        past = None
        generated = idx
        with torch.no_grad():
            for _ in range(max_new):
                feed = generated[:, -1:] if past is not None else generated
                logits, _, past = self.model(feed, past_kv=past, use_cache=True)
                probs = sampler.probs(logits[:, -1, :], generated)
                next_token = torch.multinomial(probs, num_samples=1)
                tok_id = int(next_token[0, 0])
                if (generated.size(1) - prompt_len) >= stop_after and tok_id in bar_ids:
                    break
                sampler.observe(tok_id)
                generated = torch.cat([generated, next_token], dim=1)
                if eos_id is not None and tok_id == eos_id:
                    break
                if past[0][0].shape[-2] >= max_len:
                    break
        return generated[0].tolist(), prompt_len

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
