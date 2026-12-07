"""生成基线：random / unigram / order-1 Markov。

为什么必须有基线：92 首语料上，一个 2.7M 参数的 Transformer 完全可能不如
「按训练集 token 频率采样」。没有基线时，任何指标下降都无法判断是模型的问题还是任务太难。
三个基线都跑同一套语法约束与采样器，保证对比公平。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .config import SamplingConfig
from .sampling import Sampler
from .tokenizer import Vocab

__all__ = ["TokenModel", "RandomModel", "UnigramModel", "MarkovModel", "make_baseline"]


class TokenModel:
    """基线的统一接口：给上下文，返回下一个 token 的 logits。"""

    name = "base"
    needs_training = True

    def fit(self, sequences: Sequence[Sequence[int]]) -> "TokenModel":
        return self

    def logits(self, context: List[int], vocab_size: int, device: torch.device) -> torch.Tensor:
        raise NotImplementedError

    def generate(
        self,
        vocab: Vocab,
        *,
        n_tokens: int,
        sampling: SamplingConfig,
        device: torch.device,
        prompt: Optional[Sequence[int]] = None,
        seed: Optional[int] = None,
        steps_per_beat: int = 4,
    ) -> List[int]:
        if seed is not None:
            torch.manual_seed(seed)
        sampler = Sampler(sampling, vocab, steps_per_beat=steps_per_beat)
        sampler.reset()
        # prompt 可能是 numpy 数组，`prompt or []` 会报 ambiguous truth value
        prompt_tokens = [] if prompt is None else [int(t) for t in prompt]
        if prompt_tokens and prompt_tokens[0] == vocab.bos_id:
            generated = list(prompt_tokens)
        else:
            generated = [vocab.bos_id] + prompt_tokens
        for token in generated:
            sampler.constraint.observe(token)
        for _ in range(n_tokens):
            logits = self.logits(generated, len(vocab), device).unsqueeze(0)
            probs = sampler.probs(logits, torch.tensor([generated], device=device))
            next_token = int(torch.multinomial(probs, 1).item())
            generated.append(next_token)
            sampler.constraint.observe(next_token)
            if next_token == vocab.eos_id:
                break
        return generated


class RandomModel(TokenModel):
    name = "random"
    needs_training = False

    def logits(self, context: List[int], vocab_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(vocab_size, device=device)


class UnigramModel(TokenModel):
    name = "unigram"

    def __init__(self) -> None:
        self.counts: Counter = Counter()

    def fit(self, sequences: Sequence[Sequence[int]]) -> "UnigramModel":
        for seq in sequences:
            self.counts.update(int(t) for t in seq)
        return self

    def logits(self, context: List[int], vocab_size: int, device: torch.device) -> torch.Tensor:
        logits = torch.full((vocab_size,), -12.0, device=device)
        for token, count in self.counts.items():
            if token < vocab_size:
                logits[token] = float(torch.log(torch.tensor(float(count))))
        return logits


class MarkovModel(TokenModel):
    """order-1 转移 + 回退到 unigram。稀疏但能捕捉「Pitch 后面不能跟 Bar」之外的局部搭配。"""

    name = "markov"

    def __init__(self, order: int = 1) -> None:
        self.order = order
        self.transitions: Dict[Tuple[int, ...], Counter] = defaultdict(Counter)
        self.unigram: Counter = Counter()

    def fit(self, sequences: Sequence[Sequence[int]]) -> "MarkovModel":
        for seq in sequences:
            ids = [int(t) for t in seq]
            self.unigram.update(ids)
            for i in range(len(ids) - 1):
                key = tuple(ids[max(0, i - self.order + 1) : i + 1])
                self.transitions[key][ids[i + 1]] += 1
        return self

    def logits(self, context: List[int], vocab_size: int, device: torch.device) -> torch.Tensor:
        logits = torch.full((vocab_size,), -12.0, device=device)
        counts = self.transitions.get(tuple(context[-self.order :]))
        if counts:
            total = sum(counts.values())
            for token, count in counts.items():
                if token < vocab_size:
                    # 加 1 平滑，避免未登录转移把概率压成 0
                    logits[token] = float(torch.log(torch.tensor((count + 1) / (total + vocab_size))))
        else:
            total = sum(self.unigram.values()) or 1
            for token, count in self.unigram.items():
                if token < vocab_size:
                    logits[token] = float(torch.log(torch.tensor(count / total)))
        return logits


def make_baseline(name: str) -> TokenModel:
    if name == "random":
        return RandomModel()
    if name == "unigram":
        return UnigramModel()
    if name == "markov":
        return MarkovModel(order=1)
    raise ValueError(f"未知基线: {name}，可选 random/unigram/markov")
