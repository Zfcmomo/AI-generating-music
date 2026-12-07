"""Decoder-only 语言模型，用于 MIDI token 流的自回归建模。

结构选择及理由（详见 docs/REFACTOR_PLAN.md）：

- **Pre-Norm + RMSNorm**：小模型 + 小数据下比 Post-Norm 更稳，不需要 warmup 也能收敛，
  配合 warmup 后基本不会出现 loss spike。
- **RoPE**：相对位置编码，让模型能外推到训练时没见过的长度；对音乐尤其重要，
  因为「第 n 拍上的动机重复」是相对距离关系，而不是绝对位置关系。
- **SwiGLU**：同等参数量下优于 GELU-MLP（PaLM/Llama 系列的经验），代价只是多一个投影。
- **权重共享**：输入 embedding 与输出投影共享，238 类词表下能省 4.5 万参数，
  更重要的是减少了小数据上的过拟合入口。
- **无 padding mask**：训练样本按整窗切、丢掉最后一个不满窗的 batch，因此不需要 attention mask，
  直接把 ``is_causal=True`` 交给 ``F.scaled_dot_product_attention``（fused kernel，快且省显存）。

``arch="ssm"`` 是 Mamba 风格的消融分支，见 ``ssm.py``。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

__all__ = [
    "RMSNorm",
    "RotaryEmbedding",
    "CausalSelfAttention",
    "SwiGLU",
    "TransformerBlock",
    "TransformerLM",
    "build_model",
    "count_parameters",
]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype)) * self.weight


class RotaryEmbedding(nn.Module):
    """RoPE：把 q/k 的成对维度按位置旋转。缓存 cos/sin 到 ``max_seq_len``。"""

    def __init__(self, dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("RoPE 需要偶数 head_dim")
        self.dim = dim
        self.theta = theta
        freqs = self._frequencies(max_seq_len)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def _frequencies(self, length: int, device: Optional[torch.device] = None) -> torch.Tensor:
        channels = torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
        inv_freq = 1.0 / (self.theta ** (channels / self.dim))
        positions = torch.arange(length, device=device, dtype=torch.float32)
        return torch.outer(positions, inv_freq)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, offset: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        end = offset + q.shape[-2]
        if end > self.cos_cached.size(0) or self.cos_cached.device != q.device:
            freqs = self._frequencies(max(end, self.cos_cached.size(0)), q.device)
            self.cos_cached = freqs.cos()
            self.sin_cached = freqs.sin()
        cos = self.cos_cached[offset:end].to(q.dtype)  # (t, d/2)
        sin = self.sin_cached[offset:end].to(q.dtype)
        cos = torch.cat([cos, cos], dim=-1)[None, None]  # (1,1,t,d)
        sin = torch.cat([sin, sin], dim=-1)[None, None]
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.rope = RotaryEmbedding(self.head_dim, cfg.max_seq_len, cfg.rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=2)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        offset = 0 if past is None else past[0].shape[-2]
        q, k = self.rope(q, k, offset=offset)

        attn_mask = None
        if past is not None:
            k = torch.cat([past[0], k], dim=-2)
            v = torch.cat([past[1], v], dim=-2)
            if t > 1:
                keys = torch.arange(offset + t, device=x.device)
                queries = keys[offset:]
                attn_mask = keys[None, :] <= queries[:, None]
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=past is None and t > 1,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(out), (k, v)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        hidden = cfg.d_ff or _default_ff(cfg.d_model)
        self.gate = nn.Linear(cfg.d_model, hidden, bias=cfg.bias)
        self.up = nn.Linear(cfg.d_model, hidden, bias=cfg.bias)
        self.down = nn.Linear(hidden, cfg.d_model, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def _default_ff(d_model: int, multiple_of: int = 64) -> int:
    hidden = int(8 * d_model / 3)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)

    def forward(
        self, x: torch.Tensor, past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        attn_out, present = self.attn(self.norm1(x), past)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, present


class TransformerLM(nn.Module):
    """标准 GPT 式 decoder-only LM；``forward`` 同时支持训练与增量推理。"""

    def __init__(self, vocab_size: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # 残差分支缩放：层数越多，每个分支输出越小，训练初期更稳（GPT-2/Llama 做法）
        for name, param in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("down.weight"):
                with torch.no_grad():
                    param.mul_(1.0 / math.sqrt(2 * cfg.n_layers))
        self.grad_checkpoint = cfg.grad_checkpoint

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if not self.cfg.tie_embeddings:
                n -= self.lm_head.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        label_smoothing: float = 0.0,
        loss_weight: Optional[torch.Tensor] = None,
    ):
        b, t = idx.shape
        if past_kv is None and t > self.cfg.max_seq_len:
            raise ValueError(f"序列长度 {t} 超过 max_seq_len={self.cfg.max_seq_len}")
        x = self.drop(self.tok_emb(idx))
        present: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for i, block in enumerate(self.blocks):
            past = None if past_kv is None else past_kv[i]
            if self.grad_checkpoint and self.training and past is None:
                x, layer_present = torch.utils.checkpoint.checkpoint(
                    block, x, None, use_reentrant=False
                )
            else:
                x, layer_present = block(x, past)
            if use_cache:
                present.append(layer_present)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            if loss_weight is None:
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    targets.reshape(-1),
                    label_smoothing=label_smoothing,
                )
            else:
                # 逐位置加权：用于「预训练时不学 Duration」这类按 token 类型屏蔽损失的场景
                per_token = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    targets.reshape(-1),
                    label_smoothing=label_smoothing,
                    reduction="none",
                )
                weight = loss_weight.reshape(-1).to(per_token.dtype)
                loss = (per_token * weight).sum() / weight.sum().clamp_min(1e-6)
        return logits, loss, (present if use_cache else None)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        sampler,
        eos_id: Optional[int] = None,
        stop_tokens: Optional[set] = None,
    ) -> torch.Tensor:
        """增量解码：每步只喂入最后一个 token，KV cache 复用历史。

        ``sampler`` 需要提供 ``probs(logits, generated) -> torch.Tensor`` 接口，
        见 ``musicgen.sampling``。把采样策略与模型解耦，才能公平比较不同解码策略。
        """
        if idx.size(0) != 1 and (hasattr(sampler, "observe") or stop_tokens):
            raise ValueError("Stateful sampling and stop_tokens require a single sequence")
        self.eval()
        past: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        generated = idx
        for _ in range(max_new_tokens):
            if past is not None:
                feed = generated[:, -1:]
            else:
                feed = generated
            logits, _, past = self.forward(feed, past_kv=past, use_cache=True)
            next_logits = logits[:, -1, :]
            probs = sampler.probs(next_logits, generated)
            next_token = torch.multinomial(probs, num_samples=1)
            if hasattr(sampler, "observe"):
                sampler.observe(int(next_token[0, 0]))
            generated = torch.cat([generated, next_token], dim=1)
            if eos_id is not None and (next_token == eos_id).all():
                break
            if stop_tokens and int(next_token[0, 0]) in stop_tokens:
                break
            if past[0][0].shape[-2] >= self.cfg.max_seq_len:
                break
        return generated


def build_model(vocab_size: int, cfg: ModelConfig) -> nn.Module:
    if cfg.arch == "transformer":
        return TransformerLM(vocab_size, cfg)
    raise ValueError(
        f"未知 arch: {cfg.arch}。当前只实现 transformer；"
        "Mamba/SSM 在符号音乐上是 2024-2025 的探索方向、且对 torch/CUDA 版本敏感，"
        "本仓库不提供未经小数据验证的 SSM 分支（理由见 docs/REFACTOR_PLAN.md 第 4 节）"
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
