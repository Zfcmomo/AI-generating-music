"""训练循环：AMP + warmup-cosine + 梯度累积 + 早停 + 可续训。

针对本项目的两个现实约束：
- **2GB 显存**：默认 ``batch_size=12, grad_accum=2, seq_len=1024`` + AMP。
- **小数据**：每轮只有几十个 step，因此按 step 而不是 epoch 调度/评估；
  早停看「按 token 加权的验证集 NLL」，比看 train loss 更不容易自欺。
"""

from __future__ import annotations

import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .checkpoint import load_checkpoint_dict
from .config import Config
from .dataset import ProcessedData, build_dataloaders, cycle
from .model import build_model, count_parameters
from .tokenizer import build_tokenizer

__all__ = ["TrainState", "train", "evaluate_loss", "set_seed", "resolve_device", "load_checkpoint"]


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def lr_at(step: int, cfg: Config) -> float:
    """线性 warmup → 余弦退火到 ``min_lr``。"""
    warmup = max(1, cfg.train.warmup_steps)
    if step < warmup:
        return cfg.train.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, cfg.train.max_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.train.min_lr + (cfg.train.lr - cfg.train.min_lr) * cosine


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """weight decay 只作用于矩阵参数；norm/bias/embedding 不衰减。"""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "emb" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": cfg.train.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.train.lr, betas=(0.9, 0.95), eps=1e-8)


@dataclass
class TrainState:
    step: int = 0
    best_val: float = float("inf")
    best_step: int = 0
    evals_without_improvement: int = 0


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader,
    *,
    device: torch.device,
    amp: bool,
    max_batches: int = 0,
    label_smoothing: float = 0.0,
    weight_by_id: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """按 token 加权返回 NLL / perplexity，避免最后一个短 batch 拉偏平均。

    ``weight_by_id`` 与训练时的损失屏蔽保持一致，否则早停会在「另一套目标」上做决策。
    """
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    batches = 0
    use_amp = bool(amp and device.type == "cuda")
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        weights = weight_by_id[y] if weight_by_id is not None else None
        with torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext():
            _, loss, _ = model(
                x, targets=y, label_smoothing=label_smoothing, loss_weight=weights
            )
        tokens = int(weights.sum()) if weights is not None else y.numel()
        total_nll += float(loss) * tokens
        total_tokens += tokens
        batches += 1
        if max_batches and batches >= max_batches:
            break
    if was_training:
        model.train()
    nll = total_nll / max(1, total_tokens)
    return {"nll": nll, "perplexity": math.exp(min(20.0, nll)), "tokens": total_tokens}


def train(
    cfg: Config,
    *,
    resume: Optional[str | Path] = None,
    init_from: Optional[str | Path] = None,
    data: Optional[ProcessedData] = None,
    verbose: bool = True,
) -> Path:
    device = resolve_device(cfg.run.device)
    set_seed(cfg.run.seed, cfg.run.deterministic)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = data or ProcessedData.load(cfg.data.processed_dir)
    tokenizer = data.tokenizer()
    # 数据与当前配置必须来自同一套 tokenization，否则 token id 对不上，训练会静默学坏
    expected_cfg = {
        "steps_per_beat": cfg.data.steps_per_beat,
        "ppq": cfg.data.ppq,
        "use_velocity": cfg.tokenizer.use_velocity,
        "name": cfg.tokenizer.name,
        "use_tempo": cfg.tokenizer.use_tempo,
        "use_timesig": cfg.tokenizer.use_timesig,
    }
    for key, cfg_val in expected_cfg.items():
        if key in data.tokenizer_config and cfg_val != data.tokenizer_config[key]:
            raise ValueError(
                f"配置与已处理数据不匹配：{key}={cfg_val} vs {data.tokenizer_config[key]}。"
                "请重跑 scripts/prepare_data.py 或修正配置。"
            )

    loaders = build_dataloaders(cfg, data, transpose_aug=cfg.data.transpose_aug)
    if "train" not in loaders or "val" not in loaders:
        raise RuntimeError("缺少 train/val 划分，无法训练")

    model = build_model(len(tokenizer.vocab), cfg.model).to(device)
    optimizer = build_optimizer(model, cfg)
    use_amp = bool(cfg.train.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    train_loader = loaders["train"]

    out_dir = Path(cfg.run.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")
    (out_dir / "vocab.json").write_text(
        json.dumps(tokenizer.vocab.to_dict(), ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "tokenizer.json").write_text(
        json.dumps(tokenizer.config(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    metrics_path = out_dir / "metrics.jsonl"
    log_path = out_dir / "train.log"
    log_file = log_path.open("a", encoding="utf-8")

    state = TrainState()
    if init_from:
        # 只加载权重，重置优化器与训练步数：用于「预训练 → 微调」
        blob = load_checkpoint_dict(init_from, map_location=device)
        if "vocab" in blob and isinstance(blob["vocab"], dict) and "tokens" in blob["vocab"]:
            if list(blob["vocab"]["tokens"]) != list(tokenizer.vocab.tokens):
                raise ValueError(
                    f"init_from 词表不匹配：checkpoint vocab_size={len(blob['vocab']['tokens'])} "
                    f"vs current vocab_size={len(tokenizer.vocab.tokens)}"
                )
        missing, unexpected = model.load_state_dict(blob["model"], strict=False)
        if missing or unexpected:
            raise ValueError(f"init_from 权重不匹配: missing={missing[:3]} unexpected={unexpected[:3]}")
        if verbose:
            print(f"[init] 从 {init_from} 加载权重（step={blob.get('state', {}).get('step', '?')}）")
    if resume:
        blob = load_checkpoint_dict(resume, map_location=device)
        model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        state = TrainState(**blob.get("state", {}))
        if verbose:
            print(f"[resume] step={state.step} best_val={state.best_val:.4f}")

    n_params = count_parameters(model)
    header = (
        f"device={device} params={n_params / 1e6:.2f}M vocab={len(tokenizer.vocab)} "
        f"train_windows={len(train_loader.dataset)} val_windows={len(loaders['val'].dataset)} "
        f"steps={cfg.train.max_steps} bs={cfg.train.batch_size}x{cfg.train.grad_accum}"
    )
    if verbose:
        print(f"[train] {header}")
    log_file.write(f"[{time.strftime('%F %T')}] {header}\n")
    log_file.flush()

    def save_checkpoint(name: str) -> Path:
        path = ckpt_dir / name
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "state": vars(state),
                "config": cfg.to_dict(),
                "tokenizer": tokenizer.config(),
                "vocab": tokenizer.vocab.to_dict(),
            },
            path,
        )
        return path

    def log_record(record: Dict) -> None:
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 屏蔽 PAD 及按 token 类型指定的损失（例如预训练时跳过 MAESTRO 的 Duration）
    weight_by_id: Optional[torch.Tensor] = None
    mask_ids: List[int] = []
    if "<pad>" in tokenizer.vocab._index:
        mask_ids.append(tokenizer.vocab.pad_id)
    if cfg.train.mask_token_types:
        type_mask_ids: List[int] = []
        for token_type in cfg.train.mask_token_types:
            type_mask_ids.extend(tokenizer.vocab.ids_of_type(token_type))
        if not type_mask_ids:
            raise ValueError(f"mask_token_types={cfg.train.mask_token_types} 在词表里没有匹配的 token")
        mask_ids.extend(type_mask_ids)
        if verbose:
            print(f"[mask] 屏蔽 {len(set(type_mask_ids))} 个 token 的损失: {cfg.train.mask_token_types}")
    if mask_ids:
        weight_by_id = torch.ones(len(tokenizer.vocab), dtype=torch.float32, device=device)
        weight_by_id[torch.tensor(sorted(set(mask_ids)), device=device)] = 0.0

    model.train()
    batch_iter = cycle(train_loader)
    t0 = time.time()
    tokens_seen = 0
    running: List[float] = []
    optimizer.zero_grad(set_to_none=True)

    while state.step < cfg.train.max_steps:
        micro_loss = 0.0
        for _ in range(max(1, cfg.train.grad_accum)):
            x, y = next(batch_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext():
                weights = weight_by_id[y] if weight_by_id is not None else None
                _, loss, _ = model(
                    x, targets=y, label_smoothing=cfg.train.label_smoothing, loss_weight=weights
                )
                loss = loss / max(1, cfg.train.grad_accum)
            scaler.scale(loss).backward()
            micro_loss += float(loss)
            tokens_seen += y.numel()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        lr = lr_at(state.step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        state.step += 1
        running.append(micro_loss)
        if len(running) > 50:
            running.pop(0)

        if state.step % 20 == 0 or state.step == 1:
            elapsed = max(1e-6, time.time() - t0)
            mean_loss = float(np.mean(running))
            record = {
                "step": state.step,
                "loss": round(mean_loss, 4),
                "ppl": round(math.exp(min(20.0, mean_loss)), 2),
                "lr": round(lr, 7),
                "grad_norm": round(float(grad_norm), 3),
                "tokens": tokens_seen,
                "tokens_per_sec": int(tokens_seen / elapsed),
                "elapsed_sec": round(elapsed, 1),
            }
            if verbose:
                print(
                    f"step {state.step:5d} loss {record['loss']:.4f} ppl {record['ppl']:.1f} "
                    f"lr {lr:.2e} gn {record['grad_norm']:.2f} {record['tokens_per_sec']} tok/s"
                )
            log_record(record)

        if state.step % max(1, cfg.train.eval_every) == 0 or state.step == cfg.train.max_steps:
            metrics = evaluate_loss(
                model,
                loaders["val"],
                device=device,
                amp=cfg.train.amp,
                max_batches=cfg.train.eval_batches,
                label_smoothing=cfg.train.label_smoothing,
                weight_by_id=weight_by_id,
            )
            record = {"step": state.step, "split": "val", **{k: round(v, 5) for k, v in metrics.items()}}
            if verbose:
                print(f"  [val] step {state.step} nll {metrics['nll']:.4f} ppl {metrics['perplexity']:.2f}")
            log_record(record)
            if metrics["nll"] < state.best_val - 1e-4:
                state.best_val = metrics["nll"]
                state.best_step = state.step
                state.evals_without_improvement = 0
                save_checkpoint("best.pt")
            else:
                state.evals_without_improvement += 1
            log_file.write(
                f"[{time.strftime('%F %T')}] val step={state.step} nll={metrics['nll']:.5f} "
                f"ppl={metrics['perplexity']:.2f} best={state.best_val:.5f}@{state.best_step}\n"
            )
            log_file.flush()
            if state.evals_without_improvement >= cfg.train.patience and state.step < cfg.train.max_steps:
                if verbose:
                    print(f"[early-stop] {state.evals_without_improvement} 次评估无改善，停在 step {state.step}")
                break
            model.train()

        if state.step % max(1, cfg.train.save_every) == 0:
            save_checkpoint("last.pt")

    save_checkpoint("last.pt")
    summary = {
        "device": str(device),
        "params": n_params,
        "steps": state.step,
        "best_val_nll": state.best_val,
        "best_step": state.best_step,
        "train_windows": len(train_loader.dataset),
        "val_windows": len(loaders["val"].dataset),
        "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if device.type == "cuda" else 0,
        "elapsed_sec": round(time.time() - t0, 1),
        "tokens_seen": tokens_seen,
        "tokenizer": tokenizer.name,
        "vocab_size": len(tokenizer.vocab),
        "n_pieces": len(data.pieces),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log_file.write(json.dumps(summary, ensure_ascii=False) + "\n")
    log_file.close()
    if verbose:
        print(f"[done] best_val_nll={state.best_val:.4f} @ {state.best_step} -> {out_dir}")
    return out_dir


def load_checkpoint(path: str | Path, device: torch.device) -> Tuple[nn.Module, Config, Dict]:
    """加载 checkpoint，返回 (model, cfg, blob)。"""
    blob = load_checkpoint_dict(path, map_location=device)
    cfg = Config.from_dict(blob["config"])
    model = build_model(len(blob["vocab"]["tokens"]), cfg.model).to(device)
    model.load_state_dict(blob["model"])
    model.eval()
    return model, cfg, blob
