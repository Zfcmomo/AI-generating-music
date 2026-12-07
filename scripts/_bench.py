import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from musicgen.config import load_config
from musicgen.dataset import ProcessedData, build_dataloaders
from musicgen.model import build_model
from musicgen.train import build_optimizer, set_seed

device = torch.device("cuda")
for batch, accum, seq in [(8, 2, 1024), (16, 1, 1024), (24, 1, 1024), (16, 1, 512)]:
    cfg = load_config("configs/remi_small.yaml")
    cfg.train.batch_size = batch
    cfg.data.seq_len = seq
    cfg.model.max_seq_len = max(1024, seq)
    set_seed(0)
    data = ProcessedData.load(cfg.data.processed_dir)
    loaders = build_dataloaders(cfg, data)
    model = build_model(len(data.vocab), cfg.model).to(device)
    model.train()
    opt = build_optimizer(model, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    it = iter(loaders["train"])
    torch.cuda.reset_peak_memory_stats()
    tokens = 0
    t0 = time.time()
    steps = 12
    for _ in range(steps):
        x, y = next(it)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            _, loss, _ = model(x, targets=y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        tokens += y.numel()
    dt = time.time() - t0
    print(
        f"batch={batch} seq={seq}: {tokens / dt:6.0f} tok/s  "
        f"peak={torch.cuda.max_memory_allocated() / 1e9:.2f}GB  "
        f"{dt / steps * 1000:.0f}ms/step"
    )
