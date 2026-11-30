"""训练入口。

    python scripts/train.py --config configs/remi_small.yaml
    python scripts/train.py --config configs/remi_small.yaml --override train.lr=2e-4 train.max_steps=500
    python scripts/train.py --config configs/remi_small.yaml --resume runs/remi_small/checkpoints/last.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.config import load_config  # noqa: E402
from musicgen.train import train  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/remi_small.yaml")
    parser.add_argument("--resume", default=None, help="续训（含优化器与步数）")
    parser.add_argument("--init-from", default=None, help="只加载权重（预训练→微调）")
    parser.add_argument("--override", nargs="*", default=[], help="如 train.lr=2e-4")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default=None, help="覆盖 run.out_dir")
    args = parser.parse_args()

    cfg = load_config(args.config, args.override)
    if args.seed is not None:
        cfg.run.seed = args.seed
    if args.out:
        cfg.run.out_dir = args.out
    if cfg.model.max_seq_len < cfg.data.seq_len:
        raise SystemExit(
            f"model.max_seq_len={cfg.model.max_seq_len} 小于 data.seq_len={cfg.data.seq_len}"
        )
    out = train(cfg, resume=args.resume, init_from=args.init_from)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
