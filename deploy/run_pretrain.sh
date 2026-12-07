#!/usr/bin/env bash
# MAESTRO 预训练 → 92 首微调，并与「从零训练同样预算」做对照。
#
# 用法（云端项目根目录）：
#   bash deploy/run_pretrain.sh 2>&1 | tee run_pretrain.log
#
# 设计约束（这是**一次实验**，不是调参）：
#   - 模型、解码、评估全部沿用上一轮的配置，只改「数据」这一个变量；
#   - 预训练 1 个配置、微调 1 个配置、对照 1 个配置，不做超参搜索；
#   - 判定标准事先写死（见 docs/RESULTS.md「预训练回合」）。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

FT_STEPS="${FT_STEPS:-800}"
PRETRAIN_STEPS="${PRETRAIN_STEPS:-6000}"

log() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

log "0/5 环境"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("没有 GPU")
print("gpu", torch.cuda.get_device_name(0))
PY

log "1/5 预训练（MAESTRO，屏蔽 Duration 损失，$PRETRAIN_STEPS 步）"
python scripts/train.py --config configs/remi_maestro_pretrain.yaml \
  --override "train.max_steps=$PRETRAIN_STEPS"

log "2/5 微调（92 首，从预训练权重初始化，$FT_STEPS 步）"
python scripts/train.py --config configs/remi_small.yaml \
  --init-from runs/maestro_pretrain/checkpoints/best.pt \
  --override run.out_dir=runs/ft_maestro \
  "train.max_steps=$FT_STEPS" train.eval_every=100 train.patience=6

log "3/5 对照（92 首，从零训练同样预算）"
python scripts/train.py --config configs/remi_small.yaml \
  --override run.out_dir=runs/scratch_92 \
  "train.max_steps=$FT_STEPS" train.eval_every=100 train.patience=6

log "4/5 评估（同一套指标 + 3 个基线）"
python scripts/evaluate.py --checkpoint runs/ft_maestro/checkpoints/best.pt --out reports/ft_maestro
python scripts/evaluate.py --checkpoint runs/scratch_92/checkpoints/best.pt --out reports/scratch_92

log "5/5 盲听测试 + 打包"
python scripts/make_listening_test.py --reports reports --out reports/listening_test \
  --model-report ft_maestro --random-report ft_maestro
STAMP="$(date +%Y%m%d_%H%M)"
tar czf "results_pretrain_${STAMP}.tar.gz" --exclude=checkpoints runs reports
ls -lh "results_pretrain_${STAMP}.tar.gz"
echo "下载 ${STAMP} 的包，然后停止实例。"
