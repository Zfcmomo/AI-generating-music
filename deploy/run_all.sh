#!/usr/bin/env bash
# 在华为 ModelArts Notebook（GPU）上跑完整实验矩阵。
#
# 用法（在项目根目录）：
#   bash deploy/run_all.sh 2>&1 | tee deploy/run_all.log
#
# 设计原则：
#   1. 幂等：已存在的数据/结果会跳过或覆盖，重复执行安全。
#   2. 先 sanity 再烧钱：前 50 步 + 1 次验证若异常会立刻退出（set -e），
#      不会在坏环境上白跑两小时。
#   3. 产物集中：最后打一个 results_*.tar.gz，下载回本机即可写报告。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

STEPS="${STEPS:-1500}"
EVAL_EVERY="${EVAL_EVERY:-100}"
PATIENCE="${PATIENCE:-8}"
BATCH="${BATCH:-16}"

log() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

# ---------------------------------------------------------------- 0. 环境
log "0/5 环境自检"
python - <<'PY'
import sys, torch, numpy, yaml, matplotlib
print("python ", sys.version.split()[0])
print("torch  ", torch.__version__, "cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"gpu    {name}  {total:.1f} GB  capability={torch.cuda.get_device_capability(0)}")
else:
    raise SystemExit("没有可用 GPU：请在创建 Notebook 时选择 GPU 规格（T4/P100/V100）")
PY

# ---------------------------------------------------------------- 1. 数据
log "1/5 数据准备（已存在则跳过）"
if [ ! -f data/processed/manifest.json ]; then
  python scripts/prepare_data.py --config configs/remi_small.yaml
else
  echo "data/processed 已存在，跳过"
fi
if [ ! -f data/processed_tsd/manifest.json ]; then
  python scripts/prepare_data.py --config configs/tsd_small.yaml
else
  echo "data/processed_tsd 已存在，跳过"
fi

# ---------------------------------------------------------------- 2. sanity
log "2/5 环境 sanity：50 步 + 验证"
python scripts/train.py --config configs/remi_small.yaml \
  --override run.out_dir=runs/sanity train.max_steps=50 train.warmup_steps=10 \
  train.eval_every=25 train.save_every=50 train.patience=99
python - <<'PY'
import json, pathlib
rows = [json.loads(line) for line in pathlib.Path("runs/sanity/metrics.jsonl").read_text().splitlines() if line.strip()]
vals = [r for r in rows if r.get("split") == "val"]
if not vals:
    raise SystemExit("sanity 失败：没有产生验证记录")
print("sanity val:", vals[-1])
if not (vals[-1]["nll"] < 5.6):
    raise SystemExit(f"sanity 失败：val nll 异常 {vals[-1]['nll']}")
print("sanity 通过")
PY

# ---------------------------------------------------------------- 3. 矩阵
run_one() {  # name config seed
  local name=$1 cfg=$2 seed=$3
  if [ -f "runs/$name/run_summary.json" ]; then
    echo "runs/$name 已完成，跳过（删掉该目录可重跑）"
    return 0
  fi
  log "训练 $name (seed=$seed, steps=$STEPS)"
  python scripts/train.py --config "$cfg" \
    --override "run.out_dir=runs/$name" "run.seed=$seed" \
    "train.max_steps=$STEPS" "train.eval_every=$EVAL_EVERY" \
    "train.patience=$PATIENCE" "train.batch_size=$BATCH" train.save_every=300
}

log "3/5 训练矩阵"
run_one remi_1337 configs/remi_small.yaml 1337
run_one remi_1338 configs/remi_small.yaml 1338
run_one tsd_1337  configs/tsd_small.yaml  1337

# ---------------------------------------------------------------- 4. 评估
log "4/5 评估（每个 run 一份报告 + 采样温度消融）"
for name in remi_1337 remi_1338 tsd_1337; do
  python scripts/evaluate.py \
    --checkpoint "runs/$name/checkpoints/best.pt" \
    --out "reports/$name" --temperature 1.0
done
python scripts/evaluate.py --checkpoint runs/remi_1337/checkpoints/best.pt \
  --out reports/remi_1337_t09 --temperature 0.9
python scripts/evaluate.py --checkpoint runs/remi_1337/checkpoints/best.pt \
  --out reports/remi_1337_t11 --temperature 1.1

# ---------------------------------------------------------------- 5. 打包
log "5/5 打包结果"
STAMP="$(date +%Y%m%d_%H%M)"
tar czf "results_${STAMP}.tar.gz" \
  $(for d in runs/*/; do
      case "$d" in runs/sanity/) continue;; esac
      [ -f "$d/run_summary.json" ] || continue
      echo "${d}run_summary.json" "${d}metrics.jsonl" "${d}train.log" "${d}config.json" "${d}checkpoints/best.pt"
    done) \
  reports
ls -lh "results_${STAMP}.tar.gz"
echo
echo "下载 results_${STAMP}.tar.gz，然后停止 Notebook 实例（停止后不再计 GPU 费用）。"
