#!/usr/bin/env bash
# ModelArts T4 一体化附加实验脚本（断点续跑、零泄漏、单包回传）：
#   Stage 1 (~1.5 min): 补齐 64/10/18 切分 2x2 消融 -> 训练 scratch_t18_aug0 + 5 种子自由解码对比评测
#   Stage 2 (~6.5 min): 无损调性归一化 (POP909 + VGM-92 t18) -> pop909_pretrain_keynorm (4000 steps)
#                       -> ft_pop909_t18_keynorm 微调 -> 5 种子零泄漏 Prompt-Only 逆移调评测
#   Stage 3 (~3.5 min): 冻结主模型 ft_pop909_t18_aug6 的 5 种子全局温度 (0.8..1.2)
#                       + Token-Type 温度 (T_struct=0.85) + 优雅小节停机消融扫描
#   Stage 4 (<0.2 min): 绘曲线 + 汇总表 + 自动打包为 results_t4_extra_<timestamp>.tar.gz
#
# 用法（云端解压后的项目根目录）：
#   bash deploy/run_t4_extra.sh 2>&1 | tee deploy/run_t4_extra.log
#
# 可选环境变量（全部支持断点续跑）：
#   PRETRAIN_STEPS=4000           # Key-Norm POP909 预训练步数
#   FT_STEPS=600                  # Key-Norm VGM-92 微调最大步数
#   SCRATCH_STEPS=800             # scratch_t18_aug0 从零训练最大步数
#   EVAL_EVERY=25                 # 目标域密验证步距
#   FT_PATIENCE=10                # 微调早停耐心
#   SCRATCH_PATIENCE=12           # 从零早停耐心
#   BATCH=16                      # batch size
#   SEEDS="1337,2024,3407,42,777" # 5 随机种子
#   COMPARE_UNSHIFTED=1           # Stage 2 同步配对评测已打包的 ft_pop909_t18_aug6
#   SAVE_MIDIS=0                  # 设为 1 时额外保存评测 MIDI
#   FORCE=0                       # 设为 1 时清理旧产物并强制重跑

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

PRETRAIN_STEPS="${PRETRAIN_STEPS:-4000}"
FT_STEPS="${FT_STEPS:-600}"
SCRATCH_STEPS="${SCRATCH_STEPS:-800}"
EVAL_EVERY="${EVAL_EVERY:-25}"
FT_PATIENCE="${FT_PATIENCE:-10}"
SCRATCH_PATIENCE="${SCRATCH_PATIENCE:-12}"
BATCH="${BATCH:-16}"
SEEDS="${SEEDS:-1337,2024,3407,42,777}"
COMPARE_UNSHIFTED="${COMPARE_UNSHIFTED:-1}"
SAVE_MIDIS="${SAVE_MIDIS:-0}"
FORCE="${FORCE:-0}"

BUNDLED_FT_CKPT="runs/ft_pop909_t18_aug6/checkpoints/best.pt"
KEYNORM_PRETRAIN_CKPT="runs/pop909_pretrain_keynorm/checkpoints/best.pt"
KEYNORM_FT_CKPT="runs/ft_pop909_t18_keynorm/checkpoints/best.pt"
SCRATCH_AUG0_CKPT="runs/scratch_t18_aug0/checkpoints/best.pt"

NEW_RUNS=(
  scratch_t18_aug0
  pop909_pretrain_keynorm
  ft_pop909_t18_keynorm
)

START_TS="$(date +%s)"
log() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

# ---------------------------------------------------------------- Step 0: GPU、数据与预估耗时检查
log "Step 0/4 环境、GPU、数据自检与耗时预估"
echo "预计总耗时（NVIDIA T4）：约 11–12 分钟"
echo "  - Stage 1 (~1.5 min): scratch_t18_aug0 训练 + 5 种子自由解码对比评测"
echo "  - Stage 2 (~6.5 min): 无损调性归一化 + POP909 Key-Norm 预训练 + t18 微调 + 5 种子零泄漏评测"
echo "  - Stage 3 (~3.5 min): ft_pop909_t18_aug6 5 种子温度/Token-Type 温度/优雅停机扫描"
echo "  - Stage 4 (<0.2 min): 绘曲线与自动打包 results_t4_extra_<timestamp>.tar.gz"

python - <<'PY'
import sys, torch, numpy, yaml, matplotlib
print("python ", sys.version.split()[0])
print("torch  ", torch.__version__, "cuda:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("没有可用 GPU：请在 ModelArts 创建 Notebook 时选择 GPU 规格（建议 T4）")
name = torch.cuda.get_device_name(0)
total = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"gpu    {name}  {total:.1f} GB  capability={torch.cuda.get_device_capability(0)}")
PY

if [ ! -f data/processed_pop909/tokens.npz ]; then
  echo "[x] 缺少 data/processed_pop909/tokens.npz，请使用 python deploy/make_bundle.py --t4-extra 重新打包。"
  exit 1
fi

if [ ! -f data/processed_v5_test18/tokens.npz ]; then
  echo "[info] data/processed_v5_test18 不存在，自动从自带 92 首 MIDI 生成（64/10/18）..."
  python scripts/prepare_data.py --config configs/remi_small_test18.yaml
else
  echo "[ok] data/processed_v5_test18 已存在"
fi

if [ ! -f "$BUNDLED_FT_CKPT" ]; then
  echo "[x] 缺少打包主模型权重 $BUNDLED_FT_CKPT，请使用 python deploy/make_bundle.py --t4-extra 重新打包。"
  exit 1
else
  echo "[ok] 已检测到打包主模型权重: $BUNDLED_FT_CKPT"
fi

# ---------------------------------------------------------------- 通用断点续跑训练助手
run_train() {
  # 参数: name config init_from_or_empty [override1 override2 ...]
  local name=$1
  local cfg=$2
  local init_from=$3
  shift 3
  local overrides=("$@")
  local out_dir="runs/$name"

  if [ "$FORCE" = "1" ] && [ -d "$out_dir" ]; then
    echo "[force] 删除旧目录 $out_dir 并重跑"
    rm -rf "$out_dir"
  fi

  if [ -f "$out_dir/run_summary.json" ] && [ -f "$out_dir/checkpoints/best.pt" ]; then
    echo "[skip] $out_dir 已完成（设 FORCE=1 可强制重跑）"
    return 0
  fi

  local extra_args=()
  if [ -f "$out_dir/checkpoints/last.pt" ]; then
    echo "[resume] 检测到 $out_dir/checkpoints/last.pt，自动断点续训"
    extra_args+=(--resume "$out_dir/checkpoints/last.pt")
  elif [ -n "$init_from" ]; then
    extra_args+=(--init-from "$init_from")
  fi

  log "训练 $name (config=$cfg)"
  python scripts/train.py \
    --config "$cfg" \
    --out "$out_dir" \
    ${extra_args[@]+"${extra_args[@]}"} \
    ${overrides[@]+--override "${overrides[@]}"}
}

# ---------------------------------------------------------------- Stage 1: scratch_t18_aug0 + 5 种子对比评测
log "Stage 1/4 (~1.5 min) 训练 scratch_t18_aug0 + 5 种子自由解码对比评测"

run_train scratch_t18_aug0 configs/remi_small_test18.yaml "" \
  "data.processed_dir=data/processed_v5_test18" \
  "data.transpose_aug=0" \
  "train.max_steps=$SCRATCH_STEPS" \
  "train.eval_every=$EVAL_EVERY" \
  "train.patience=$SCRATCH_PATIENCE" \
  "train.save_every=400" \
  "train.batch_size=$BATCH"

STAGE1_OUT="reports/multiseed_v5_t18_extra"
if [ "$FORCE" = "1" ] && [ -d "$STAGE1_OUT" ]; then
  rm -rf "$STAGE1_OUT"
fi

if [ -f "$STAGE1_OUT/summary.json" ]; then
  echo "[skip] $STAGE1_OUT/summary.json 已存在（设 FORCE=1 可重跑）"
else
  STAGE1_SPECS=("scratch_t18_aug0=$SCRATCH_AUG0_CKPT")
  if [ -f "runs/scratch_t18_aug6/checkpoints/best.pt" ]; then
    STAGE1_SPECS+=("scratch_t18_aug6=runs/scratch_t18_aug6/checkpoints/best.pt")
  fi
  if [ -f "runs/ft_pop909_t18_aug0/checkpoints/best.pt" ]; then
    STAGE1_SPECS+=("ft_pop909_t18_aug0=runs/ft_pop909_t18_aug0/checkpoints/best.pt")
  fi
  if [ -f "$BUNDLED_FT_CKPT" ]; then
    STAGE1_SPECS+=("ft_pop909_t18_aug6=$BUNDLED_FT_CKPT")
  fi

  EVAL1_FLAGS=()
  if [ "$SAVE_MIDIS" = "1" ]; then
    EVAL1_FLAGS+=(--save-midis)
  fi

  log "Stage 1 评测：5 种子自由解码（models=${STAGE1_SPECS[*]}）"
  python scripts/eval_multiseed.py \
    --models "${STAGE1_SPECS[@]}" \
    --data data/processed_v5_test18 \
    --split test \
    --seeds "$SEEDS" \
    --reference-baseline scratch_t18_aug0 \
    ${EVAL1_FLAGS[@]+"${EVAL1_FLAGS[@]}"} \
    --out "$STAGE1_OUT"
fi

# ---------------------------------------------------------------- Stage 2: 无损调性归一化 + 预训练 + 微调 + 零泄漏评测
log "Stage 2/4 (~6.5 min) 无损调性归一化 -> POP909 Key-Norm 预训练 -> t18 微调 -> 5 种子零泄漏评测"

normalize_if_needed() {
  local in_dir=$1
  local out_dir=$2
  if [ "$FORCE" = "1" ] && [ -d "$out_dir" ]; then
    rm -rf "$out_dir"
  fi
  if [ -f "$out_dir/tokens.npz" ] && [ -f "$out_dir/key_shifts.json" ]; then
    echo "[skip] $out_dir 已存在（设 FORCE=1 可重建）"
  else
    python scripts/normalize_key_dataset.py --in-dir "$in_dir" --out-dir "$out_dir"
  fi
}

normalize_if_needed data/processed_pop909 data/processed_pop909_keynorm
normalize_if_needed data/processed_v5_test18 data/processed_v5_test18_keynorm

python - <<'PY'
import json
from pathlib import Path

for orig, kn in [
    (Path("data/processed_pop909"), Path("data/processed_pop909_keynorm")),
    (Path("data/processed_v5_test18"), Path("data/processed_v5_test18_keynorm")),
]:
    v1 = json.loads((orig / "vocab.json").read_text(encoding="utf-8"))["tokens"]
    v2 = json.loads((kn / "vocab.json").read_text(encoding="utf-8"))["tokens"]
    s1 = json.loads((orig / "splits.json").read_text(encoding="utf-8"))
    s2 = json.loads((kn / "splits.json").read_text(encoding="utf-8"))
    assert v1 == v2, f"vocab mismatch: {orig} vs {kn}"
    assert s1 == s2, f"splits mismatch: {orig} vs {kn}"
    ks = json.loads((kn / "key_shifts.json").read_text(encoding="utf-8"))["meta"]
    print(f"[ok] {kn}: vocab={len(v2)}, splits identical, shifted={ks['n_shifted']}/{ks['n_pieces']}, range_skip={ks['n_skipped_for_range']}")
PY

run_train pop909_pretrain_keynorm configs/remi_pop909_pretrain.yaml "" \
  "data.processed_dir=data/processed_pop909_keynorm" \
  "data.transpose_aug=0" \
  "train.max_steps=$PRETRAIN_STEPS" \
  "train.batch_size=$BATCH"

if [ ! -f "$KEYNORM_PRETRAIN_CKPT" ]; then
  echo "[x] 预训练产物 $KEYNORM_PRETRAIN_CKPT 不存在，无法继续微调"
  exit 1
fi

run_train ft_pop909_t18_keynorm configs/remi_ft_pop909_t18.yaml "$KEYNORM_PRETRAIN_CKPT" \
  "data.processed_dir=data/processed_v5_test18_keynorm" \
  "data.transpose_aug=0" \
  "train.max_steps=$FT_STEPS" \
  "train.eval_every=$EVAL_EVERY" \
  "train.patience=$FT_PATIENCE" \
  "train.batch_size=$BATCH"

STAGE2_OUT="reports/multiseed_v5_t18_keynorm"
if [ "$FORCE" = "1" ] && [ -d "$STAGE2_OUT" ]; then
  rm -rf "$STAGE2_OUT"
fi

if [ -f "$STAGE2_OUT/summary.json" ]; then
  echo "[skip] $STAGE2_OUT/summary.json 已存在（设 FORCE=1 可重跑）"
else
  EVAL2_FLAGS=()
  if [ "$COMPARE_UNSHIFTED" = "1" ] && [ -f "$BUNDLED_FT_CKPT" ]; then
    EVAL2_FLAGS+=(--compare-unshifted "ft_pop909_t18_aug6=$BUNDLED_FT_CKPT")
  fi
  if [ "$SAVE_MIDIS" = "1" ]; then
    EVAL2_FLAGS+=(--save-midis)
  fi

  log "Stage 2 评测：5 种子零泄漏 Prompt-Only Key-Norm 逆移调自由解码"
  python scripts/eval_keynorm_multiseed.py \
    --model "ft_pop909_t18_keynorm=$KEYNORM_FT_CKPT" \
    ${EVAL2_FLAGS[@]+"${EVAL2_FLAGS[@]}"} \
    --data data/processed_v5_test18 \
    --split test \
    --seeds "$SEEDS" \
    --out "$STAGE2_OUT"
fi

# ---------------------------------------------------------------- Stage 3: 5 种子解码温度与 Token-Type 温度扫描
log "Stage 3/4 (~3.5 min) 冻结主模型 5 种子温度 + Token-Type 温度 + 优雅停机扫描"

STAGE3_OUT="reports/v5_decoding_sweep_5seed"
if [ "$FORCE" = "1" ] && [ -d "$STAGE3_OUT" ]; then
  rm -rf "$STAGE3_OUT"
fi

if [ -f "$STAGE3_OUT/multiseed_decoding_sweep.json" ]; then
  echo "[skip] $STAGE3_OUT/multiseed_decoding_sweep.json 已存在（设 FORCE=1 可重跑）"
else
  python scripts/run_v5_decoding_sweep.py \
    --ckpt "$BUNDLED_FT_CKPT" \
    --data data/processed_v5_test18 \
    --split test \
    --seeds "$SEEDS" \
    --out "$STAGE3_OUT"
fi

# ---------------------------------------------------------------- Stage 4: 绘曲线 + 汇总 + 打包回传
log "Stage 4/4 训练曲线重绘、验证 NLL 汇总与单包回传"

for name in "${NEW_RUNS[@]}"; do
  if [ -f "runs/$name/metrics.jsonl" ]; then
    python scripts/plot_curves.py --run "runs/$name" --out "runs/$name/curves.png"
  fi
done

python - "${NEW_RUNS[@]}" <<'PY'
import json, pathlib, sys

names = sys.argv[1:]
print(f"{'run':<26} {'data':<30} {'aug':>3} {'steps':>5} {'best_step':>9} {'best_val':>9}")
print("-" * 88)
for name in names:
    d = pathlib.Path("runs") / name
    if not (d / "run_summary.json").exists():
        continue
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((d / "run_summary.json").read_text(encoding="utf-8"))
    print(
        f"{name:<26} {cfg['data']['processed_dir']:<30} "
        f"{cfg['data'].get('transpose_aug', 0):>3} {summary['steps']:>5} "
        f"{summary['best_step']:>9} {summary['best_val_nll']:>9.4f}"
    )
PY

STAMP="$(date +%Y%m%d_%H%M%S)"
ARCHIVE="results_t4_extra_${STAMP}.tar.gz"

FILES=()
for name in "${NEW_RUNS[@]}"; do
  d="runs/$name"
  if [ -d "$d" ]; then
    for f in config.json metrics.jsonl run_summary.json train.log curves.png vocab.json tokenizer.json; do
      [ -f "$d/$f" ] && FILES+=("$d/$f")
    done
    if [ -f "$d/checkpoints/best.pt" ]; then
      FILES+=("$d/checkpoints/best.pt")
    fi
  fi
done

for ks in \
  data/processed_pop909_keynorm/key_shifts.json \
  data/processed_v5_test18_keynorm/key_shifts.json
do
  [ -f "$ks" ] && FILES+=("$ks")
done

for rpt in \
  "$STAGE1_OUT" \
  "$STAGE2_OUT" \
  "$STAGE3_OUT"
do
  [ -d "$rpt" ] && FILES+=("$rpt")
done

if [ -f "deploy/run_t4_extra.log" ]; then
  FILES+=("deploy/run_t4_extra.log")
fi

if [ "${#FILES[@]}" -eq 0 ]; then
  echo "[x] 未找到可打包的实验产物"
  exit 1
fi

tar czf "$ARCHIVE" \
  --exclude='*/checkpoints/last.pt' \
  --exclude='*/checkpoints/step_*.pt' \
  "${FILES[@]}"

END_TS="$(date +%s)"
ELAPSED=$((END_TS - START_TS))

echo
ls -lh "$ARCHIVE"
echo
echo "已完成 ModelArts T4 全部 3 项附加实验！总耗时：${ELAPSED}s"
echo "下载后在本机仓库根目录解压："
echo "  tar -xzf $ARCHIVE"
echo "若需在 ModelArts 中复制到导出目录："
echo "  cp \"$ROOT/$ARCHIVE\" /home/ma-user/work/"
echo "下载完成后请立即停止 ModelArts Notebook 实例以避免继续计费。"
