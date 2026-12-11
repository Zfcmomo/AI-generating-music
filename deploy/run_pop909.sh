#!/usr/bin/env bash
# 在华为云 ModelArts（T4 GPU）上运行 v5 完整实验矩阵：
#   POP909 全事件监督预训练 → VGM-92 双切分（74/9/9 与 64/10/18）微调与从零对照
#   → 5 种子纯自由解码评测 + 接缝连续性审计 + 单模型评估 + 曲线重绘 + 打包回传。
#
# 用法（云端项目根目录）：
#   bash deploy/run_pop909.sh 2>&1 | tee deploy/run_pop909.log
#
# 常用环境变量（全部支持断点续跑）：
#   PRETRAIN_STEPS=4000          # POP909 预训练总步数
#   FT_STEPS=600                 # VGM-92 微调最大步数
#   SCRATCH_STEPS=800            # VGM-92 从零训练最大步数
#   EVAL_EVERY=25                # 目标域密验证间隔
#   FT_PATIENCE=10               # 微调早停耐心
#   SCRATCH_PATIENCE=12          # 从零早停耐心
#   BATCH=16                     # batch size
#   SEEDS="1337,2024,3407,42,777" # 多随机种子自由解码评测种子
#   SKIP_PRETRAIN=1              # 若已有 runs/pop909_pretrain/checkpoints/best.pt 则跳过预训练
#   SKIP_SINGLE_EVAL=0           # 设为 1 可跳过单模型 evaluate.py（仅跑 eval_multiseed.py）
#   FORCE=1                      # 强制删除旧输出并重跑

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
SKIP_PRETRAIN="${SKIP_PRETRAIN:-0}"
SKIP_SINGLE_EVAL="${SKIP_SINGLE_EVAL:-0}"
FORCE="${FORCE:-0}"

PRETRAIN_CKPT="runs/pop909_pretrain/checkpoints/best.pt"

ALL_V5_RUNS=(
  pop909_pretrain
  ft_pop909_lr1e4_aug0
  ft_pop909_lr1e4_aug6
  scratch_92_v5_aug0
  scratch_92_v5_aug6
  ft_pop909_t18_aug6
  scratch_t18_aug6
)

log() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

# ---------------------------------------------------------------- Step 0: 环境与数据自检
log "Step 0/5 环境、GPU 与数据自检"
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
  echo "[x] 缺少 data/processed_pop909/tokens.npz，请先使用 python deploy/make_bundle.py --pop909 打包上传。"
  exit 1
fi

if [ ! -f data/processed/tokens.npz ]; then
  echo "[info] data/processed 不存在，自动从自带 92 首 MIDI 生成（74/9/9）..."
  python scripts/prepare_data.py --config configs/remi_small.yaml
else
  echo "[ok] data/processed 已存在"
fi

if [ ! -f data/processed_v5_test18/tokens.npz ]; then
  echo "[info] data/processed_v5_test18 不存在，自动从自带 92 首 MIDI 生成（64/10/18）..."
  python scripts/prepare_data.py --config configs/remi_small_test18.yaml
else
  echo "[ok] data/processed_v5_test18 已存在"
fi

python - <<'PY'
import json
from pathlib import Path

for label, d in [
    ("POP909", Path("data/processed_pop909")),
    ("VGM-92 (74/9/9)", Path("data/processed")),
    ("VGM-92 (64/10/18)", Path("data/processed_v5_test18")),
]:
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    splits = json.loads((d / "splits.json").read_text(encoding="utf-8"))
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    counts = {k: len(v) for k, v in splits.items()}
    print(f"[data] {label:<18} pieces={manifest.get('n_pieces')} vocab={len(vocab['tokens'])} splits={counts}")

v_pop = json.loads(Path("data/processed_pop909/vocab.json").read_text(encoding="utf-8"))["tokens"]
v_vgm = json.loads(Path("data/processed/vocab.json").read_text(encoding="utf-8"))["tokens"]
v_t18 = json.loads(Path("data/processed_v5_test18/vocab.json").read_text(encoding="utf-8"))["tokens"]
if not (v_pop == v_vgm == v_t18):
    raise SystemExit(
        f"[x] 词表不一致！pop909={len(v_pop)}, processed={len(v_vgm)}, test18={len(v_t18)}"
    )
print(f"[ok] 三份语料词表完全一致（{len(v_pop)} tokens）")
PY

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

# ---------------------------------------------------------------- Step 1: POP909 预训练
log "Step 1/5 POP909 全事件监督预训练 (max_steps=$PRETRAIN_STEPS)"
if [ "$SKIP_PRETRAIN" = "1" ] && [ -f "$PRETRAIN_CKPT" ]; then
  echo "[skip] SKIP_PRETRAIN=1 且 $PRETRAIN_CKPT 已存在，跳过预训练"
else
  run_train pop909_pretrain configs/remi_pop909_pretrain.yaml "" \
    "train.max_steps=$PRETRAIN_STEPS" \
    "train.batch_size=$BATCH"
fi

if [ ! -f "$PRETRAIN_CKPT" ]; then
  echo "[x] 预训练产物 $PRETRAIN_CKPT 不存在，无法继续微调"
  exit 1
fi

# ---------------------------------------------------------------- Step 2: 74/9/9 主切分四组对照
log "Step 2/5 74/9/9 主切分四组训练对照（同 206 词表，每 $EVAL_EVERY 步密验证）"

run_train ft_pop909_lr1e4_aug0 configs/remi_ft_pop909.yaml "$PRETRAIN_CKPT" \
  "data.processed_dir=data/processed" \
  "data.transpose_aug=0" \
  "train.max_steps=$FT_STEPS" \
  "train.eval_every=$EVAL_EVERY" \
  "train.patience=$FT_PATIENCE" \
  "train.batch_size=$BATCH"

run_train ft_pop909_lr1e4_aug6 configs/remi_ft_pop909.yaml "$PRETRAIN_CKPT" \
  "data.processed_dir=data/processed" \
  "data.transpose_aug=6" \
  "train.max_steps=$FT_STEPS" \
  "train.eval_every=$EVAL_EVERY" \
  "train.patience=$FT_PATIENCE" \
  "train.batch_size=$BATCH"

run_train scratch_92_v5_aug0 configs/remi_small.yaml "" \
  "data.processed_dir=data/processed" \
  "data.transpose_aug=0" \
  "train.max_steps=$SCRATCH_STEPS" \
  "train.eval_every=$EVAL_EVERY" \
  "train.patience=$SCRATCH_PATIENCE" \
  "train.save_every=400" \
  "train.batch_size=$BATCH"

run_train scratch_92_v5_aug6 configs/remi_small.yaml "" \
  "data.processed_dir=data/processed" \
  "data.transpose_aug=6" \
  "train.max_steps=$SCRATCH_STEPS" \
  "train.eval_every=$EVAL_EVERY" \
  "train.patience=$SCRATCH_PATIENCE" \
  "train.save_every=400" \
  "train.batch_size=$BATCH"

# ---------------------------------------------------------------- Step 3: 64/10/18 扩大测试集两组对照
log "Step 3/5 64/10/18 扩大测试集切分两组训练对照（独立测试集扩大 2 倍）"

run_train ft_pop909_t18_aug6 configs/remi_ft_pop909.yaml "$PRETRAIN_CKPT" \
  "data.processed_dir=data/processed_v5_test18" \
  "data.transpose_aug=6" \
  "train.max_steps=$FT_STEPS" \
  "train.eval_every=$EVAL_EVERY" \
  "train.patience=$FT_PATIENCE" \
  "train.batch_size=$BATCH"

run_train scratch_t18_aug6 configs/remi_small_test18.yaml "" \
  "data.processed_dir=data/processed_v5_test18" \
  "data.transpose_aug=6" \
  "train.max_steps=$SCRATCH_STEPS" \
  "train.eval_every=$EVAL_EVERY" \
  "train.patience=$SCRATCH_PATIENCE" \
  "train.save_every=400" \
  "train.batch_size=$BATCH"

# ---------------------------------------------------------------- Step 4: 多随机种子评测 + 单模型评估 + 曲线重绘
log "Step 4/5 多随机种子纯自由解码评测、接缝连续性审计与曲线重绘"

run_multiseed() {
  # 参数: data_dir out_dir spec1 [spec2 ...]
  local data_dir=$1
  local out_dir=$2
  shift 2
  python scripts/eval_multiseed.py \
    --models "$@" \
    --data "$data_dir" \
    --seeds "$SEEDS" \
    --save-midis \
    --out "$out_dir"
}

# 4a. 74/9/9 主切分 5 种子评测（若存在 ft_maestro 则自动加入作为内部对照标尺）
SPECS_74=(
  "scratch_aug0=runs/scratch_92_v5_aug0/checkpoints/best.pt"
  "scratch_aug6=runs/scratch_92_v5_aug6/checkpoints/best.pt"
  "ft_pop909_aug0=runs/ft_pop909_lr1e4_aug0/checkpoints/best.pt"
  "ft_pop909_aug6=runs/ft_pop909_lr1e4_aug6/checkpoints/best.pt"
)
if [ -f runs/ft_maestro/checkpoints/best.pt ]; then
  echo "[info] 检测到 runs/ft_maestro/checkpoints/best.pt，加入 74/9/9 内部对照标尺"
  SPECS_74+=("ft_maestro=runs/ft_maestro/checkpoints/best.pt")
fi
run_multiseed data/processed reports/multiseed_v5_74 "${SPECS_74[@]}"

# 4b. 64/10/18 扩大测试集 5 种子评测
SPECS_T18=(
  "scratch_t18_aug6=runs/scratch_t18_aug6/checkpoints/best.pt"
  "ft_pop909_t18_aug6=runs/ft_pop909_t18_aug6/checkpoints/best.pt"
)
run_multiseed data/processed_v5_test18 reports/multiseed_v5_test18 "${SPECS_T18[@]}"

# 4c. 接缝连续性审计
log "Step 4c 接缝连续性审计"
python scripts/eval_multiseed.py --audit-continuity \
  --data data/processed --out reports/continuity_audit

# 4d. 单模型标准评估（scripts/evaluate.py）
if [ "$SKIP_SINGLE_EVAL" != "1" ]; then
  log "Step 4d 单模型标准评估（scripts/evaluate.py）"
  eval_one() { # name data_dir
    local name=$1 data_dir=$2
    if [ "$FORCE" != "1" ] && [ -f "reports/$name/report.json" ]; then
      echo "[skip] reports/$name/report.json 已存在"
      return 0
    fi
    python scripts/evaluate.py \
      --checkpoint "runs/$name/checkpoints/best.pt" \
      --data "$data_dir" \
      --out "reports/$name"
  }
  eval_one ft_pop909_lr1e4_aug0 data/processed
  eval_one ft_pop909_lr1e4_aug6 data/processed
  eval_one scratch_92_v5_aug0   data/processed
  eval_one scratch_92_v5_aug6   data/processed
  eval_one ft_pop909_t18_aug6   data/processed_v5_test18
  eval_one scratch_t18_aug6     data/processed_v5_test18
fi

# 4e. 训练曲线重绘 + 终端汇总表
log "Step 4e 训练曲线重绘与验证 NLL 汇总"
for name in "${ALL_V5_RUNS[@]}"; do
  if [ -f "runs/$name/metrics.jsonl" ]; then
    python scripts/plot_curves.py --run "runs/$name" --out "runs/$name/curves.png"
  fi
done

python - "${ALL_V5_RUNS[@]}" <<'PY'
import json, pathlib, sys

names = sys.argv[1:]
print(f"{'run':<24} {'data':<24} {'aug':>3} {'steps':>5} {'best_step':>9} {'best_val':>9}")
print("-" * 82)
for name in names:
    d = pathlib.Path("runs") / name
    if not (d / "run_summary.json").exists():
        continue
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((d / "run_summary.json").read_text(encoding="utf-8"))
    print(
        f"{name:<24} {cfg['data']['processed_dir']:<24} "
        f"{cfg['data'].get('transpose_aug', 0):>3} {summary['steps']:>5} "
        f"{summary['best_step']:>9} {summary['best_val_nll']:>9.4f}"
    )
PY

# ---------------------------------------------------------------- Step 5: 打包回传
log "Step 5/5 打包实验产物（含关键 best.pt，排除 last.pt 与 step_*.pt）"
STAMP="$(date +%Y%m%d_%H%M%S)"
ARCHIVE="results_pop909_${STAMP}.tar.gz"

FILES=()
# 收集全部 runs/*/ 的日志与曲线元数据
for d in runs/*/; do
  [ -d "$d" ] || continue
  for f in config.json metrics.jsonl run_summary.json train.log curves.png vocab.json tokenizer.json; do
    [ -f "${d}${f}" ] && FILES+=("${d}${f}")
  done
done

# 收集全部 v5 关键模型的 best.pt（严格排除 last.pt 和 step_*.pt 以控制体积）
for name in "${ALL_V5_RUNS[@]}"; do
  if [ -f "runs/$name/checkpoints/best.pt" ]; then
    FILES+=("runs/$name/checkpoints/best.pt")
  fi
done

# 收集全部评估报告
if [ -d reports ]; then
  FILES+=("reports")
fi

if [ "${#FILES[@]}" -eq 0 ]; then
  echo "[x] 未找到可打包的实验产物"
  exit 1
fi

tar czf "$ARCHIVE" \
  --exclude='*/checkpoints/last.pt' \
  --exclude='*/checkpoints/step_*.pt' \
  "${FILES[@]}"

ls -lh "$ARCHIVE"
echo
echo "已完成 v5 POP909 全套训练与评测！"
echo "请下载 $ARCHIVE 回本机解压到仓库根目录，然后立即停止 ModelArts Notebook 实例以避免继续计费。"
