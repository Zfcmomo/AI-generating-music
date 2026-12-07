#!/usr/bin/env bash
# 在华为云 ModelArts（T4 GPU）上跑 206 词表单因素移调增广对照（course_aug0 vs course_aug6）。
#
# 对应 course-project-guide/05_tuning/README.md 的干净单因素设计：
#   固定 configs/remi_small.yaml（206 词表）、同一份 data/processed、相同种子、
#   max_steps=800、eval_every=100、patience=20（走完固定预算）、save_every=400，
#   只改变 data.transpose_aug（0 vs 6）。
#
# 用法（在项目根目录）：
#   bash deploy/run_aug_ablation.sh 2>&1 | tee deploy/run_aug_ablation.log
#   RUN_SECOND_SEED=1 bash deploy/run_aug_ablation.sh   # 额外补跑 seed=1338

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

STEPS="${STEPS:-800}"
EVAL_EVERY="${EVAL_EVERY:-100}"
PATIENCE="${PATIENCE:-20}"
SAVE_EVERY="${SAVE_EVERY:-400}"
BATCH="${BATCH:-16}"
RUN_SECOND_SEED="${RUN_SECOND_SEED:-0}"
INCLUDE_CKPT="${INCLUDE_CKPT:-0}"
FORCE="${FORCE:-0}"

log() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

# ---------------------------------------------------------------- 0. 环境
log "0/4 环境自检"
python - <<'PY'
import sys, torch, numpy, yaml, matplotlib
print("python ", sys.version.split()[0])
print("torch  ", torch.__version__, "cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"gpu    {name}  {total:.1f} GB")
else:
    raise SystemExit("没有可用 GPU：请在创建 Notebook 时选择 GPU 规格（建议 T4）")
PY

# ---------------------------------------------------------------- 1. 数据
log "1/4 检查 206 词表目标数据（data/processed）"
if [ ! -f data/processed/tokens.npz ]; then
  python scripts/prepare_data.py --config configs/remi_small.yaml
else
  echo "data/processed/tokens.npz 已存在，跳过重建"
fi

# ---------------------------------------------------------------- 2. 单因素训练
run_aug() {  # name seed aug
  local name=$1 seed=$2 aug=$3
  if [ "$FORCE" = "1" ] && [ -d "runs/$name" ]; then
    echo "FORCE=1：删除旧目录 runs/$name 并重跑"
    rm -rf "runs/$name"
  fi
  if [ -f "runs/$name/run_summary.json" ]; then
    python - "runs/$name/config.json" "$seed" "$STEPS" "$EVAL_EVERY" "$PATIENCE" "$BATCH" "$aug" <<'PY'
import json, pathlib, sys
cfg = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = {
    "seed": int(sys.argv[2]),
    "max_steps": int(sys.argv[3]),
    "eval_every": int(sys.argv[4]),
    "patience": int(sys.argv[5]),
    "batch_size": int(sys.argv[6]),
    "transpose_aug": int(sys.argv[7]),
}
actual = {
    "seed": int(cfg["run"]["seed"]),
    "max_steps": int(cfg["train"]["max_steps"]),
    "eval_every": int(cfg["train"]["eval_every"]),
    "patience": int(cfg["train"]["patience"]),
    "batch_size": int(cfg["train"]["batch_size"]),
    "transpose_aug": int(cfg["data"].get("transpose_aug", 0)),
}
if actual != expected:
    raise SystemExit(
        f"[x] 已有 {sys.argv[1]} 参数与当前请求不一致，拒绝混用！\n"
        f"    expected={expected}\n    actual  ={actual}\n"
        f"    请删除该目录或设置 FORCE=1 重跑。"
    )
PY
    echo "runs/$name 已存在且配置一致，跳过（设 FORCE=1 可重跑）"
    return 0
  fi
  log "训练 $name (seed=$seed, transpose_aug=$aug, steps=$STEPS)"
  python scripts/train.py --config configs/remi_small.yaml \
    --seed "$seed" --out "runs/$name" \
    --override \
      "train.max_steps=$STEPS" \
      "train.eval_every=$EVAL_EVERY" \
      "train.patience=$PATIENCE" \
      "train.save_every=$SAVE_EVERY" \
      "train.batch_size=$BATCH" \
      "data.transpose_aug=$aug"
}

RUN_NAMES=(course_aug0 course_aug6)
log "2/4 运行主种子（seed=1337）单因素对照"
run_aug course_aug0 1337 0
run_aug course_aug6 1337 6

if [ "$RUN_SECOND_SEED" = "1" ]; then
  log "2b/4 运行第二个种子（seed=1338）复核"
  run_aug course_aug0_s1338 1338 0
  run_aug course_aug6_s1338 1338 6
  RUN_NAMES+=(course_aug0_s1338 course_aug6_s1338)
fi

# ---------------------------------------------------------------- 3. 曲线与汇总
log "3/4 生成单跑曲线并打印对照表"
for name in "${RUN_NAMES[@]}"; do
  python scripts/plot_curves.py --run "runs/$name" --out "runs/$name/curves.png"
done

python - "${RUN_NAMES[@]}" <<'PY'
import json, pathlib, sys

names = sys.argv[1:]
print(f"{'run':<20} {'aug':>4} {'seed':>6} {'best_step':>9} {'best_val':>9}  step->val_nll")
print("-" * 92)
for name in names:
    d = pathlib.Path("runs") / name
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((d / "run_summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (d / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    vals = [(r["step"], r["nll"]) for r in rows if r.get("split") == "val"]
    val_str = " ".join(f"{s}:{v:.4f}" for s, v in vals)
    print(
        f"{name:<20} {cfg['data'].get('transpose_aug', 0):>4} {cfg['run']['seed']:>6} "
        f"{summary['best_step']:>9} {summary['best_val_nll']:>9.4f}  {val_str}"
    )
PY

# ---------------------------------------------------------------- 4. 打包
log "4/4 打包轻量结果"
STAMP="$(date +%Y%m%d_%H%M%S)"
ARCHIVE="aug_ablation_results_${STAMP}.tar.gz"
FILES=()
for name in "${RUN_NAMES[@]}"; do
  for f in config.json metrics.jsonl run_summary.json train.log curves.png; do
    [ -f "runs/$name/$f" ] && FILES+=("runs/$name/$f")
  done
  if [ "$INCLUDE_CKPT" = "1" ] && [ -f "runs/$name/checkpoints/best.pt" ]; then
    FILES+=("runs/$name/checkpoints/best.pt")
  fi
done

tar czf "$ARCHIVE" "${FILES[@]}"
ls -lh "$ARCHIVE"
echo
echo "下载 $ARCHIVE 回本机解压到仓库根目录，然后用："
echo "  python scripts/make_presentation_figures.py --aug-clean-dir runs"
echo "即可把干净 206 词表增广对照直接画进图 2。用完请停止 ModelArts 实例。"
