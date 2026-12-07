# 云端跑实验：ModelArts Notebook + 本仓库

> 目标：用 2 小时 / 约 ¥30 跑完「3 个训练 run + 5 份评估报告」，把结果打成一个 tar.gz 下载回本机。
> 本机 MX450 也能跑，但 3 个 run 要 5 小时以上；云端主要是买时间，不改变模型上限。

---

## 0. 先说结论：选哪个规格

| 规格 | 价格 | 适合 | 建议 |
|---|---|---|---|
| `modelarts.vm.gpu.t4u8`（T4 16GB） | ¥14.40/小时 | AMP + Tensor Core，PyTorch 2.x 支持最好 | **推荐**，2 小时约 ¥29 |
| `modelarts.vm.gpu.p100`（P100 16GB） | ¥7.60/小时 | 便宜，但无 Tensor Core，AMP 收益小 | 预算优先时选它，约 ¥15 |
| `modelarts.bm.gpu.v100NV32` | ¥28.00/小时 | 32GB，本任务用不到 | 不必要 |
| CPU 规格（2u/8u） | ¥0.80 / ¥3.40 | 小模型 CPU 也能跑，但慢 5–10 倍 | 只用于调试 |

200 元余额按 T4 算可以跑十几轮，**这个项目总共只需要 2–3 小时**。

> MindSpore 不需要：本仓库是纯 PyTorch（torch 2.x + numpy + pyyaml + matplotlib），
> ModelArts 直接选 PyTorch 镜像即可，不需要移植到 MindSpore。

---

## 1. 准备上传包

在**本机**项目根目录执行：

```powershell
python deploy\make_bundle.py
```

生成 `deploy\ai-music-bundle.zip`（约 1 MB，含代码、92 首 MIDI、已处理好的 token 数据）。
zip 内路径是 POSIX 正斜杠、`deploy/*.sh` 已转为 LF 并带执行位，Linux 上直接 `unzip` + `bash` 即可。

## 2. 创建 Notebook 实例

1. 进入 ModelArts 控制台 → **开发环境 / Notebook** → 创建。
2. 规格：选 **GPU** → `modelarts.vm.gpu.t4u8`（截图里第一行）。
3. 镜像：选 **PyTorch 2.x**（`pytorch2.1.0-cuda11.8` 一类）。若只有 `pytorch1.8`，也能跑，
   但 `F.scaled_dot_product_attention` 不存在会报错 —— 那就换镜像，不要改代码。
4. 存储：EVS 默认 5–50GB 足够（数据 3MB，3 个 checkpoint 约 100MB）。
5. 创建后等待状态变成「运行中」，点 **打开 JupyterLab**。

> 计费从实例「运行中」开始。**用完必须停止实例**（停止后不计 GPU 费用，EVS 存储仍会计少量费用）。

## 3. 上传并运行

JupyterLab 左侧文件树 → 上传 `ai-music-bundle.zip` → 打开 Terminal：

```bash
unzip -q ai-music-bundle.zip -d ai-music && cd ai-music
# 若脚本报了 bad interpreter / $'\r' 错误，先转行尾：
sed -i 's/\r$//' deploy/*.sh
bash deploy/run_all.sh 2>&1 | tee deploy/run_all.log
```

脚本会依次做：环境自检 → 数据准备（已带上则跳过）→ 50 步 sanity → 3 个训练 run → 5 份评估 → 打包。

预计耗时（T4）：sanity 3 分钟 + 每个 run 25–35 分钟 + 评估 15 分钟 ≈ **2 小时**。

## 4. 把结果拿回来

```bash
ls -lh results_*.tar.gz
```

JupyterLab 里右键该文件 → Download。然后**停止 Notebook 实例**。

本机解压后：

```
runs/<name>/run_summary.json     # 参数量、best val nll、峰值显存、耗时
runs/<name>/metrics.jsonl        # 训练/验证曲线（可直接画图）
runs/<name>/checkpoints/best.pt  # 权重（仅 best，避免包太大）
reports/<name>/report.md         # 指标表 + 基线对比 + 告警
reports/<name>/report.json       # 机器可读版本
reports/<name>/samples/*.mid     # 生成样例（可听）
```

## 5. 只跑单个实验

```bash
# 只跑 REMI 主实验
python scripts/train.py --config configs/remi_small.yaml \
  --override run.out_dir=runs/remi_1337 train.max_steps=1500

# 续训（中断后接着跑）
python scripts/train.py --config configs/remi_small.yaml \
  --override run.out_dir=runs/remi_1337 \
  --resume runs/remi_1337/checkpoints/last.pt
```

## 6. 移调增广对照（206 词表单因素，约 3 分钟）

历史上 `remi_aug` 属于旧 238 词表且同时修改了验证频率与早停耐心。若需在当前 206 词表下做严格单因素的移调增广对照（固定 `configs/remi_small.yaml`、`data/processed`、种子 1337、800 步、每 100 步验证、耐心 20，只改 `data.transpose_aug=0` vs `6`），可直接运行：

```bash
# 本地打包（仅含 92 首目标域与代码，无需 MAESTRO 预处理数据）：
python deploy/make_bundle.py --target-only

# 上传解压到 ModelArts Notebook 后运行：
bash deploy/run_aug_ablation.sh 2>&1 | tee deploy/run_aug_ablation.log
# 可选：同时补跑第二种子（seed=1338 -> runs/course_aug0_s1338, runs/course_aug6_s1338）
RUN_SECOND_SEED=1 bash deploy/run_aug_ablation.sh 2>&1 | tee deploy/run_aug_ablation.log
# 若修改了超参需覆盖旧目录，加 FORCE=1：
FORCE=1 bash deploy/run_aug_ablation.sh 2>&1 | tee deploy/run_aug_ablation.log
```

脚本会检查 CUDA 与 `data/processed/tokens.npz`（缺失则先跑 `scripts/prepare_data.py`），训练 `runs/course_aug0` 和 `runs/course_aug6`，为每个 run 生成 `curves.png`，在终端打印 100–800 步的 Val NLL 与各自 best，并打包轻量压缩包 `aug_ablation_results_<timestamp>.tar.gz`（默认仅含 `config.json`、`metrics.jsonl`、`run_summary.json`、`train.log`、`curves.png`；需要权重复验时加 `INCLUDE_CKPT=1`）。T4 上两组约 **2.5–3 分钟**（费用 < ¥1）。下载回本机解压到仓库根目录后，执行 `python scripts/make_presentation_figures.py --aug-clean-dir runs` 即可将干净对照合入汇报图 2，用完请停止实例。

## 7. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `没有可用 GPU` | 实例规格选成了 CPU，重建实例 |
| `F.scaled_dot_product_attention` 不存在 | 镜像是 PyTorch < 2.0，换 PyTorch 2.x 镜像 |
| `CUDA out of memory` | 调小 batch：`--override train.batch_size=8` |
| 脚本报 `$'\r': command not found` | `sed -i 's/\r$//' deploy/*.sh` |
| 训练很慢（<1000 tok/s） | 检查是否落在 CPU：`nvidia-smi` 应显示进程占用；或规格是 2u CPU 实例 |
| 想中途停止 | `Ctrl+C` 即可；已写的 `last.pt` 可用于 `--resume` |

## 8. 成本核算（按 T4 ¥14.40/h）

| 项目 | 时长 | 费用 |
|---|---|---|
| sanity | 3 min | ¥0.7 |
| 3 × 1500 步训练 | 90 min | ¥21.6 |
| 5 份评估 | 15 min | ¥3.6 |
| 上传/下载/调试 | 10 min | ¥2.4 |
| **合计** | **~2 h** | **约 ¥28** |

跑两轮（含返工）也在 ¥60 以内，200 元余额充裕。
