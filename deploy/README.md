# 云端一键实验指南：华为云 ModelArts T4（v5-pop909）

本目录提供 `v5-pop909` 完整实验矩阵的一键打包与云端运行脚本：在单张 **NVIDIA T4（16 GB）** 上自动完成 **POP909 全事件监督预训练（4,000 步） → VGM-92 双切分（`64/10/18` 与 `74/9/9`）6 组微调/从零对照 → 5 种子纯自由解码配对评测 + 延续性审计 + 26 维单模型评估 + 曲线重绘 + 产物打包回传**。

## 1. 推荐规格与实测耗时

| 规格 | 参考单价 | 实测表现 | 建议 |
|---|---|---|---|
| `modelarts.vm.gpu.t4u8`（T4 16 GB） | ¥14.40/h | POP909 4,000 步预训练 **330.7 s（~5.5 min）**；6 组目标域训练合计 **~4.8 min**；含 5 种子评测与打包全流程约 **20–25 min** | **推荐**（单轮全跑约 ¥6） |
| `modelarts.vm.gpu.p100`（P100 16 GB） | ¥7.60/h | 无 Tensor Core，AMP 加速偏弱 | 预算优先备选 |

> 全程纯 PyTorch（`torch 2.x + numpy + pyyaml + matplotlib`），创建 Notebook 时直接选择 **PyTorch 2.x + CUDA 11.8** 镜像，无需 MindSpore。峰值显存实测仅 **1.35–1.38 GB**。**实验下载完毕后请立即停止实例以避免继续计费。**

## 2. 本机打包上传包（`make_bundle.py`）

先在本机仓库根目录完成 POP909 与 VGM-92 预处理（或仅打包代码与 VGM-92），再用 Python 生成 POSIX 正斜杠、LF 行尾的 zip 包（避免 Windows PowerShell `Compress-Archive` 写出反斜杠导致 Linux 无法执行）：

```powershell
# 默认模式：打包 POP909 预处理语料 + VGM-92 双切分 + 完整代码与测试
python deploy/make_bundle.py --pop909
# 输出：deploy/ai-music-pop909-bundle.zip（自动跳过体积较大的 data/processed_pop909/pieces.json）

# 仅跑目标域微调或评测时，可跳过 POP909 预处理语料：
python deploy/make_bundle.py --target-only
# 输出：deploy/ai-music-target-bundle.zip

# 进阶拓展实验合集包（scratch_t18_aug0 + C/Am 调性归一化全套 + 5 种子温度/分类型控温扫描，单 T4 约 11–12 min）：
python deploy/make_bundle.py --t4-extra
# 输出：deploy/ai-music-t4-extra-bundle.zip（内含 deploy/run_t4_extra.sh 与 runs/ft_pop909_t18_aug6/checkpoints/best.pt）
# 云端执行：unzip -q ai-music-t4-extra-bundle.zip -d ai-music-extra && cd ai-music-extra && bash deploy/run_t4_extra.sh 2>&1 | tee deploy/run_t4_extra.log
```

## 3. 云端解压并一键运行（`run_pop909.sh`）

将 `ai-music-pop909-bundle.zip` 上传至 ModelArts JupyterLab 后，打开 Terminal 执行：

```bash
unzip -q ai-music-pop909-bundle.zip -d ai-music && cd ai-music
sed -i 's/\r$//' deploy/*.sh
bash deploy/run_pop909.sh 2>&1 | tee deploy/run_pop909.log
```

脚本按 5 步自动执行且**全程支持断点续跑**（已存在 `run_summary.json` 与 `best.pt` 的 run 自动跳过，存在 `last.pt` 自动 `--resume`）：

1. **Step 0**：GPU 环境自检，若缺少 `data/processed` 或 `data/processed_v5_test18` 自动生成，并强制校验三份语料 206 词表逐 token 一致；
2. **Step 1**：运行 `pop909_pretrain`（`configs/remi_pop909_pretrain.yaml`，4,000 步全事件监督预训练）；
3. **Step 2**：运行 `74/9/9` 完整 2×2 对照（`ft_pop909_lr1e4_aug0`、`ft_pop909_lr1e4_aug6`、`scratch_92_v5_aug0`、`scratch_92_v5_aug6`）；
4. **Step 3**：运行 `64/10/18` 主线扩大测试集对照（`ft_pop909_t18_aug6`、`scratch_t18_aug6`）；
5. **Step 4 & 5**：执行双切分 5 种子纯自由解码配对评测（`eval_multiseed.py`）、原曲延续性审计、单模型 26 维评估（`evaluate.py`）、全部曲线重绘（`plot_curves.py`），并将全部日志、曲线、`reports/` 与 7 个关键 `best.pt`（自动排除 `last.pt` / `step_*.pt`）打成 `results_pop909_<timestamp>.tar.gz`。

### 常用环境变量覆盖

```bash
SKIP_PRETRAIN=1 bash deploy/run_pop909.sh       # 已有 runs/pop909_pretrain/checkpoints/best.pt 时跳过预训练
SKIP_SINGLE_EVAL=1 bash deploy/run_pop909.sh    # 仅跑 eval_multiseed.py，跳过单模型 26 维 evaluate.py
FORCE=1 bash deploy/run_pop909.sh               # 删除旧目录强制全量重跑
SEEDS="1337,2024,3407,42,777" bash deploy/run_pop909.sh
```

## 4. 回传与常见问题

下载 `results_pop909_<timestamp>.tar.gz` 回本机仓库根目录解压即可复现全部报告与权重，下载完成后务必**停止 ModelArts 实例**。

| 现象 | 处理方式 |
|---|---|
| `没有可用 GPU` | 创建实例时选了 CPU 规格，请切回 GPU（T4） |
| `F.scaled_dot_product_attention` 不存在 | 镜像 PyTorch < 2.0，请切换 PyTorch 2.x 镜像 |
| `bad interpreter` / `$'\r'` 报错 | 执行 `sed -i 's/\r$//' deploy/*.sh` |
| `缺少 data/processed_pop909/tokens.npz` | 本机先跑 `prepare_pop909.py` 并用 `make_bundle.py --pop909` 重新打包 |

> 匿名盲听结果收集后端（Cloudflare Worker 参考实现 + 华为云 OBS 方案说明）位于 [listening-results/README.md](listening-results/README.md)。
