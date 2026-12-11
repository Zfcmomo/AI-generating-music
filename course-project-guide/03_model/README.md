# 03 模型构建、全事件监督预训练与微调路径（v5-pop909）

**本节交付**（成员 C，S8–S11）包括 2.70M Decoder-only Transformer 架构与解码流程图、POP909 全事件监督预训练配方、`lr=1e-4` 密验证微调训练曲线，以及 8 个训练 run 的对比复核。[数据准备](../02_data/README.md) · [本地实现与复验](../04_implementation/README.md) · [调优与评估](../05_tuning/README.md)

## 3.1 从 REMI 事件流到自回归预测

1. **206 词表 REMI 编码**：统一 480 PPQ 与 1/16 网格（每拍 4 格）。首小节由 `TimeSig` 与 `Pos_n` 起头，`Bar` 表示跨入下一小节；同一起音内按音高升序输出 `Pitch_n → Vel_n → Dur_n`（8 档力度、1–64 格显式时值、关闭稀疏 Tempo token）。POP909 与 VGM-92 共享完全一致的 **206 词表**，保证迁移初始化零词表错位。
2. **曲目级滑窗与短曲填充**：先按曲名哈希切分 `train/val/test`，再在单曲内部切长度为 `1,024` 的训练窗（步长 `512`）与验证窗（步长 `1,024`），绝不跨曲拼接；长度不足 1,025 的短曲右填充 `<pad>` 并在交叉熵损失中通过 `ignore_index` 屏蔽，使全部 92 首曲目 100% 参与训练与验证。
3. **2.70M Decoder-only Transformer**：6 层、6 头、`d_model=192`（`head_dim=32`）、SwiGLU 隐藏维度 `512`、Pre-Norm RMSNorm、RoPE 相对位置编码（`theta=10000`）、输入嵌入与 LM Head 权重共享，精确参数量 **2,696,256**。单卡 `batch=16 × 1024` AMP 训练峰值显存仅 **1.35–1.38 GB**；推理支持 KV cache 单步增量生成。
4. **全事件联合监督目标（无时值屏蔽补丁）**：在 POP909 经 `beat_midi.txt` 强拍对齐（网格命中率中位 97.65%）与 CC64 延音展开（截断极短音 2.29%）后，`Duration` 已忠实反映真实乐谱时值。因此预训练与微调统一设置 `train.mask_token_types: []`，对全部 206 类事件（含 `Bar / Position / Pitch / Velocity / Duration`）实施**无补丁全事件交叉熵监督**。

核心源码：[tokenizer.py](../../src/musicgen/tokenizer.py) · [dataset.py](../../src/musicgen/dataset.py) · [model.py](../../src/musicgen/model.py) · [train.py](../../src/musicgen/train.py) · [config.py](../../src/musicgen/config.py)

## 3.2 两阶段训练配方：`remi_pop909_pretrain.yaml` + `remi_ft_pop909.yaml`

为解决小语料微调使用高学习率（`3e-4`）和稀疏验证（每 100 步）极易错过最佳泛化点并迅速过拟合的问题，v5 微调配方 [configs/remi_ft_pop909.yaml](../../configs/remi_ft_pop909.yaml) 将峰值学习率降至 **`1.0e-4`**（`min_lr=1.0e-5`，`warmup=40`），并将验证密度加密至 **`eval_every=25`、`patience=10`**，精准捕捉 50–125 步的验证谷底。

### 训练模式入口说明

| 命令行选项 | 状态变化与适用场景 |
|---|---|
| 仅传 `--config` | 随机初始化模型与优化器（用于预训练或从零训练基线） |
| `--init-from runs/pop909_pretrain/checkpoints/best.pt` | 加载预训练权重、**新建 AdamW 优化器并从第 0 步起步**（用于目标域微调） |
| `--resume runs/<name>/checkpoints/last.pt` | 恢复权重、优化器状态与步数（用于云端中断续训） |

### 全量 8 个训练 Run 实测汇总（ModelArts T4）

全部运行共享同一 2.70M 架构与 206 词表（原始日志与 220 DPI Step+Epoch 双轴曲线见 [05_tuning/evidence/runs/](../05_tuning/evidence/runs/)）：

| Run 名称 | 配置文件 | 语料与切分 | 初始化 | 移调 | 学习率 | 实际步数 | Best Step | Best Val NLL | 曲线 |
|---|---|---|---|---|---:|---:|---:|---:|---|
| `pop909_pretrain` | [remi_pop909_pretrain.yaml](../../configs/remi_pop909_pretrain.yaml) | POP909 (`727/91/91`) | 从零 | 0 | `3e-4` | 4,000 | 3,750 | **1.1956** | [curves](../05_tuning/evidence/runs/pop909_pretrain/curves.png) |
| `ft_pop909_t18_aug6` | [remi_ft_pop909.yaml](../../configs/remi_ft_pop909.yaml) | VGM-92 (`64/10/18`) | POP909 | ±6 | `1e-4` | 375 | 125 | **1.0598** | [curves](../05_tuning/evidence/runs/ft_pop909_t18_aug6/curves.png) |
| `ft_pop909_t18_aug0` | [remi_ft_pop909.yaml](../../configs/remi_ft_pop909.yaml) | VGM-92 (`64/10/18`) | POP909 | 0 | `1e-4` | 100 | 75 | **1.1483** | [curves](../05_tuning/evidence/runs/ft_pop909_t18_aug0/curves.png) |
| `scratch_t18_aug6` | [remi_small_test18.yaml](../../configs/remi_small_test18.yaml) | VGM-92 (`64/10/18`) | 从零 | ±6 | `3e-4` | 800 | 750 | 1.4504 | [curves](../05_tuning/evidence/runs/scratch_t18_aug6/curves.png) |
| `ft_pop909_lr1e4_aug6` | [remi_ft_pop909.yaml](../../configs/remi_ft_pop909.yaml) | VGM-92 (`74/9/9`) | POP909 | ±6 | `1e-4` | 350 | 100 | **1.0775** | [curves](../05_tuning/evidence/runs/ft_pop909_lr1e4_aug6/curves.png) |
| `ft_pop909_lr1e4_aug0` | [remi_ft_pop909.yaml](../../configs/remi_ft_pop909.yaml) | VGM-92 (`74/9/9`) | POP909 | 0 | `1e-4` | 300 | 50 | **1.1169** | [curves](../05_tuning/evidence/runs/ft_pop909_lr1e4_aug0/curves.png) |
| `scratch_92_v5_aug6` | [remi_small.yaml](../../configs/remi_small.yaml) | VGM-92 (`74/9/9`) | 从零 | ±6 | `3e-4` | 800 | 725 | 1.4025 | [curves](../05_tuning/evidence/runs/scratch_92_v5_aug6/curves.png) |
| `scratch_92_v5_aug0` | [remi_small.yaml](../../configs/remi_small.yaml) | VGM-92 (`74/9/9`) | 从零 | 0 | `3e-4` | 675 | 375 | 1.5143 | [curves](../05_tuning/evidence/runs/scratch_92_v5_aug0/curves.png) |

**关键训练发现**：
- POP909 预训练在 65.5M tokens 上平稳收敛（仅耗时 330.7 s）；微调至 VGM-92 后仅需 50–125 步（耗时 25–33 s）即可将验证 NLL 由从零训练的 `1.40–1.51` 降至 **`1.06–1.15`**。
- 尽管移调增广（`±6` 半音）在所有设置下均能推迟过拟合、降低验证 NLL，但 `74/9/9` 2×2 自由解码评测（见 [docs/RESULTS.md §4](../../docs/RESULTS.md#4-复核实验7499-完整-22-消融与移调增广双刃剑发现)）证明：纯小语料从零训练开启移调会显著打散调性先验，必须结合自由解码指标而非仅凭 NLL 选模。

## 3.3 从训练权重到纯自由解码续写

v5 全面采用**语法状态机约束下的纯自由解码**（不硬编码外部节奏模板）：

1. **完整小节切前奏**（[prompt_cut.py](../../src/musicgen/prompt_cut.py)）：按目标 8.0s 严格切在完整小节线处（`Dur` 或 `Bar` 收尾），杜绝截断半个音符。
2. **显式进入下一小节**（[generate.py](../../src/musicgen/generate.py)）：将首个 `Bar` 显式喂入模型与状态机后，完全放开模型自主决定每个小节的起音密度、音高、力度与时值。
3. **REMI 确定性语法掩码**（[sampling.py](../../src/musicgen/sampling.py)）：保证 `Pitch → Vel → Dur` 合法语法、小节内 `Position` 单调不减、同位置不重复同音高、持续发声音高不重触，并支持滑动重复惩罚窗（`repetition_window`）治理尾部局部滞留。

## 3.4 端到端训练复现命令（仓库根目录）

```powershell
# 1) POP909 全事件监督预训练
python scripts/train.py --config configs/remi_pop909_pretrain.yaml --out runs/pop909_pretrain

# 2) 主线 64/10/18 微调（aug=6 与 aug=0）及从零基线
python scripts/train.py --config configs/remi_ft_pop909.yaml --init-from runs/pop909_pretrain/checkpoints/best.pt --out runs/ft_pop909_t18_aug6 --override data.processed_dir=data/processed_v5_test18 data.transpose_aug=6
python scripts/train.py --config configs/remi_ft_pop909.yaml --init-from runs/pop909_pretrain/checkpoints/best.pt --out runs/ft_pop909_t18_aug0 --override data.processed_dir=data/processed_v5_test18 data.transpose_aug=0
python scripts/train.py --config configs/remi_small_test18.yaml --out runs/scratch_t18_aug6 --override data.transpose_aug=6 train.max_steps=800 train.eval_every=25 train.patience=12

# 3) 重绘统一 220 DPI Step+Epoch 双轴训练曲线
python scripts/plot_curves.py --run runs/ft_pop909_t18_aug6 --out runs/ft_pop909_t18_aug6/curves.png
```

如在华为云 ModelArts T4 一键复现全部预训练 + 双切分训练 + 评测，请直接使用 [deploy/README.md](../../deploy/README.md) 中的 `bash deploy/run_pop909.sh`。
