# 3. 模型构建与训练

项目任务是给定一段钢琴 MIDI 前奏，续写后续的音符事件。主干是用 PyTorch 实现的 REMI decoder-only Transformer。课程展示可以比较钢琴 MIDI 预训练是否改变了续写行为，以及固定节奏后模型间还存在哪些差异。

[数据准备](../02_data/README.md) · [本地实现与演示](../04_implementation/README.md) · [调优与评估](../05_tuning/README.md)

## 3.1 从事件到预测

1. **编码。** 预处理将 MIDI 统一为 480 PPQ，每四分音符 4 格，并保留首拍号和每曲一个主速度。REMI 用 `Bar` 表示跨小节，用 `Pos_n` 表示小节内位置。同一起音内，音符按音高升序编码，每个音为 `Pitch_n → Vel_n → Dur_n`，力度用离散档表示。首小节可以从 `Pos_n` 开始，`Bar` 表示进入下一小节。v4 词表 206 项，包含拍号 token，不包含速度 token。导出时用曲目 BPM 还原播放速度。
2. **滑窗。** 先按曲目确定训练、验证、测试划分，再从各自曲目切窗。正式配置的输入为 1,024 token，训练窗口步长 512，验证窗口步长 1,024。设窗口 token 为 `[t0, t1, …, t1024]`，输入为 `[t0, …, t1023]`，目标为 `[t1, …, t1024]`。训练时每个位置只能关注到当时已有的 token。1,024 token 在密集复调与稀疏旋律中覆盖的小节数不同。
3. **预测。** token 嵌入进入 6 层 Transformer，隐藏维度 192，6 个注意力头，每头 32 维。每层使用因果自注意力、RoPE、RMSNorm、SwiGLU 和残差连接。输入嵌入与输出投影共享权重，v4 共 2,696,256 个可训练参数。输出给出词表内下一个 token 的分数，续写时逐步采样，KV cache 复用此前计算。
4. **学习目标。** 用下一个 token 的交叉熵训练。NLL 越低，表示模型对留出真实 token 分配的平均对数概率越高，可换算为 `perplexity = exp(NLL)`。这个目标衡量教师强制下的逐 token 预测。生成时模型要消费自己刚采出的 token，写作连贯性另由固定样例和听评检验。

[分词器](../04_implementation/project/src/musicgen/tokenizer.py) · [滑窗数据集](../04_implementation/project/src/musicgen/dataset.py) · [模型实现](../04_implementation/project/src/musicgen/model.py)

## 3.2 从零、预训练、微调

| 运行 | 训练数据与设置 | 实际训练步数 | 最佳验证点与 NLL |
|---|---|---:|---:|
| `scratch_92` | 目标语料共 92 首，其中 74 首训练。从随机权重开始，使用完整 token 损失。 | 800 | 400 / 1.5224 |
| `maestro_pretrain` | MAESTRO v3 官方训练划分 962 首，Duration 目标位置的损失权重设为 0。 | 6,000 | 6,000 / 1.6800 |
| `ft_maestro` | 从 MAESTRO 权重初始化，使用相同的目标语料划分和完整 token 损失。 | 700，早停 | 100 / 1.1820 |

两份目标域模型用同一表示、结构和验证口径，原计划均为 800 步。目标域验证 NLL 可比较。MAESTRO 在另一验证域计算，且排除了 Duration 目标位置，它的 1.6800 单独解释。屏蔽 Duration 时，该 token 仍能作为上下文，模型仍学习 Bar 和 Position。原项目抽查 120 个 MAESTRO 原始 MIDI 均读出 120 BPM 和 4/4，按此切出的小节未必与演奏的乐谱拍点一致。高密度、短时值迁移的成因还需要实验证实。

| 用法 | 状态变化 |
|---|---|
| 只传 `--config` | 新建模型与优化器，按配置训练 |
| `--init-from path/to/best.pt` | 载入模型参数，新建优化器，从第 0 步开始，适合从预训练迁移 |
| `--resume path/to/last.pt` | 恢复模型、优化器和训练步数，适合中断后继续同一实验 |

训练周期性地在验证集算 NLL，按最佳验证点保存 `checkpoints/best.pt`，最后训练状态写为 `checkpoints/last.pt`。训练目录另有 `metrics.jsonl`、`run_summary.json`、`config.json`、`vocab.json`、`tokenizer.json`。展示中记录实际取用的权重文件、验证最佳步数和采样配置。切换训练数据时，逐项核对词表 token 及其顺序、模型结构、时间网格。v4 四组生成入口会检查词表顺序。训练入口的 `--init-from` 主要检查权重能否装入模型，词表长度相同时仍需核对各 token ID 的语义。 [训练入口](../04_implementation/project/scripts/train.py)

### 在自己的数据上复跑训练机制

先用十首程序合成 MIDI 验证数据准备、训练、载入和生成能连通。合成数据的 checkpoint、损失和听感单独记录。课程包提供 v4 从零、微调两份权重。GitHub 检出后先从 `04_implementation/project` 运行 `python scripts/restore_checkpoints.py`，再用这两份权重做本地推理。 [实现指南](../04_implementation/README.md)

从 `04_implementation/project` 运行。先按 [数据指南](../02_data/README.md) 生成 `data/processed` 与 `data/processed_maestro`，再执行下列检查和训练。示例写到新输出目录。

```powershell
python -c "import json; from pathlib import Path; a=json.loads(Path('data/processed/vocab.json').read_text(encoding='utf-8')); b=json.loads(Path('data/processed_maestro/vocab.json').read_text(encoding='utf-8')); assert a==b; print(len(a['tokens']))"

python scripts/train.py --config configs/remi_maestro_pretrain.yaml --out runs/replay_maestro
python scripts/train.py --config configs/remi_small.yaml --init-from runs/replay_maestro/checkpoints/best.pt --out runs/replay_ft --override train.max_steps=800 train.eval_every=100 train.patience=6
python scripts/train.py --config configs/remi_small.yaml --out runs/replay_scratch --override train.max_steps=800 train.eval_every=100 train.patience=6
```

真实数据的复跑需要原始语料、对应处理参数和相同划分。不同硬件与 PyTorch 版本可能改变数值、采样或早停点。课程包随附的原 v4 文件核对值分别为 `scratch_92` SHA-256 前 12 位 `bc44e4b5d87c`、`ft_maestro` 为 `2d8e2c9a0904`。历史运行使用的 800 步上限是显式覆盖项，`remi_small.yaml` 的默认 450 步用于日常基线。

[目标配置](../04_implementation/project/configs/remi_small.yaml) · [预训练配置](../04_implementation/project/configs/remi_maestro_pretrain.yaml) · [v4 冻结记录](../05_tuning/evidence/frozen_v4/freeze.json)

## 3.3 从训练输出到 v4 对照

v4 在完整小节线截断前奏。两种生成条件共用前奏、曲目、窗口、种子方案和采样设置。temperature 为 1.0，top-k 为 40，top-p 为 0.95，重复惩罚 1.05，窗口 64。 [四组生成入口](../04_implementation/project/scripts/generate_groups.py)

- **自由解码。** 强制续写从下一小节开始，之后在语法约束下采样起音、小节、音高、力度和时值。约束避免时间倒退、同起音重音和仍在发声的同音重触等 MIDI 表达问题。
- **骨架解码。** 循环复制前奏最后两小节的起音位置、每位置音数及时值，明确保留休止小节，只采样音高与力度。由计划强制的时间结构属于解码贡献。模型没有独立的旋律、伴奏角色编码。

冻结 v4 的测试材料为 9 首，每条件各 9 段。这 9 首后来被反复用于开发，适合复述本轮结果。

| 条件 | 音符数/小节 | 平均时值（网格） | 小二度/大七度同起音比 | 接缝密度变化幅度中位 |
|---|---:|---:|---:|---:|
| 原曲后续参照 | 12.126 | 3.420 | 0.031 | 0.263 |
| 预训练微调，自由 | 14.579 | 2.187 | 0.055 | 0.692 |
| 预训练微调，骨架 | 10.603 | 4.368 | 0.012 | 0 |
| 从零，自由 | 9.638 | 3.692 | 0.072 | 0.585 |
| 从零，骨架 | 10.603 | 4.368 | 0.057 | 0 |

接缝幅度按 `abs(log2(续写前两小节密度 / 前奏后两小节密度))` 逐曲计算，反映变化大小，方向需看逐曲比值。骨架的零来自复制设计，原曲有自然疏密变化。骨架下的 0.012 对 0.057 是模型在相同节奏下产生的差异，覆盖同起音音程。持续音与后起音的关系、旋律发展和听众喜好都需要各自证据。历史 v3 或其他实验的损失、试听窗口和旧词表 238 数字有不同口径，报告 v4 时使用冻结记录。

[同窗指标](../05_tuning/evidence/frozen_v4/summary.json) · [逐曲接缝](../05_tuning/evidence/frozen_v4/seam.md) · [技术验收](../05_tuning/evidence/frozen_v4/V4_ACCEPTANCE.md) · [早期架构记录](evidence/ARCHITECTURE.md)

## 3.4 当前开发状态与下一项验证

后续在验证集的三首开发曲上，各用两个固定种子做四小节续写。四小节全骨架与前二骨架、后二自由的分段原型共用前两小节的 token。项目使用者听到两种条件都有旋律走向不连贯或句尾偏随机的问题，对六对样例未形成明确 A/B 偏好。一次固定的宽松密度上限只改变六对中的两对。密度限制作用于自由部分的音符数，实际有一例在小节末省去同起音的两个音并改变了第四小节采样，另一个仅省去一个重复的末尾和弦。先分别描述这些改变与听感反馈，再据此决定是否进入正式评估。

最新工作先检查三首真实前奏上的候选旋律。启发式在同一起音选最高音，并避开被更高持续音覆盖的新起音。卷帘和候选独奏可供人工核对，`ff7themep` 和 `ultros` 已看到可能混入伴奏的迹象。若同组成员能确认一个简短动机，再比较同权重、同节奏背景下，有无旋律条件在乐句可跟随性和结尾上是否有差异。标清人工指定的动机、规则限定的范围以及模型实际生成的部分。开发反馈、候选检查和正式听评各自记录。到目前为止尚未验证自动旋律分离，也没有新续写结果可证明这条路线改善音乐性。

[开发听评和密度诊断](../05_tuning/evidence/pilot/PILOT_FEEDBACK_2026-11-30.md) · [旋律候选及决策](../05_tuning/evidence/pilot/MELODY_NEXT_DECISION_2026-11-30.md) · [候选实现](../04_implementation/project/src/musicgen/melody.py)
