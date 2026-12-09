# AI Music Generation（v4）

> 给定一段钢琴前奏，用 **REMI 事件流 + decoder-only Transformer** 续写后续音符。
> 目标语料 92 首、模型 2.7M 参数，单卡 2GB 显存即可训练；**MAESTRO v3.0.0 古典钢琴预训练 → 92 首 VGM 钢琴微调**，并配套可复现的冻结指标、基线与盲听工具。

本仓库同时是课程项目的完整交付包。课程材料从 [课程项目指南](course-project-guide/README.md) 进入；想直接跑代码，跳到 [环境与快速开始](#环境与快速开始)。

## v4 冻结结果（当前对外引用）

- **两个目标域模型**：`ft_maestro`（MAESTRO 预训练后微调）最佳验证 NLL **1.1820 @ step 100**；`scratch_92`（从零训练）为 **1.5224 @ step 400**。两者最佳点不同，不能只按训练步数比较。
- **四组对照** `{ft_maestro, scratch_92} × {free, skeleton}`：骨架条件强制复制前奏最后两小节的起音位置、每位置音数与各音时值，只采样音高和力度。同节奏条件下，预训练模型的同起音小二度/大七度比例 **0.012 vs 0.057**（逐曲 6 胜 0 负 3 平，双侧符号检验 p≈0.031）。
- **词表**：当前 v4 词表 **206** 个 token（`use_tempo=false`、8 档力度）；238 是启用 32 个 Tempo token 时的历史 v2/v3 词表。
- **测试**：`python -m pytest -q` 已验证 **110 passed, 1 skipped**（跳过的是一项可选音频/SoundFont 测试）。
- **验收**：v4 四组共 36 段 MIDI 通过计划节奏、完整流解码、MIDI 回写、覆盖窗口与重复起音检查；详见 [冻结验收记录](course-project-guide/05_tuning/evidence/frozen_v4/V4_ACCEPTANCE.md)。

> **这些数字能说明什么、不能说明什么。** 骨架条件下 `0.012 vs 0.057` 只支持「固定节奏后，预训练模型的音高更少撞音」，**不证明更好听、旋律更好，也不能外推到新作品**。9 首测试曲同时是开发材料，样本小，结论是描述性证据。骨架本身会把密度钉死，稀疏前奏会得到近乎空白的续写；自由续写的接缝问题也没有被本次预训练消除。完整边界见 [docs/RESULTS.md §11](docs/RESULTS.md#11-修正后重跑v42026-11-17-晚)。

### 汇报级结果图（5 张，300 DPI）

**图 1 · 跨域迁移：MAESTRO 预训练 → VGM 微调 vs 从零训练**（底部 Step + 顶部 Epoch 双轴）

![图 1：跨域迁移学习与早停](course-project-guide/05_tuning/figures/fig1_transfer_learning.png)

`ft_maestro` 最佳验证 NLL **1.1820 @ step 100（3.9 ep）**，`scratch_92` 为 **1.5224 @ step 400（15.6 ep）**；右图 `maestro_pretrain` 的 `Duration` 目标损失已屏蔽，其 NLL 不与目标域直接比较。

**图 4 · 冻结 v4 2×2 受控消融与逐曲不协和率**

![图 4：冻结 v4 消融与同起音不协和率](course-project-guide/05_tuning/figures/fig4_v4_ablation_and_dissonance.png)

固定节奏后，`ft_maestro` 的同起音小二度/大七度率 **0.012**，`scratch_92` 为 **0.057**（逐曲 6 胜 0 负 3 平，双侧符号检验 **p = 0.03125**）；该指标只覆盖同一起音的音高对，不代表整体听感。

**快速导航**（5 张图均由 `python scripts/make_presentation_figures.py` 从已入库日志与 MIDI 一键复现）：

- [图 1 · 跨域迁移与早停](course-project-guide/05_tuning/figures/fig1_transfer_learning.png)
- [图 2 · 双种子过拟合与 206 词表移调增广](course-project-guide/05_tuning/figures/fig2_overfitting_and_aug.png)
- [图 3 · 训练似然与解码温度解耦](course-project-guide/05_tuning/figures/fig3_temperature_decoupling.png)
- [图 4 · v4 2×2 消融与逐曲不协和](course-project-guide/05_tuning/figures/fig4_v4_ablation_and_dissonance.png)
- [图 5 · Piano Roll 案例研究](course-project-guide/05_tuning/figures/fig5_pianoroll_case_study.png)
- [图表索引、复现命令与解释边界](course-project-guide/05_tuning/figures/README.md)

更早的 v2 重构回合（REMI 表示、按曲目划分、26 项指标与基线）保留了独立的历史结论；引用时请保留版本与比较条件，见 [docs/RESULTS.md](docs/RESULTS.md)。

## 领域说明：古典 → VGM 的跨域迁移

> **这是本项目最容易被误读的一点。** 数据集目录仍沿用上游名称 `Classical Piano Midi Music/midi_songs/`，只是为了兼容既有路径、配置和脚本；目录里的 **92 首并不是古典钢琴录音**，而是 **JRPG / 视频游戏钢琴改编（VGM Piano）**，包括《最终幻想》《王国之心》《塞尔达》《宝可梦》等作品。

因此，本项目的实验设置是：

**MAESTRO v3.0.0（真实古典钢琴音乐会演奏）→ 92 首（旋律驱动的游戏钢琴改编）**

它检验的是 **classical-to-VGM cross-domain transfer（古典到 VGM 的跨域迁移）**，而不是「古典到古典」的同域迁移。上游目录名镜像了 Kaggle / Skuldur 公开数据集的命名习惯；仓库保留该名称是为了让 `configs/remi_small.yaml`、冻结清单和历史命令继续可复现，不应把目录名当作音乐风格标签。

这带来两个必须保留的解释边界：

1. 源域与目标域在**演奏时值、踏板、织体与曲式**上都不同，MAESTRO 上学到的 `Bar/Position` 先验与目标 MIDI 的乐谱小节语义并不完全一致；
2. 92 首的数量与风格覆盖有限，结论只对这批曲目及其相近的 VGM 钢琴改编成立，不能直接推广到「游戏音乐」或「古典钢琴」整体。

数据来源、许可与逐曲核对方式见 [02 数据指南](course-project-guide/02_data/README.md)。

## 课程项目指南

课程交付按五个环节组织。每一节都有证据入口、组员步骤与交付清单；数字均保留实验版本与比较条件。

| 环节 | 文档 | 内容 |
|---|---|---|
| 总览 | [课程项目指南](course-project-guide/README.md) | 交付结构、四人分工、文件配置与获取方式 |
| 01 论文阅读 | [01_literature/README.md](course-project-guide/01_literature/README.md) | REMI、Music Transformer、NotaGen 与评估综述的对应关系 |
| 02 数据 | [02_data/README.md](course-project-guide/02_data/README.md) | VGM 目标语料、MAESTRO v3.0.0、划分与数据卡 |
| 03 模型 | [03_model/README.md](course-project-guide/03_model/README.md) | 事件表示、模型结构、从零/预训练/微调路径 |
| 04 实现 | [04_implementation/README.md](course-project-guide/04_implementation/README.md) | 环境、端到端复现、v4 权重还原与验收 |
| 05 调优 | [05_tuning/README.md](course-project-guide/05_tuning/README.md) | 训练/解码对照、冻结 v4 指标、试点与失败案例 |
| 演示 | [04_implementation/demo/README.md](course-project-guide/04_implementation/demo/README.md) | 8 步合成冒烟演示 + 真实冻结 v4 骨架对照 MIDI |

课程包不再维护 `04_implementation/project/` 副本。**仓库根目录是代码、配置、测试与 SoundFont 的唯一事实来源**；所有命令都从根目录执行。

## 环境与快速开始

已验证环境：**Python 3.9–3.12**（实测 Python 3.9.13 / 3.12）、**PyTorch 2.0.1+cu118**。CPU 可完成合成数据冒烟流程；正式训练与 v4 生成建议使用 CUDA GPU。依赖声明见 [pyproject.toml](pyproject.toml) 与 [requirements.txt](requirements.txt)。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# 二选一：
pip install -e .                  # 可编辑安装；需要 pytest 时用 pip install -e ".[dev]"
pip install -r requirements.txt   # 只装 requirements.txt（已含 pytest）

# 1) 合成数据冒烟：10 首 fixture、8 个优化步，验证数据/训练/生成链路
python scripts/make_demo_midis.py --out data/demo_raw
python scripts/prepare_data.py --config configs/course_smoke.yaml
python scripts/train.py --config configs/course_smoke.yaml
python scripts/generate.py --checkpoint runs/course_smoke/checkpoints/best.pt --data data/demo_processed --out reports/course_smoke --n 1

# 2) 测试（当前 110 passed, 1 skipped）
pytest -q

# 3) 真实 92 首主流程
python scripts/prepare_data.py --config configs/remi_small.yaml
python scripts/train.py --config configs/remi_small.yaml
python scripts/evaluate.py --checkpoint runs/remi_small/checkpoints/best.pt --out reports/remi
python scripts/generate.py --checkpoint runs/remi_small/checkpoints/best.pt --n 4
```

- 合成冒烟产物：`data/demo_processed/`、`runs/course_smoke/`；预期 10 首输入、8 个优化步。演示只验证接口与文件流，**不是课程模型效果**。
- 真实训练报告在 `reports/<run>/report.md`，样例 MIDI 在 `reports/<run>/samples/`。
- 需要钢琴音色渲染时，安装可选依赖：`pip install -e ".[audio]"` 或用 `pip install -r requirements-audio.txt`；公开采样 SoundFont 见 [assets/soundfonts/README.md](assets/soundfonts/README.md)。

v4 权重还原与复验、四小节原型、旋律候选诊断的命令见 [04 实现指南](course-project-guide/04_implementation/README.md)。

## 仓库结构与脚本/配置索引

```text
configs/        训练/数据 YAML 与解码/试点 JSON（唯一配置来源）
src/musicgen/   数据、tokenizer、模型、采样、训练、生成、指标与原型实现
scripts/        prepare_data / train / generate / evaluate / 验收 / 还原权重等；ops/ 为云端运维脚本
tests/          SMF 往返、tokenizer 无损、KV cache、约束采样、骨架与原型测试
docs/           技术文档单一事实来源：重构方案、评估定义、架构、结果、交接与动机提示原型
assets/         SoundFont；checkpoint_parts/manifest.json（分片本身不入 Git）
course-project-guide/  五阶段课程交付、冻结证据与 demo
legacy/         v1 归档（main.ipynb、music.mid），不参与当前流程
deploy/         ModelArts 一键实验包
```

- **脚本分类索引**见 [scripts/README.md](scripts/README.md)：核心主流程、v4 冻结对照与验收、乐句/动机原型与盲听工具、云端运维；其中 OBS／Pages 等 6 个运维脚本已归入 `scripts/ops/`。
- **文档单一事实来源**：`docs/` 是技术文档的唯一事实来源，`course-project-guide/` 中的架构、重构、评估、结果与试点反馈／决策均直接链接到 `docs/`，不再保留副本。
- **配置**：`configs/*.yaml` 决定数据与训练；`configs/*.json` 决定解码与试点协议。具体分工见 [scripts/README.md](scripts/README.md#configs-说明)。
- **v1 归档**：`main.ipynb` 与 `music.mid` 已移入 [legacy/](legacy/README.md)，不再维护。
- **大文件**：两个 v4 checkpoint 各约 32.6 MB、合计约 65 MB，**不进入 Git**。仓库只提交 [assets/checkpoint_parts/manifest.json](assets/checkpoint_parts/manifest.json)；执行 `python scripts/restore_checkpoints.py` 会校验已有权重，或从本地分片拼装并逐份校验 SHA-256；GitHub 检出没有分片时，用 `--release-url <base_url>`（或环境变量 `MUSICGEN_CHECKPOINT_URL`）从 Release 下载 `<name>_best.pt` 后校验。冻结哈希前 12 位：`ft_maestro=2d8e2c9a0904`、`scratch_92=bc44e4b5d87c`。

## 设计要点（v4 沿用）

| 层 | 做法 | 为什么 |
|---|---|---|
| 表示 | **REMI**：`Bar / Position / Pitch / Velocity / Duration` | 显式小节与拍位让「节奏」「结构」变成可学习对象；`Duration` 是显式时长，避免悬空 Note-On |
| 量化 | 480 PPQ、1/16 网格、每拍 4 格 | 92 首里 PPQ 从 48 到 1024 不等，先统一才能比较 |
| 词表 | **206** 个 token（8 档力度、无 Tempo token）；238 是启用 Tempo 的历史 v2/v3 词表 | 力度 32 档在 92 首上太稀疏；Tempo 每曲只出现一次，学不到条件关系 |
| 模型 | 6 层 decoder-only，d=192，RoPE + RMSNorm + SwiGLU + 权重共享 = **2.70M** | 小数据 + 2GB 显存下的合理规模；RoPE 给相对位置，便于外推 |
| 解码 | temperature / top-k / top-p / 重复惩罚 + **REMI 语法状态机约束** | 2.7M 参数学不全语法，但语法是确定的：用代码保证 `Pitch→Velocity→Duration`、Position 不越界 |
| 划分 | 按**曲目**做稳定哈希切 74/9/9 | 旧实现在样本级随机切分，同曲重叠窗口同时进 train/val，验证指标虚高 |
| 评估 | 26 个指标 + 参考分布距离 + 3 个基线 + bootstrap CI | 只看 loss 会被「复读机」骗；每个指标都定义了「不能用来判断什么」 |

## 如何判断「听起来」好不好

客观指标只能说明「统计上像」，不能说明「好听」。仓库带一个离线盲听测试：

```bash
python scripts/make_listening_test.py --out reports/listening_test
# 然后双击 reports/listening_test/index.html
```

页面包含带标签的校准样本和两组盲测：真曲 vs 模型、从零训练 vs 预训练微调。所有片段严格等长，避免用长度做线索。题目内容、采样条件与版本以生成页和报告为准；历史 v2 的盲听结论不能直接套到 v4。

## 已知局限

- 语料只有 92 首 VGM 钢琴改编，模型能学局部织体与和声习惯，**学不到长曲式**；所有结论只对同分布成立，且这批曲目同时参与开发，属于探索性证据。
- 只保留每曲首个拍号（17 首中途变拍）、只保留主速度（13 首 rubato 变化 >10 次）。
- MAESTRO 是演奏 MIDI，量化后的「小节」未必等于乐谱小节；预训练与微调的时间语义差异是本项目的重要混杂因素。
- 客观指标是代理量，不等于好听；文档里逐条写了每个指标的适用边界。
- 生成偏密/偏不协和；骨架条件会固定密度，稀疏前奏可能得到近乎空白的续写。下一步应做采样约束或密度正则，而不是只换更大的模型。

## 云端跑实验

见 [deploy/README.md](deploy/README.md)：`python deploy/make_bundle.py` 打包 → 上传 JupyterLab → `bash deploy/run_all.sh`。
T4 实测约 **200k token/s**（本机 MX450 约 7.4k），3 个训练 run + 6 份评估约 25 分钟，历史费用约 ¥10。

## 文档

- [课程项目指南](course-project-guide/README.md)
- [文档总览](docs/README.md)
- [重构方案（诊断 + 选型 + 依据）](docs/REFACTOR_PLAN.md)
- [评估体系（指标定义与边界）](docs/EVALUATION.md)
- [架构与数据流](docs/ARCHITECTURE.md)
- [实验结果](docs/RESULTS.md)
- [v4 交接记录（归档）](docs/archive/DECISION_HANDOFF_2026-11-30.md)
- [动机提示原型记录（归档）](docs/archive/MOTIF_GUIDANCE_2026-11-30.md)

## License 与数据集声明

- **代码与文档**：MIT，见 [LICENSE](LICENSE)。
- **92 首 VGM 钢琴 MIDI**：仅用于学术课程与非商业研究；底层音乐作品版权归各自权利人，不随 MIT 授权。来源为公开教育数据集镜像（Skuldur/Classical-Piano-Composer），逐曲核对与许可说明见 [02 数据指南](course-project-guide/02_data/README.md)。
- **MAESTRO v3.0.0**：不随仓库分发，使用需遵守其 **CC BY-NC-SA 4.0** 许可。
- **SoundFont**：遵循上游许可，见 [assets/soundfonts/README.md](assets/soundfonts/README.md)。
