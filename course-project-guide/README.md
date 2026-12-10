# AI 钢琴续写课程项目交接包

项目研究的是给定钢琴前奏，用事件序列 Transformer 生成续写。五个目录按课程要求组织。每节的 README 都有证据入口、组员步骤和交付清单。原项目里多次实验的配置不同，引用结果时保留实验版本与比较条件。

| 环节 | 先读 | 组员要完成的材料 |
|---|---|---|
| 01 论文阅读 | [阅读与引用指南](01_literature/README.md) | 一页论文、采用机制、实验验证的对应关系 |
| 02 数据集选取／制作 | [数据说明与重建](02_data/README.md) | 数据卡、MIDI 到 REMI 示例、曲目划分核查 |
| 03 模型构建 | [模型与训练路径](03_model/README.md) | 一张模型和解码流程图、训练日志要点 |
| 04 代码编写 | [复现与验收](04_implementation/README.md) | 在独立环境重跑的记录、可播放现场备用件 |
| 05 参数调优 | [实验比较与结论](05_tuning/README.md) | 一张训练／推理调优表、一次失败案例分析 |

## 快速导航：汇报图与两项新实验

- **5 张 300 DPI 汇报图**：[图表索引与复现命令](05_tuning/figures/README.md) · [图 1 跨域迁移](05_tuning/figures/fig1_transfer_learning.png) · [图 2 过拟合与移调增广](05_tuning/figures/fig2_overfitting_and_aug.png) · [图 3 温度与似然解耦](05_tuning/figures/fig3_temperature_decoupling.png) · [图 4 v4 消融与不协和](05_tuning/figures/fig4_v4_ablation_and_dissonance.png) · [图 5 Piano Roll 案例](05_tuning/figures/fig5_pianoroll_case_study.png)
- **206 词表干净单因素移调增广**（唯一变量 `data.transpose_aug`，0 vs ±6；同种子 1337、800 步、每 100 步验证、耐心 20）：无增广 best **1.5165 @400（15.3 ep）**，±6 增广 best **1.4009 @700（26.8 ep）**，低 **0.1156 nats**；第 800 步差距扩大到 **0.2383 nats**。见 [05 调优说明](05_tuning/README.md)、[无增广日志](05_tuning/evidence/runs/course_aug0/train.log)、[±6 增广日志](05_tuning/evidence/runs/course_aug6/train.log)。
- **v4 206 词表 5 点温度扫描**（`ft_maestro`、seed 1337、free 条件）：`T = 0.8..1.2` 时验证 NLL 恒为 **1.1820**；调内率 0.902 → 0.843 与音高类熵 0.725 → 0.862 单调偏移，同起音不协和率从 0.011 升至 **0.074**（`T = 1.1`），`T = 1.2` 回落至 0.061。可跟踪汇总见 [v4_temp_sweep_summary.json](05_tuning/evidence/v4_temp_sweep_summary.json)，解读见 [05 调优](05_tuning/README.md)。

## 这一版应如何讲

- **v4 冻结对照**包含两个训练初始化和两种节奏条件。同一节奏条件下，微调权重的同起音不协和比例较低。这个指标只覆盖同一个时点新起音的特定音程。 [冻结指标](05_tuning/evidence/frozen_v4/summary.json)
- **四小节原型**包含三首开发曲、每首两个种子。已收到的反馈没有显示旧骨架与分段解码之间有明确偏好。单次密度上限改变 2/6 对 MIDI，旋律音高走向和句尾仍待解决。 [原型反馈](../docs/archive/PILOT_FEEDBACK_2026-11-30.md)
- **固定动机提示原型（开发原型）**在四小节试点之后，对三首开发曲各两个种子使用人工确认的旋律候选，做强度固定为 1.0 的软提示；这是「给定动机后的受控续写」，不证明算法能自动提取新曲旋律，也没有独立听评支持音乐性结论。 [动机提示记录](../docs/archive/MOTIF_GUIDANCE_2026-11-30.md)
- **旋律候选诊断**只检查三首开发前奏。先由组员核对候选声部，才决定是否继续做旋律条件试验。 [诊断记录](../docs/archive/MELODY_NEXT_DECISION_2026-11-30.md)

## 获取交付包

从 GitHub 取 v4-clean 分支，完整检出可同时取得已有目标 MIDI。以下命令从你准备放置项目的目录执行；课程文档在 `course-project-guide/`，运行代码时以仓库根目录为准。

```powershell
git clone --branch v4-clean --single-branch https://github.com/Zfcmomo/AI-generating-music.git AI-generating-music-course
Set-Location .\AI-generating-music-course
```

本地整理版的 `local_audio/README.md` 可打开 v4、四小节原型、密度与旋律诊断的原始试听件。对外分支提供可播放的合成 WAV 和真实实验的重建步骤。

## 四人准备顺序

1. **成员 A（文献与符号表征）**：照 `01` 核对引文、年份口径与评估框架，负责 `events.py`/`tokenizer.py`/`baselines.py` 表征编码验证与 `deploy/listening-results/` 盲听收集工具。
2. **成员 B（数据工程与音频 I/O）**：照 `02` 核对双语料清洗、206 词表裁剪、划分边界与移调增广，负责 `midi_io.py`/`dataset.py` 与 `audio.py`/`piano_audio.py` 离线音频渲染。
3. **成员 C（模型构建与训练实验）**：照 `03` 与 `05` 训练日志复现训练检查，负责 `model.py`/`train.py`/云端训练包，解释架构、时值损失屏蔽、早停与迁移/移调两组训练期实验。
4. **成员 D（受控解码与效果评估）**：照 `04` 与 `05` 冻结证据复现受控解码与 26 维评估，负责 `sampling.py`/`plan.py`/`metrics/` 与 110 项测试验收，讲解状态机、温度解耦、固定骨架、2×2 消融、案例试听与失败边界。

按本人实际完成的设计、实现、复现或分析填[交付记录](TEAM_CHECKLIST.md)（完整源码、配置、脚本与测试文件归属表均列于该文档）。课程截图要求约 20 分钟分工讲解、另有 2–3 分钟讨论，组内建议预留 21 分钟给四人。每人技术报告不少于 3000 字且以本人工作为主。幻灯片和代码在讲解前一天提交，技术报告在最后一次课前提交。课堂日期和模型年份的评分口径以老师公布为准。

## 文件配置

可运行代码、配置、测试、公开采样音源都在**仓库根目录** [../](../)：`src/`、`configs/`、`scripts/`、`tests/`、`assets/soundfonts/`。本课程包不再复制一套 `04_implementation/project/`，根目录即唯一事实来源，所有命令都从根目录执行。

技术主文档只保留在 **`../docs/`（单一事实来源，Single Source of Truth，见 [文档索引](../docs/README.md)）**：主文档为 `ARCHITECTURE.md`、`REFACTOR_PLAN.md`、`EVALUATION.md`、`RESULTS.md`、`PROGRESS.md`，阶段试点反馈与交接记录归档在 `../docs/archive/`。`course-project-guide/` 只放各阶段指南、数据与运行证据、演示和验收材料；正文引用上述文档时直接链接到 `../docs/`，不再在课程包内保存副本。

两份 v4 权重各约 32.6 MB、合计约 65 MB，**不提交到 Git**。GitHub 检出后从根目录运行 `python scripts/restore_checkpoints.py`，默认按 [分片清单](../assets/checkpoint_parts/manifest.json) 校验或拼装本地分片；GitHub 版没有分片时，用 `--release-url`（或环境变量 `MUSICGEN_CHECKPOINT_URL`）从 Release 下载 `<name>_best.pt` 后再校验。本地整理版若已放好完整文件或分片，该命令会校验现有权重而不覆盖。本目录内另有自行构造 MIDI 的短训练音频，可离线播放。

目标语料已位于仓库的 `Classical Piano Midi Music/midi_songs/`，可通过 [数据指南](02_data/README.md) 重建；MAESTRO 从官网获取。本包的历史听评收录实验记录、指标及映射，课堂原曲和旧版音频从组内原工作区取用或本地重建。历史证据保留其当时的环境与路径表述，执行以各节 README 的新路径为准。另有 [独立检出验证记录](04_implementation/VERIFICATION.md)。
