# AI 钢琴续写课程项目交接包（v5-pop909）

本项目研究给定一段钢琴前奏，使用 **REMI 206 词表事件序列 + 2.70M Decoder-only Transformer** 进行**纯自由解码续写**。核心路线为 **POP909（909 首真实节拍对齐 + CC64 延音展开）全事件监督预训练 → VGM-92（`64/10/18` 主切分与 `74/9/9` 复核切分）低学习率密验证微调 → 5 解码种子纯自由解码配对评测**。

五个目录按课程要求组织，每节 README 均包含证据入口、组员步骤与交付清单；技术正文统一由仓库根部 [docs/](../docs/README.md) 维护单一事实来源。

| 环节 | 先读 | 组员要完成的材料 |
|---|---|---|
| 01 论文阅读 | [阅读与引用指南](01_literature/README.md) | 文献对照表（REMI / Music Transformer / POP909 / NotaGen / 评估综述）、MIDI→REMI 示例 |
| 02 数据集选取／制作 | [数据说明与重建](02_data/README.md) | POP909 节拍对齐与 CC64 数据卡、VGM-92 双切分与延续性审计、0 泄露核查 |
| 03 模型构建 | [模型与训练路径](03_model/README.md) | 2.70M 架构与解码流程图、全事件监督预训练与 `lr=1e-4` 密验证训练曲线 |
| 04 代码编写 | [复现与验收](04_implementation/README.md) | 独立环境冒烟与 `124 passed, 1 skipped` 测试验收、v5 权重还原、离线 A/B 试听件 |
| 05 参数调优 | [实验比较与结论](05_tuning/README.md) | `64/10/18` 主线 5 种子对照、`74/9/9` 2×2 移调双刃剑、26 维验证与 `FF3` 惩罚窗治理 |

## 快速导航：v5-pop909 权威结论与核心证据

- **POP909 真实节拍对齐 + CC64 延音展开**（909 首，0 失败，5,252,677 token）：1/16 网格命中率中位由 **2.08% → 97.65%**，截断极短音压至 **2.29%**，实现无需任何时值屏蔽补丁的全事件联合监督预训练。见 [POP909 清单](02_data/v5_pop909_audit/pop909_manifest.json)。
- **VGM-92 原曲延续性审计**（92 首全量）：真实接缝 `|log2|` 中位 **0.258**（p90=0.860），硬复制末 2 小节模板的完整小节一致率均值仅 **0.444**，稀疏前奏占 **7.6%**——数据实证确立纯自由解码协议。见 [延续性审计](02_data/v5_pop909_audit/vgm92_continuity_audit.md)。
- **主线 `64/10/18`（18 首 test × 5 种子纯自由解码）**：`ft_pop909_t18_aug6 vs scratch_t18_aug6` 在调内音比例上 **0.866 vs 0.771**（17 胜 1 负，`p_sign = p_perm = 0.0001`）；双敏感性复核下撞音率均全面显著（剔除 `FF4` 候选重曲后 **0.038 vs 0.080**，`p_perm = 0.0002`；微调关闭移调 `ft_pop909_t18_aug0` 全 18 曲 **0.044 vs 0.081**，`p_perm = 0.0024`）。见 [64/10/18 汇总](05_tuning/evidence/v5_multiseed_test18/summary.md) · [aug=0 复核](05_tuning/evidence/v5_multiseed_test18/aug0_summary.md)。
- **复核 `74/9/9` 完整 2×2 消融（移调增广双刃剑）**：小语料从零训练开启 ±6 移调虽降 val NLL（1.5143 → 1.4025），却使自由解码 `in_key_ratio` 显著跌落（0.844 → 0.766，`p_perm = 0.0078`）；POP909 预训练在无移调下使 `clash_rate` **9/9 全胜**（0.040 vs 0.073，`p_perm = 0.0039`）。见 [74/9/9 汇总](05_tuning/evidence/v5_multiseed_74/summary.md)。
- **26 维零机械复读验证与 `FF3` 惩罚窗治理**：`ft_pop909_t18_aug6` 26 项指标 0 告警（`repetition_rate = 0.023`，`novelty = 0.977`）；重复惩罚窗由 `64 → 192`（`rep_penalty=1.05`）将 `FF3` 尾段同音连击从 7 降至 4 且 `in_key` 升至 0.8893。见 [05 调优说明](05_tuning/README.md) 与 [docs/RESULTS.md](../docs/RESULTS.md)。
- **课程群匿名三轨盲听封存实测**（16 位听众 × 4 曲 = 64 次判断，见 [reports/bws_archive_20261213_1439/盲听测评结果-封存.md](../reports/bws_archive_20261213_1439/盲听测评结果-封存.md)）：微调模型多选认可率 **59.4%（38/64）** 近乎追平人类原曲 **62.5%（40/64）**，显著优于从零基线 **21.9%（14/64，`p=0.0034`）**；单选“最喜欢”呈 2:2 逐曲分裂（抒情曲 `ff8-lfp`、`sandy` 微调领先，高密战斗曲 `ff4-fight1` 与 3/4 拍 `waltz_de_choco` 原曲领先）。
- **离线 A/B 速听演示**：[04_implementation/demo/README.md](04_implementation/demo/README.md) 收录 8 步冒烟 WAV 及 4 首真实 v5 纯自由解码 A/B 对比 WAV（主交付模型 `ft_pop909_t18_aug6` vs `scratch_t18_aug6`：`ff4-fight1`、`ff8-lfp`、`FF3_Third_Phase_Final`、`waltz_de_choco`）。

## 获取仓库

直接从 GitHub 克隆 `main` 主分支（与 `v5-pop909` 一致），完整检出即包含目标语料 `Classical Piano Midi Music/midi_songs/`、全部代码测试、盲听封存归档与实验证据：

```powershell
git clone https://github.com/Zfcmomo/AI-generating-music.git AI-generating-music-course
Set-Location .\AI-generating-music-course
```

## 第 18 组：17 页主讲 + 5 页附录 / 20 分钟四人分工

课程汇报严格按 **17 页主讲 + 5 页附录、20 分钟**（另留 2–3 分钟课堂讨论）组织，第 18 组 4 位成员按「机制 → 对应源码/测试 → 对应实验证据」形成完整闭环，且仓库全部源码、配置、脚本、测试均 **100% 零重叠、零遗漏归属**：

| 成员 | 汇报页码与时长 | 对应环节 | 核心职责 |
|---|---|---|---|
| **熊煊鹏**（文献、符号表征与盲听收集） | **S1–S4（4.5 min）** | `01_literature` + 表征/基线与盲听后端 | 文献选型与年份口径、206 词表 REMI/TSD 编解码、统计基线、OBS/Pages 盲听收集系统 |
| **余嘉梁**（数据工程、POP909 对齐与音频 I/O） | **S5–S7（4.5 min）** | `02_data` + MIDI/POP909 对齐与音频渲染 | POP909 `beat_midi.txt` 强拍对齐与 CC64 延音展开、VGM-92 双切分与延续性审计、离线加法/SF2 渲染 |
| **贺正高**（模型构建、全事件监督预训练与云端训练） | **S8–S11（5.0 min）** | `03_model` + `05_tuning` 训练曲线与云端流水线 | 2.70M Transformer、全事件监督预训练、`lr=1e-4` 密验证微调、ModelArts T4 一键包与 4 份权重还原 |
| **周付超**（受控解码、多随机种子评估、盲听分析与交付） | **S12–S17（6.0 min）** | `04_implementation` + `05_tuning` 评测、治理与试听 | 完整小节切缝与状态机受控解码、5 种子防伪重复配对检验、双敏感性复核、26 维验证、16 人盲听拆解、`FF3` 惩罚窗治理与 A/B 试听 |

详细到每一个代码/配置/脚本/测试文件的归属总表与个人交付核对表见 [TEAM_CHECKLIST.md](TEAM_CHECKLIST.md)；完整 17 页主讲 + 5 页附录 / 20 分钟逐页汇报大纲见 [PRESENTATION_OUTLINE_V5.md](PRESENTATION_OUTLINE_V5.md)。每人技术报告不少于 3,000 字且以本人负责模块与实跑分析为主。

## 文件配置与权重获取

- **单一事实来源**：可运行代码、配置、测试与 SoundFont 仅存于仓库根目录（`src/`、`configs/`、`scripts/`、`tests/`、`assets/`）；技术正文仅存于 [../docs/](../docs/README.md)，本目录直接链接引用，不保留副本。
- **4 份核心主线 v5 权重**：`pop909_pretrain`、`ft_pop909_t18_aug6`（对外主交付模型）、`ft_pop909_t18_aug0`、`scratch_t18_aug6` 各约 32.6 MB，不直接入 Git，其字节数与 SHA-256 记录于 [assets/checkpoint_parts/manifest.json](../assets/checkpoint_parts/manifest.json)。执行 `python scripts/restore_checkpoints.py` 可校验本地权重、拼装分片或经 `--release-url` 从 Release 下载校验。Stage 1–2 拓展消融（`scratch_t18_aug0`、`pop909_pretrain_keynorm`、`ft_pop909_t18_keynorm`）提供独立 YAML 配方，可通过 `scripts/train.py` 或 `deploy/run_t4_extra.sh` 完整复现。
- **独立环境验证记录**：见 [04_implementation/VERIFICATION.md](04_implementation/VERIFICATION.md)。
