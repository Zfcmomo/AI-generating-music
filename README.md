# 小样本跨域符号钢琴续写（AI Music Generation）

> 给定一段约 **8 秒（完整小节边界）的钢琴前奏**，基于 **REMI 206 词表事件序列 + 2.70M LLaMA 风格 Decoder-only Transformer**，以语法受控自回归方式续写后续约 **12 秒** 钢琴乐句。  
> 核心路线：**POP909（909 首，经真实节拍对齐与 CC64 延音展开）全事件联合监督预训练 → VGM-92（92 首游戏钢琴改编，`64/10/18` 主切分）低学习率早停微调**；单卡峰值显存 **1.35–1.38 GB**（2 GB 显存即可训练），配套 **5 随机种子配对统计评测**、**26 维多样性验证**、**冻结权重解码扫描**与 **16 人匿名三轨盲听封存实证**。

[免配环境 30 秒速览](#快速开始) · [核心实验与盲听结果](#核心实验与盲听结果) · [设计要点](#设计要点) · [仓库结构](#仓库结构) · [完整技术文档](docs/README.md)

---

## 核心实验与盲听结果

### 1. 主线客观评测（`64/10/18` × 5 种子）与 16 人匿名盲听总览

统一锁定未调优默认采样参数（`T=1.0, top_k=40, top_p=0.95, rep_pen=1.05, rep_window=64`），在 18 首独立测试曲 × 5 解码种子（90 次/模型）以及 16 位听众 × 4 首零重合曲（64 次匿名三轨判断）上实测：

| 系统 | 音符密度<br>（音/小节） | 调内音比例 ↑<br>（`in_key`） | 同起音撞音率 ↓<br>（`clash`） | 盲听认可率 ↑<br>（多选“不错”） | 盲听最喜欢 ↑<br>（单选占比） |
|---|---:|---:|---:|---:|---:|
| **人类原曲（参考上限）** | 13.34 | 87.9% | 3.7% | **62.5%** (40/64) | **45.3%** (29/64) |
| **POP909 预训练 + 微调（主模型 `ft_pop909_t18_aug6`）** | **13.01** | **86.6%**（17 胜 1 负，`p=0.0001`） | **5.2%**（16 胜 2 负，`p_sign=0.0013`；剔除同主题离群曲后 **3.8%**, `p=0.0002`） | **59.4%** (38/64)<br>近追原曲（`p=0.549`） | **35.9%** (23/64)<br>抒情两曲反超原曲 |
| **从零训练基线（`scratch_t18_aug6`）** | 13.41 | 77.1% | 8.1% | 21.9% (14/64) | 18.8% (12/64) |

![64/10/18 六模型 5 种子横向评测与 18 曲配对对比](course-project-guide/05_tuning/figures/fig4_v5_multiseed_main.png)

![ff4-fight1 撞音对比与 ff8-lfp 稀疏前奏自然续写钢琴卷帘](course-project-guide/05_tuning/figures/fig5_v5_case_and_failure.png)

### 2. 四项关键实证发现

- **源域真实节拍对齐 + CC64 延音展开是迁移前提**：POP909（909 首，525 万词元，0 失败）经 `beat_midi.txt` 强拍锚定后，1/16 网格贴合率中位数由 **2.08% 跃升至 97.65%**；展开 CC64 延音踏板后，1 格极短音占比由 **34.5% 降至 21.9%**（截断极短音仅 **2.29%**），使预训练与微调可统一采用标准全事件交叉熵联合监督（4,000 步 pretrain val NLL **1.1956** → 微调 125 步 **1.0598**，较从零 `1.4504` 净降 **0.391 nats**）。
- **移调增广双刃剑 & C/Am 调性归一化听感权衡**：无预训练时开启 ±6 移调虽能压低验证 NLL（`1.600 → 1.450`），却使生成调内音比例反跌 **3.6 pp**（`80.7% → 77.1%`，Bootstrap 95% CI < 0；`74/9/9` 复核切分同向显著 `p_perm=0.0078`）。进一步引入零泄露 C/Am 调性归一化（`ft_pop909_t18_keynorm`，仅由 8s 前奏估调，0 音符越界）虽在微调模型中取得最高客观指标（`in_key 90.6%`、`clash 3.6%`），但 18 曲人工听审偏保守单调，因此主模型选用更自然均衡的 **`ft_pop909_t18_aug6`**。
- **冻结权重下的独立解码调控（810 次扫描 + 惩罚窗治理）**：冻结主模型权重扫描 `T ∈ [0.8, 1.2]` 呈严格单调权衡（`in_key 90.2% → 79.3%`，撞音增至 3.1 倍），**`T=0.9`** 达 **90/90** 完整时长达标；另一组独立配对实验验证自然小节收尾插件（`stop_at_bar_after`）可将完整小节收束率由 **6.7% 提至 100%** 且无指标损耗；保持 `rep_penalty=1.05` 将惩罚窗由 `64` 扩至 `192` 可显著缓解高密曲 `FF3` 与 `waltz` 尾段同音重复。
- **16 人匿名三轨盲听与 2:2 逐曲分裂**：整体多选认可率上，微调模型（**59.4%**）与人类原曲（**62.5%**）无显著差异（`p=0.549`），按听者配对显著击败从零基线（**12 胜 1 负 3 平，`p=0.0034`**）；单选“最喜欢”呈 **2:2 逐曲分裂**——柔和/稀疏 4/4 抒情曲 `ff8-lfp`（9:2）与 `sandy`（9:5）微调反超原曲，而高密战斗曲 `ff4-fight1`（4:11，缺戏剧高潮）与 3/4 拍圆舞曲 `waltz_de_choco`（1:11，源域 3/4 拍仅占 3.2%）由原曲领先，清晰勾勒出轻量模型的真实能力边界。

> **结果边界声明**：92 首目标语料规模有限，客观统计衡量调性、和声、节奏与接缝行为，**不直接等同于主观审美或长曲式构思能力**。详细统计、26 维防机械循环验证（`repetition_rate = 0.023`，0 项告警）与局限分析见 [docs/RESULTS.md](docs/RESULTS.md)。

### 3. 实证图表与归档证据导航

- **全部 8 张 300 DPI 中文实证图**：[figures/README.md](course-project-guide/05_tuning/figures/README.md)（含 [盲听整体图](course-project-guide/05_tuning/figures/fig7_v5_blind_overall.png) · [盲听逐曲 2:2 拆解图](course-project-guide/05_tuning/figures/fig8_v5_blind_by_piece.png)）
- **16 人匿名盲听封存归档**：[reports/bws_archive_20261213_1439/盲听测评结果-封存.md](reports/bws_archive_20261213_1439/盲听测评结果-封存.md)（含 16 份原始提交 JSON 与统计图）
- **多随机种子评测报告**：[64/10/18 主线汇总](course-project-guide/05_tuning/evidence/v5_multiseed_test18/summary.md) · [无移调复核](course-project-guide/05_tuning/evidence/v5_multiseed_test18/aug0_summary.md) · [零样本拆解](course-project-guide/05_tuning/evidence/v5_multiseed_test18/zeroshot_summary.md) · [C/Am 调性归一化](course-project-guide/05_tuning/evidence/v5_multiseed_test18/keynorm_summary.md) · [5 种子 810 次扫温](course-project-guide/05_tuning/evidence/v5_temp_sweep/multiseed_decoding_sweep.md) · [74/9/9 2×2 消融](course-project-guide/05_tuning/evidence/v5_multiseed_74/summary.md)
- **训练日志与双轴曲线**：[POP909 预训练](course-project-guide/05_tuning/evidence/runs/pop909_pretrain/curves.png) · [主模型微调 `ft_pop909_t18_aug6`](course-project-guide/05_tuning/evidence/runs/ft_pop909_t18_aug6/curves.png) · [从零基线 `scratch_t18_aug6`](course-project-guide/05_tuning/evidence/runs/scratch_t18_aug6/curves.png) · [全部 11 组运行归档](course-project-guide/05_tuning/evidence/runs/)

---

## 快速开始

### 免配环境 30 秒速览（无需安装，直接试听）

仓库内置统一开源真钢琴音色（`florestan-subset.sf2`）与同曲统一峰值增益渲染的 4 首 A/B 对比 WAV（A = 从零训练基线，B = POP909 微调主模型），可直接下载试听：

- [`01_ff4-fight1_AB速听对比_A从零_B微调.wav`](course-project-guide/04_implementation/demo/v5_samples/01_ff4-fight1_AB速听对比_A从零_B微调.wav)（高密战斗曲，撞音 8.2% → 0.0%）
- [`02_ff8-lfp_AB速听对比_A从零_B微调.wav`](course-project-guide/04_implementation/demo/v5_samples/02_ff8-lfp_AB速听对比_A从零_B微调.wav)（稀疏抒情前奏，盲听微调 9:2 反超原曲）
- [`03_FF3_Third_Phase_Final_(Piano)_AB速听对比_A从零_B微调.wav`](course-project-guide/04_implementation/demo/v5_samples/03_FF3_Third_Phase_Final_%28Piano%29_AB速听对比_A从零_B微调.wav)（快曲与重复惩罚窗案例）
- [`04_waltz_de_choco_AB速听对比_A从零_B微调.wav`](course-project-guide/04_implementation/demo/v5_samples/04_waltz_de_choco_AB速听对比_A从零_B微调.wav)（3/4 拍圆舞曲边界案例）
- 音频元数据与盲听封存报告：[试听清单](course-project-guide/04_implementation/demo/README.md) · [16 人盲听测评结果封存](reports/bws_archive_20261213_1439/盲听测评结果-封存.md)

### 本地环境安装与运行

已验证环境：**Python 3.9–3.12**、**PyTorch 2.0.1+cu118**。CPU 可完成单元测试、合成数据冒烟与推理生成；正式训练建议使用 CUDA GPU。

```powershell
git clone https://github.com/Zfcmomo/AI-generating-music.git
Set-Location .\AI-generating-music

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"           # 或 pip install -r requirements.txt
```

**1) 运行完整单元测试（实测 `124 passed, 1 skipped`）**

```powershell
python -m pytest -q
```

**2) 纯 CPU 最小端到端冒烟（10 首合成数据、8 个优化步）**

```powershell
python scripts/make_demo_midis.py --out data/demo_raw
python scripts/prepare_data.py --config configs/course_smoke.yaml
python scripts/train.py --config configs/course_smoke.yaml
python scripts/generate.py --checkpoint runs/course_smoke/checkpoints/best.pt --data data/demo_processed --out reports/course_smoke --n 1
```

**3) 完整主线复现（POP909 预训练 → `64/10/18` 微调与从零对照 → 5 种子评测）**

```powershell
python scripts/prepare_pop909.py --config configs/remi_pop909_pretrain.yaml
python scripts/prepare_data.py --config configs/remi_small_test18.yaml
python scripts/train.py --config configs/remi_pop909_pretrain.yaml --out runs/pop909_pretrain
python scripts/train.py --config configs/remi_ft_pop909_t18.yaml --init-from runs/pop909_pretrain/checkpoints/best.pt
python scripts/train.py --config configs/remi_small_test18.yaml --out runs/scratch_t18_aug6 --override data.transpose_aug=6 train.max_steps=800 train.eval_every=25 train.patience=12
python scripts/eval_multiseed.py --models scratch_t18_aug6=runs/scratch_t18_aug6/checkpoints/best.pt ft_pop909_t18_aug6=runs/ft_pop909_t18_aug6/checkpoints/best.pt --data data/processed_v5_test18 --seeds 1337,2024,3407,42,777 --out reports/multiseed_v5_test18
```

- **可选真钢琴音频渲染**：`pip install -e ".[audio]"`（或 `requirements-audio.txt`），SoundFont 许可见 [assets/soundfonts/README.md](assets/soundfonts/README.md)。
- **预训练/微调权重获取**：4 份主线 checkpoint（各 ~32.6 MB）不直接入 Git，其 SHA-256 清单记录于 [assets/checkpoint_parts/manifest.json](assets/checkpoint_parts/manifest.json)；可用 `python scripts/restore_checkpoints.py` 校验本地权重、拼装分片或经 `--release-url` 下载复验。云端 ModelArts T4 一键复现流程见 [deploy/README.md](deploy/README.md)。

---

## 领域说明：流行钢琴编配（POP909）→ 游戏钢琴改编（VGM-92）

> 目标语料目录仍沿用上游路径名 `Classical Piano Midi Music/midi_songs/` 以兼容既有脚本与配置，但目录中的 **92 首曲目并非古典钢琴录音**，而是 **JRPG / 视频游戏钢琴改编（VGM Piano）**（《最终幻想》《王国之心》《塞尔达》《宝可梦》等）。

本项目的跨域迁移设置为：**POP909（909 首乐谱节拍对齐的流行钢琴编配）→ VGM-92（92 首旋律驱动的游戏钢琴改编）**。两者在织体形态（清晰右手主旋律 + 左手伴奏、显式乐谱节拍语义与 CC64 延音）上高度同构，因此全事件联合监督预训练能够有效迁移到极小目标语料。详情见 [数据说明文档](course-project-guide/02_data/README.md)。

---

## 设计要点

| 层 | 做法 | 原因 |
|---|---|---|
| 源域对齐 | POP909 `beat_midi.txt` 强拍锚定 + CC64 延音展开 + 空小节压缩 | 1/16 网格贴合中位数由 2.08% 升至 97.65%，截断极短音压至 2.29%，对齐源域与目标域乐谱语义 |
| 表示与词表 | **REMI 206 词表**：`Bar / Position / Pitch / Velocity(8 档) / Duration(1–64 格) / TimeSig`，省略 Tempo | 显式小节与拍位便于学习节奏与和声；POP909 与 VGM-92 词表 100% 逐词元同构 |
| 模型架构 | 6 层 Decoder-only，d=192，6 头，Pre-Norm RMSNorm + RoPE + SwiGLU + 权重共享 = **2,696,256 参数** | 适配小样本与 2 GB 显存（峰值 1.35–1.38 GB），兼顾表达力与防过拟合 |
| 迁移训练 | 全事件联合监督预训练（4,000 步）+ 低学习率密验证早停微调（`lr=1e-4, eval_every=25`） | 精准捕获小语料微调 50–125 步泛化谷底，避免快速过拟合 |
| 受控解码 | 完整小节边界切前奏 + 零参数 REMI 语法状态机 + 滑动重复惩罚窗 + 可选自然小节收尾 | 不预设外部节奏模板，保证 100% 合法 MIDI 且保留自然段落发展 |
| 评估与统计 | `64/10/18` 主切分 × 5 种子逐曲聚合配对检验 + 26 维多样性验证 + 16 人匿名三轨盲听 | 避免单种子高方差与同曲伪重复，结合客观统计与真实人耳互证能力边界 |

---

## 仓库结构

```text
configs/                10 份可复现 YAML 配置（预训练、主线 64/10/18、74/9/9 复核与 Keynorm 消融）
src/musicgen/           MIDI/POP909 对齐、REMI/TSD 分词、LLaMA Transformer、语法状态机、26 维评测与音频渲染
scripts/                数据准备、训练、多随机种子评测、扫温、图表绘制与三轨盲听工具（见 scripts/README.md）
tests/                  14 个测试模块（124 passed, 1 skipped）
docs/                   技术文档单一事实来源（架构、评估、实验结果与演进记录）
reports/
  └── bws_archive_20261213_1439/   16 人课程群匿名三轨盲听封存报告、统计图与 16 份原始 JSON
course-project-guide/   分阶段复现指南、审计清单、8 张 300 DPI 中文实证图与 4 首离线 A/B 速听 WAV
assets/                 公开钢琴 SoundFont 与主线权重 SHA-256 清单（checkpoint_parts/manifest.json）
deploy/                 云端 T4 训练打包脚本与盲听收集后端
legacy/                 早期原型归档（main.ipynb、music.mid），不参与当前流程
```

---

## 文档索引

- [技术文档总览](docs/README.md) · [系统架构与数据流](docs/ARCHITECTURE.md) · [评估体系](docs/EVALUATION.md) · [完整实验结果](docs/RESULTS.md)
- [分阶段复现与证据导航](course-project-guide/README.md) · [脚本分类索引](scripts/README.md) · [云端 T4 运行说明](deploy/README.md)

## License 与数据集声明

- **代码与文档**：MIT，见 [LICENSE](LICENSE)。
- **92 首 VGM 钢琴 MIDI**：仅用于学术研究与非商业用途；底层音乐作品版权归各自权利人，不随 MIT 授权。来源为公开教育数据集镜像（Skuldur/Classical-Piano-Composer），核对与许可说明见 [数据指南](course-project-guide/02_data/README.md)。
- **POP909**：不随仓库分发，使用需遵守其上游学术研究许可（Wang et al., ISMIR 2020）。
- **SoundFont**：遵循上游许可，见 [assets/soundfonts/README.md](assets/soundfonts/README.md)。
