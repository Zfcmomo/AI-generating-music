# AI Music Generation（v5-pop909）

> 给定一段钢琴前奏，用 **REMI 事件流 + decoder-only Transformer** 进行**纯自由解码续写**。
> 目标语料 92 首 VGM 钢琴改编、模型 2.70M 参数，单卡 2GB 显存即可训练；以 **POP909（909 首，经 `beat_midi.txt` 精确节拍对齐 + CC64 延音展开）全事件监督预训练 → VGM-92 `64/10/18` 主切分微调**为核心路线，并配套 **5 解码种子纯自由解码配对评测**、26 维多样性验证、重复惩罚窗治理与离线试听工具。

本仓库同时是课程项目的完整交付包。课程材料从 [课程项目指南](course-project-guide/README.md) 进入；想直接跑代码，跳到 [环境与快速开始](#环境与快速开始)。

## v5-pop909 核心结果（当前对外唯一口径）

- **POP909 真实节拍对齐与全事件监督预训练**：909 首（`727/91/91`，5,252,677 token，1,486,001 音符，0 失败）经 `beat_midi.txt` 强拍锚定后，1/16 网格命中率中位数由 **2.08% 跃升至 97.65%**（均值 30.04% → 94.18%）；启用 CC64 延音踏板展开后，截断极短音（`<1/16` 格）仅 **2.29%**。预训练采用**全 206 词表事件联合监督**（`mask_token_types: []`，4,000 步，best val NLL **1.1956 @ step 3750**），彻底无需任何时值损失屏蔽补丁。详见 [POP909 清单](course-project-guide/02_data/v5_pop909_audit/pop909_manifest.json)。
- **主线 `64/10/18` 扩大测试集（18 首 test × 5 种子 = 90 试验/模型，完整 6 模型阶梯，纯自由解码，无伪重复）**：
  - `ft_pop909_t18_aug6`（best val NLL **1.0598 @ step 125**，test NLL **1.2195**）vs `scratch_t18_aug6`（best val NLL **1.4504 @ step 750**，test NLL **1.5109**）：
    - **调内音比例 `in_key_ratio`**：**0.866 vs 0.771**（+0.095，真曲 0.879；逐曲 **17 胜 1 负**，`p_sign = 0.0001`，`p_perm = 0.0001`，95% CI `[+0.0678, +0.1233]`）。
    - **同起音撞音率 `clash_rate`**：全 18 曲 **0.052 vs 0.081**（真曲 0.037；逐曲 **16 胜 2 负**，`p_sign = 0.0013`，`p_perm = 0.0558`）。
    - **完整 2×2 与双敏感性复核**：（1）剔除与训练集 `FF4` 存在 37.1% 窗口重合的离群曲 `ff4_piano_collections-main_theme`（N=17）后，`clash_rate` 为 **0.038 vs 0.080**（**16 胜 1 负**，`p_perm = 0.0002`）；（2）补齐 `scratch_t18_aug0` 后，无移调纯预训练 `ft_t18_aug0 vs scratch_t18_aug0` 在全 18 曲上实现调内 **0.877 vs 0.807**（**16 胜 2 负**，`p_perm = 0.0003`）、撞音 **0.044 vs 0.091**（**17 胜 1 负**，`p_perm = 0.0013`）且密度 MAE 最优（**2.111**）；（3）未微调 `pop909_zeroshot` 密度暴涨至 **17.75 音/小节**（MAE 4.731）、接缝跳变 0.833 且覆盖率跌至 88.9%，证伪「零样本即可替代微调」。
  - **C/Am 调性归一化（`ft_pop909_t18_keynorm`）——诊断性破局与听感双面洞见**：严格仅由 8s 前奏估计移调量（0/20,712 音符越界）可将 `in_key` 进一步推至 **0.906**（vs `ft_aug6` `p_perm = 0.0046`）、`pc_js` 漂移降至 **0.236**（`p_perm = 0.0454`）、撞音压平真曲（**0.036 vs 0.037**）；但同步 18 曲全听复核发现，其 `in_key` 反超真曲（0.879）、`pc_ent` 降至 0.787，且在前奏估调相关度偏低的曲目上（如 `Ff7-One_Winged` corr=0.586 单音简化、`sobf` corr=0.595 尾段爆密）出现听感波动。因此**对外主交付模型仍统一锁定更均衡稳妥的 `ft_pop909_t18_aug6`（推荐推理：`T=0.9` + 优雅小节收尾）**，与 `demo/v5_samples/` 及 `case_study/` 100% 对齐；`keynorm` 作为直击移调双刃剑的研究深度诊断与“代理指标高 ≠ 听感必然全面更优”的实证案例。
  - **冻结权重 5 种子解码扫描（9 组 × 18 曲 × 5 种子 = 810 次试验）**：全局温度 `T ∈ [0.8, 1.2]` 100% 严格单调（`in_key 0.902→0.793`、`clash 0.023→0.072`），**`T=0.9`** 达 90/90 全覆盖与人曲匹配甜点；小节边界优雅收尾将完整小节收束率由 **6/90（6.7%）拉至 90/90（100%）**且 12s 指标逐位零损；同时 5 种子复核如实纠偏了单种子分类型控温假象（`T_struct=0.85` 稳定提 `groove +0.028 p=0.010`，代价为密度变稀 `−3.52 p=0.0004`）。
  - **26 维多样性与零机械复读验证**：`ft_pop909_t18_aug6` 0 项失效告警，`repetition_rate` 仅 **0.023**（真曲 0.308）、`novelty` **0.977**、`motif_reuse` **0.791**，证明调性提升并非靠复读换取。
- **复核切分 `74/9/9` 完整 2×2 消融（移调增广双刃剑发现）**：纯从零训练开启 ±6 移调（`scratch_aug6 vs scratch_aug0`）虽降低验证 NLL（1.5143 → 1.4025），却在自由解码中显著破坏调性（`in_key_ratio` **0.844 → 0.766**，1 胜 8 负，`p_perm = 0.0078`；`clash_rate` **0.073 → 0.099**）；而 POP909 预训练在无移调下对 `scratch_aug0` 实现 `clash_rate` **9/9 全胜**（0.040 vs 0.073，`p_perm = 0.0039`），且接缝跳变同步收窄（0.653 vs 0.804，8/9 胜，`p_sign = 0.0391`）。
- **尾部重复惩罚窗治理（`FF3` 案例）**：将重复惩罚窗由 `64` 扩至 `192`（保持 `rep_penalty=1.05`）可将典型卡顿曲 `FF3_Third_Phase_Final_(Piano)` 的尾段最大同音连击从 **7 降至 4**、唯一音高数从 **11 增至 18**、`in_key` 由 **0.8125 升至 0.8893**，且在对照曲 `waltz_de_choco` 上无副作用；过度惩罚（`win=256, pen=1.10/1.15`）则会破坏调性与协和度。
- **课程群匿名三轨盲听封存实证（16 位听众 × 4 首零重合曲 = 64 次判断）**：在默认 `T=1.0` 下，微调模型 `ft_pop909_t18_aug6` 的“听起来不错”多选认可率达 **59.4%（38/64）**，近乎追平人类原曲 **62.5%（40/64，`p=0.549` 无显著差）**，显著击败从零基线 **21.9%（14/64，听者级配对 12 胜 1 负 3 平，`p=0.0034`）**；单选“最喜欢”呈 **2:2 逐曲分裂**（`ff8-lfp` 9:2、`sandy` 9:5 微调反超原曲；高密战斗曲 `ff4-fight1` 4:11 与 3/4 拍圆舞曲 `waltz_de_choco` 1:11 原曲领先）。原始 16 份 JSON、统计图与封存报告归档于 [reports/bws_archive_20261213_1439/盲听测评结果-封存.md](reports/bws_archive_20261213_1439/盲听测评结果-封存.md)。
- **测试套件**：`python -m pytest -q` 实测 **124 passed, 1 skipped**（跳过项为可选 `tinysoundfont` 音频渲染测试）。

> **结果边界声明**：92 首目标语料规模依然有限，客观指标衡量的是调性、和声、节奏与接缝行为，**不直接等同于主观好听或长曲式构思能力**。详细统计与边界见 [docs/RESULTS.md](docs/RESULTS.md) 与 [05 调优与实验证据](course-project-guide/05_tuning/README.md)。

### 核心训练曲线与证据导航

- **POP909 预训练曲线**：[pop909_pretrain/curves.png](course-project-guide/05_tuning/evidence/runs/pop909_pretrain/curves.png)（1.1956） · [pop909_pretrain_keynorm/curves.png](course-project-guide/05_tuning/evidence/runs/pop909_pretrain_keynorm/curves.png)（1.1520）
- **64/10/18 主线曲线**：[ft_pop909_t18_aug6/curves.png](course-project-guide/05_tuning/evidence/runs/ft_pop909_t18_aug6/curves.png) · [ft_pop909_t18_aug0/curves.png](course-project-guide/05_tuning/evidence/runs/ft_pop909_t18_aug0/curves.png) · [ft_pop909_t18_keynorm/curves.png](course-project-guide/05_tuning/evidence/runs/ft_pop909_t18_keynorm/curves.png) · [scratch_t18_aug6/curves.png](course-project-guide/05_tuning/evidence/runs/scratch_t18_aug6/curves.png) · [scratch_t18_aug0/curves.png](course-project-guide/05_tuning/evidence/runs/scratch_t18_aug0/curves.png)
- **多随机种子评测报告**：[64/10/18 主线汇总](course-project-guide/05_tuning/evidence/v5_multiseed_test18/summary.md) · [64/10/18 aug=0](course-project-guide/05_tuning/evidence/v5_multiseed_test18/aug0_summary.md) · [Zero-shot 拆解](course-project-guide/05_tuning/evidence/v5_multiseed_test18/zeroshot_summary.md) · [C/Am 调性归一化](course-project-guide/05_tuning/evidence/v5_multiseed_test18/keynorm_summary.md) · [5 种子 810 次解码扫描](course-project-guide/05_tuning/evidence/v5_temp_sweep/multiseed_decoding_sweep.md) · [74/9/9 2×2 消融](course-project-guide/05_tuning/evidence/v5_multiseed_74/summary.md)
- **离线 A/B 速听样例**：[course-project-guide/04_implementation/demo/README.md](course-project-guide/04_implementation/demo/README.md)

## 领域说明：流行钢琴编配（POP909）→ VGM 钢琴改编（VGM-92）

> **这是本项目最容易被误读的命名细节。** 目标语料目录仍沿用上游名称 `Classical Piano Midi Music/midi_songs/`，只是为了兼容既有路径、配置和脚本；目录里的 **92 首并不是古典钢琴录音**，而是 **JRPG / 视频游戏钢琴改编（VGM Piano）**，包括《最终幻想》《王国之心》《塞尔达》《宝可梦》等作品。

因此，本项目的迁移设置是：

**POP909（909 首乐谱节拍对齐的流行钢琴编配）→ VGM-92（92 首旋律驱动的游戏钢琴改编）**

两者在织体形态（右手清晰主旋律 + 左手伴奏织体、显式乐谱节拍与小节语义、CC64 踏板延音）上高度同构，因此可做**全事件联合监督预训练**并在**纯自由解码**下直接观察迁移增益。数据来源、许可与逐曲核对方式见 [02 数据指南](course-project-guide/02_data/README.md)。

## 课程项目指南（第 18 组）

课程交付按五个环节组织、由第 18 组 4 位成员（**熊煊鹏、余嘉梁、贺正高、周付超**）在 **17 页主讲 + 5 页附录 / 20 分钟**内分工汇报；每一节都有证据入口、组员步骤与交付清单。

| 环节 | 文档 | 内容 |
|---|---|---|
| 总览 | [课程项目指南](course-project-guide/README.md) | 交付结构、17 页主讲 + 5 页附录（20 分钟）四人分工与仓库权属 |
| 01 论文阅读 | [01_literature/README.md](course-project-guide/01_literature/README.md) | REMI、Music Transformer、NotaGen 与评估综述的对应关系 |
| 02 数据 | [02_data/README.md](course-project-guide/02_data/README.md) | POP909 真实节拍对齐与 CC64 展开、VGM-92 双切分与 0 泄露审计 |
| 03 模型 | [03_model/README.md](course-project-guide/03_model/README.md) | 206 词表 REMI、2.70M Transformer、全事件监督预训练与 `lr=1e-4` 密验证微调 |
| 04 实现 | [04_implementation/README.md](course-project-guide/04_implementation/README.md) | 环境安装、冒烟链路、v5 权重还原与纯自由解码复验 |
| 05 调优 | [05_tuning/README.md](course-project-guide/05_tuning/README.md) | 64/10/18 主线、74/9/9 2×2 消融、26 维验证与惩罚窗治理诊断 |
| 演示 | [04_implementation/demo/README.md](course-project-guide/04_implementation/demo/README.md) | 8 步合成冒烟演示 + `v5_samples/` 真实模型纯自由解码 A/B 速听 WAV |

**仓库根目录是代码、配置、测试与 SoundFont 的唯一事实来源**；所有命令都从根目录执行。

## 环境与快速开始

已验证环境：**Python 3.9–3.12**（实测 Python 3.9.13 / 3.12）、**PyTorch 2.0.1+cu118**。CPU 可完成合成数据冒烟与推理；正式训练建议使用 CUDA GPU。依赖声明见 [pyproject.toml](pyproject.toml) 与 [requirements.txt](requirements.txt)。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# 二选一：
pip install -e .                  # 可编辑安装；跑测试用 pip install -e ".[dev]"
pip install -r requirements.txt   # 安装运行与测试依赖

# 1) 单元测试（当前 124 passed, 1 skipped）
python -m pytest -q

# 2) 合成数据冒烟：10 首 fixture、8 个优化步，验证数据/训练/生成链路
python scripts/make_demo_midis.py --out data/demo_raw
python scripts/prepare_data.py --config configs/course_smoke.yaml
python scripts/train.py --config configs/course_smoke.yaml
python scripts/generate.py --checkpoint runs/course_smoke/checkpoints/best.pt --data data/demo_processed --out reports/course_smoke --n 1

# 3) v5-pop909 完整主流程（数据准备 → 预训练 → 64/10/18 微调与从零对照 → 5 种子自由解码评测）
python scripts/prepare_pop909.py --config configs/remi_pop909_pretrain.yaml
python scripts/prepare_data.py --config configs/remi_small_test18.yaml
python scripts/train.py --config configs/remi_pop909_pretrain.yaml --out runs/pop909_pretrain
python scripts/train.py --config configs/remi_ft_pop909_t18.yaml --init-from runs/pop909_pretrain/checkpoints/best.pt
python scripts/train.py --config configs/remi_small_test18.yaml --out runs/scratch_t18_aug6 --override data.transpose_aug=6 train.max_steps=800 train.eval_every=25 train.patience=12
python scripts/eval_multiseed.py --models scratch_t18_aug6=runs/scratch_t18_aug6/checkpoints/best.pt ft_pop909_t18_aug6=runs/ft_pop909_t18_aug6/checkpoints/best.pt --data data/processed_v5_test18 --seeds 1337,2024,3407,42,777 --out reports/multiseed_v5_test18
```

- 需要采样钢琴音色渲染时，安装可选依赖：`pip install -e ".[audio]"` 或 `pip install -r requirements-audio.txt`；公开采样 SoundFont 见 [assets/soundfonts/README.md](assets/soundfonts/README.md)。
- 直接复验已训练的 4 份核心主线 v5 checkpoint（`pop909_pretrain`、`ft_pop909_t18_aug6`、`ft_pop909_t18_aug0`、`scratch_t18_aug6`）时，见 [04 实现指南](course-project-guide/04_implementation/README.md#3-复跑-v5-课程模型与-5-种子评测)；Stage 1–2 拓展消融模型（`scratch_t18_aug0`、`pop909_pretrain_keynorm`、`ft_pop909_t18_keynorm`）可通过 `configs/` 下对应独立 YAML 或 `deploy/run_t4_extra.sh` 一键复现。

## 仓库结构与脚本/配置索引

```text
# 核心 ML 管线（Core ML Pipeline）
configs/                10 份 YAML 配置（含 64/10/18 主线专属 remi_ft_pop909_t18.yaml 及 Stage 1–2 独立消融配方）
src/musicgen/           MIDI/POP909 对齐、REMI/TSD 分词、Transformer、分类型控温采样、优雅收尾续写、26 维指标与音频渲染
scripts/                数据预处理、训练、多随机种子评测、温度扫描、图绘与三轨盲听构建/统计（主入口见 scripts/README.md）
tests/                  14 个测试模块（124 passed, 1 skipped）：SMF、POP909 对齐、调性归一化、tokenizer、KV cache、分类型控温、多随机种子统计、三轨盲听

# 课程文档与归档证据（Course Evidence & Docs）
docs/                   技术文档单一事实来源：架构、评估、实验结果（含 Zero-shot 三阶拆解与分类型控温）与项目里程碑
course-project-guide/   五阶段课程交付、v5 审计与实验证据、5 张 300 DPI 复现图、4 首 A/B 离线速听 demo
assets/                 SoundFont；checkpoint_parts/manifest.json（4 份 v5 权重 SHA-256 清单，分片本身不入 Git）

# 周边辅助与历史归档（Ops & Legacy）
deploy/                 ModelArts T4 一键 v5-pop909 云端实验包与盲听收集后端（真实答案键经环境变量注入，不入 Git）
scripts/ops/            华为云 OBS / GitHub Pages 盲听站点运维辅助脚本
legacy/                 v1 归档（main.ipynb、music.mid），不参与当前流程
```

- **脚本分类索引**见 [scripts/README.md](scripts/README.md)。
- **文档单一事实来源**：`docs/` 是技术文档的唯一事实来源，`course-project-guide/` 中涉及架构、评估与实验结果的正文直接链接到 `docs/`。
- **v1 归档**：`main.ipynb` 与 `music.mid` 已移入 [legacy/](legacy/README.md)，不再维护。
- **大文件**：4 份核心主线 v5 checkpoint（`pop909_pretrain`、`ft_pop909_t18_aug6`、`ft_pop909_t18_aug0`、`scratch_t18_aug6`）各约 32.6 MB，**不进入 Git**。仓库提交 [assets/checkpoint_parts/manifest.json](assets/checkpoint_parts/manifest.json)；执行 `python scripts/restore_checkpoints.py` 可校验已有权重、拼装本地分片或经 `--release-url`（或环境变量 `MUSICGEN_CHECKPOINT_URL`）从 Release 下载并校验 SHA-256。Stage 1–2 拓展消融（`scratch_t18_aug0`、`pop909_pretrain_keynorm`、`ft_pop909_t18_keynorm`）不占主线分发体积，可直接由对应独立 YAML 或 `deploy/run_t4_extra.sh` 复现。

## 设计要点

| 层 | 做法 | 为什么 |
|---|---|---|
| 源域对齐 | POP909 `beat_midi.txt` 强拍锚定 + CC64 延音展开 + 空小节压缩 | 将 1/16 网格命中率中位从 2.08% 提至 97.65%、截断极短音压至 2.29%，消除源域与目标域的节拍/时值语义错配 |
| 表示与词表 | **REMI 206 词表**：`Bar / Position / Pitch / Velocity(8 档) / Duration(1–64 格) / TimeSig`，无 Tempo token | 显式小节与拍位让节奏与和声结构可学习；POP909 与 VGM-92 词表 100% 逐 token 同构 |
| 模型 | 6 层 decoder-only，d=192，6 头，RoPE + RMSNorm + SwiGLU + 权重共享 = **2,696,256 参数** | 小数据 + 2GB 显存下高效收敛（峰值显存 1.35–1.38 GB）；RoPE 支持相对位置外推 |
| 迁移训练 | 全事件联合监督预训练（4,000 步）+ 低学习率密验证微调（`lr=1e-4, eval_every=25`） | 无需任何时值屏蔽补丁；密验证精准捕获小语料微调的最佳泛化点（50–125 步） |
| 纯自由解码 | 完整小节边界切前奏 + 显式首个 `Bar` 进下一小节 + REMI 语法状态机 + 重复惩罚窗 | 摒弃锁死稀疏前奏的硬节奏模板；保证合法 MIDI 事件且不阻断自然段落发展 |
| 评估与统计 | 64/10/18 主切分 × 5 种子自由解码 + 逐曲均值防伪重复 + 精确符号/置换/Bootstrap CI + 26 维验证 | 消除 9 首单种子高方差与伪重复，同时检验调性、撞音、接缝连续性与零机械复读 |

## 云端跑实验

见 [deploy/README.md](deploy/README.md)：本机运行 `python deploy/make_bundle.py --pop909` 打包 → 上传华为云 ModelArts T4 JupyterLab → `bash deploy/run_pop909.sh`。T4 上可一站式完成 POP909 预训练（~5.5 分钟）+ 双切分 6 组目标域训练 + 5 种子纯自由解码评测 + 单模型 26 维评估与产物回传。

## 文档索引

- [课程项目指南](course-project-guide/README.md) · [四人分工与交付清单](course-project-guide/TEAM_CHECKLIST.md)
- [技术文档索引](docs/README.md)
- [架构与数据流](docs/ARCHITECTURE.md)
- [评估体系（多随机种子自由解码 + 26 维指标）](docs/EVALUATION.md)
- [v5-pop909 实验结果](docs/RESULTS.md)
- [重构方案（诊断 + 选型 + 依据）](docs/REFACTOR_PLAN.md)
- [项目里程碑与状态](docs/PROGRESS.md)

## License 与数据集声明

- **代码与文档**：MIT，见 [LICENSE](LICENSE)。
- **92 首 VGM 钢琴 MIDI**：仅用于学术课程与非商业研究；底层音乐作品版权归各自权利人，不随 MIT 授权。来源为公开教育数据集镜像（Skuldur/Classical-Piano-Composer），逐曲核对与许可说明见 [02 数据指南](course-project-guide/02_data/README.md)。
- **POP909**：不随仓库分发，使用需遵守其上游学术研究许可（Wang et al., ISMIR 2020）。
- **SoundFont**：遵循上游许可，见 [assets/soundfonts/README.md](assets/soundfonts/README.md)。
