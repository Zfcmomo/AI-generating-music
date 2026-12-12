# 评估体系

> 单一 `loss` 只能说明「教师强制下模型对下一个 token 有多确定」，不能说明「自由解码生成的音乐是否守调、协和、有节奏且不复读」。
> 本文定义本仓库的**多随机种子纯自由解码配对评测协议**与 **26 维标准指标体系**，并逐条注明**每个指标不能用来判断什么**。

## 1. 为什么拒绝单一总分与单种子评测

音乐质量至少包含四个相互独立的维度，任一维度的崩塌都不能被其余维度补偿：

| 维度 | 崩塌表现 | 对应指标 |
|---|---|---|
| 调性 / 音高 | 只会少数音、音阶乱跑、全曲漂移 | `in_key_ratio`（`scale_consistency`）、`key_strength`、`pitch_class_entropy`、`pitch_range`、`mean_pitch` |
| 节奏与接缝 | 时值平板、大片静音、前奏接缝处密度突爆或塌陷 | `notes_per_bar`、`mean_duration_steps`、`duration_entropy`、`groove_consistency`、`empty_beat_rate`、`seam_abs_log2_density` |
| 织体与和声 | 音簇堆叠、小二度/大七度频繁撞音 | `clash_rate`（`harsh_interval_rate`）、`chord_rate`、`mean_polyphony` |
| 结构与多样性 | 机械复读机或完全白噪声 | `repetition_rate`、`novelty`、`bar_similarity`、`motif_reuse`、`compression_ratio` |

此外，在 9–18 首小测试集上，**单一种子**自由解码极易受随机轨迹波动干扰；同时，把同曲多个种子直接拼成 `N × S` 独立样本检验会构成**伪重复（pseudoreplication）**，人为夸大显著性。因此 `v5-pop909` 建立双层评测体系：

1. **主评测：多随机种子纯自由解码配对检验**（`scripts/eval_multiseed.py`）—— 回答「在无硬模板辅助的自由续写下，迁移预训练是否稳定改善调性、协和度与接缝行为」。
2. **全维验证：26 维标准评测 + 三基线对照**（`scripts/evaluate.py`）—— 回答「模型是否通过机械复读刷高调内率，以及在结构、节奏、分布距离上相对 `random`/`unigram`/`markov` 的优势」。

## 2. 多随机种子纯自由解码配对评测（`scripts/eval_multiseed.py`）

### 2.1 生成契约（纯自由解码）

- **前奏切分（`src/musicgen/prompt_cut.py`）**：按目标 `8.0s`（上限 `320` token）严格切在**完整小节边界**（最后一个 token 为 `Dur` 或 `Bar`），确保模型上下文与音频切缝完全对齐。
- **进入下一小节**：纯自由解码显式强制首个生成 token 为 `Bar` 喂入模型与状态机，随后全程在 REMI 语法状态机约束下自由采样（默认 `T=1.0, top_k=40, top_p=0.95, rep_pen=1.05, rep_window=64, constrained=True`）。
- **固定整数小节窗**：所有指标都在接缝后的固定整数小节窗口 `[seam_bar, seam_bar + window_bars)`（目标 `12.0s`）内计算，**覆盖不足直接记为未覆盖，严禁补静音凑时长**；同时在同一窗口计算人类真曲后续 `human_ref`。
- **词表一致性校验**：加载每个 checkpoint 时强制断言其 `vocab.json` 与评测数据 206 词表逐 token 一致，并将 `checkpoint_sha256`、`code_hash` 写入 `summary.json`。

### 2.2 防伪重复聚合与非参数统计检验

每首测试曲运行 **5 个固定随机种子** `[1337, 2024, 3407, 42, 777]`：

- **主切分 `64/10/18`**：18 首 test × 5 种子 = **90 次自由解码试验 / 模型**；
- **复核切分 `74/9/9`**：9 首 test × 5 种子 = **45 次自由解码试验 / 模型**。

统计检验单元严格限定为**逐曲跨成功种子均值（per-piece mean across covered seeds）**，再在 `N=18`（或 `N=9`）首配对曲目上同时报告三项零 SciPy 依赖的非参数检验：

| 检验量 | 定义与用途 |
|---|---|
| `W / L / T` | 候选模型逐曲胜 / 负 / 平次数（对有方向指标 `↑` 更大为胜、`↓` 更小为胜） |
| **精确双侧符号检验 `p_sign`** | 基于二项分布的精确双侧 p 值，对极端离群单曲完全稳健 |
| **配对置换检验 `p_perm`** | `N ≤ 12` 时穷举全部 $2^N$ 种符号翻转精确计算；`N > 12` 时执行 10,000 次固定种子蒙特卡洛置换，度量均值差显著性 |
| **配对 Bootstrap 95% CI** | 2,000 次固定种子逐曲有放回重采样，CI 不含 0 记为显著 |

### 2.3 核心指标与接缝/真曲贴近度

除 `notes_per_bar`、`mean_duration_steps`、`in_key_ratio`、`pitch_class_entropy`、`clash_rate`、`groove_consistency` 外，专门计算：

- **接缝密度跳变 `seam_abs_log2_density`**：`abs(log2(续写窗平均密度 / 前奏末2小节平均密度))`（逐曲计算，杜绝正负抵消）；同步通过 `--audit-continuity` 给出 92 首原曲的真实接缝自然波动基准（中位 0.258、p90 0.860）。
- **与人类真曲后续的贴近度 MAE**：`|notes_per_bar - human|`、`|seam_|log2| - human|`、`|groove - human|`、`|mean_dur - human|`、`|pc_entropy - human|`，用于检验有目标区间而非单调越极值越好的特征。

### 2.4 双敏感性复核规范

由于 VGM-92 规模较小且存在已知的同主题编曲候选（`FF4` 在 train、`ff4_piano_collections-main_theme` 在 test，存在 37.1% 移调不变 12 事件窗口重合），v5 规定对主线结论执行**双敏感性复核**：

1. **剔除同主题候选与单曲离群复核（N=17）**：移除 `ff4_piano_collections-main_theme` 后重算全部配对检验，确认增益既不依赖疑似同主题泄露，也不被单曲极端离群值扭曲。
2. **微调移调开关复核（`aug=0` vs `aug=6`，全量 N=18）**：在不剔除任何曲目的前提下，对比微调阶段关闭移调（`ft_pop909_t18_aug0`）与开启移调（`ft_pop909_t18_aug6`），验证预训练增益不依赖特定增广组合。

## 3. 26 维标准指标体系（`scripts/evaluate.py`）

`evaluate.py` 从每首测试曲第 128 token 处切开并续写 896 token，与同长度真实后续及三个共用同一语法状态机的基线（`random`、`unigram`、`order-1 Markov`）对比，给出集合级 JS 散度与 1,000 次 Bootstrap 95% CI。时间网格统一为 480 PPQ、1/16 音符（每拍 4 格）。

| 指标 | 分组 | 定义 | 方向 | **不能用来判断什么** |
|---|---|---|---|---|
| `pitch_class_entropy` | tonal | 12 音级直方图归一化熵 `/log2(12)` | — | 高不代表好听，随机音阶也能很高 |
| `scale_consistency`（`in_key_ratio`） | tonal | 按 Krumhansl 估计调性，时值加权调内音比例 | ↑ | 只衡量是否守调，不衡量和声进行合理性 |
| `key_strength` | tonal | Krumhansl-Schmuckler 调性相关峰值 | ↑ | 短片段上估计方差较大 |
| `pitch_range` / `mean_pitch` | tonal | 音域 / 平均音高（MIDI 编号） | — | 移调会整体平移平均音高 |
| `groove_consistency` | rhythm | 相邻小节 onset 0/1 向量的 `1 - 归一化 Hamming 距离` | — | 过高也可能是每小节机械雷同 |
| `empty_beat_rate` | rhythm | 无任何 onset 的拍数占比 | — | 慢板抒情曲天然偏高 |
| `duration_entropy` / `mean_duration_steps` | rhythm | 时值分布归一化熵 / 平均时值（1/16 格） | — | 与 BPM 无关，不能替代播放速度感 |
| `ioi_entropy` / `mean_ioi_steps` | rhythm | 相邻 onset 间隔熵与均值 | — | 密集和弦会掩盖旋律节奏轮廓 |
| `chord_rate` / `mean_polyphony` | texture | 多音同击比例 / 每起音平均同时起音数 | — | 钢琴织体 2–3 为常态，不代表绝对优劣 |
| `harsh_interval_rate`（`clash_rate`） | texture | 同起音内小二度/大七度（音级差 1）比例 | ↓ | 仅覆盖同起音音高对，不含持续音跨时冲突 |
| `mean_abs_interval` / `leap_rate` / `interval_entropy` | melody | 每起音最高音序列的音程均值、≥5 半音大跳率与音程熵 | — | 分解和弦会被误计入大跳 |
| `repetition_rate` / `novelty` | structure | 相对起音间隔 4-gram 重复率 / 唯一率 | ↓ / ↑ | 短片段（<400 token）几乎恒为 0，仅在长续写有效 |
| `bar_similarity` | structure | 相邻小节（音级直方图 + onset 模式）余弦相似度 | — | 过高=单调，过低=散乱 |
| `motif_reuse` | structure | 各小节与间隔 ≥4 小节他节的最大相似度均值 | — | 依赖小节总数，短片段不稳定 |
| `compression_ratio` | structure | 音高序列 zlib 压缩率（越低越重复，越高越随机） | ↓ | 不能单独判定结构优劣，须与 `repetition_rate` 联看 |
| `notes_per_bar` | density | 固定窗口每小节平均音符数 | — | 与风格、织体强相关，跨曲库不可直接比 |
| `velocity_mean` / `std` / `entropy` | expression | 8 档量化力度的均值、标准差与熵 | — | 8 档离散化会抹平细微力度起伏 |

### 3.1 分布距离与自动告警阈值

- **集合级分布距离**（`distribution_comparison`）：`pc_js`、`interval_js`、`duration_js`、`velocity_js` 与 `pc_hist_intersection`。
- **失效告警阈值**（`src/musicgen/metrics/report.py: ALERTS`，仅用于捕获明显崩塌，不用于排序）：

| 指标 | 告警阈值 | 含义 |
|---|---|---|
| `pitch_class_entropy` | `< 0.55` | 音级塌陷（只用极少数音） |
| `empty_beat_rate` | `> 0.55` | 大面积静音 |
| `repetition_rate` | `> 0.55` | 严重复读机 |
| `duration_entropy` | `< 0.15` | 节奏完全平板 |
| `harsh_interval_rate` | `> 0.18` | 和声严重刺耳 |
| `motif_reuse` | `< 0.30` | 结构完全松散 |
| `notes_per_bar` | `> 40` | 音簇失控 |

### 3.2 明确不采用的指标

- **FMD（Fréchet Music Distance）**：`n ≈ 92` 小样本下噪声地板在 10 量级，模型间细微差异不可解读。
- **单一 Perplexity / NLL**：`74/9/9` 2×2 消融直接证明，纯小语料开启移调增广会降低 NLL（1.5143 → 1.4025），却在自由解码中显著恶化 `in_key_ratio`（0.844 → 0.766）；因此 NLL 仅作训练早停监控，绝不作为最终音乐质量判据。

## 4. 离线试听与盲听协议

客观指标仅能刻画统计性质，不能替代人耳听评。仓库配套 `scripts/make_listening_test.py`、`scripts/collect_submissions.py` 与华为云 OBS 提交后端（`deploy/listening-results/`）：

1. **等长、同接缝、共享增益**：对比两侧共用同一前奏、同一时间轴与同一响度归一化系数（`shared_peak`），不补静音、不插过渡淡入淡出。
2. **中性匿名界面**：答题过程不标正误与模型名，全部完成后揭晓并导出 JSON（本地 `localStorage` 防刷新丢失）。
3. **统计口径**：偏好题仅报告 A / B / 听不出 分布，不虚构「准确率」。

## 5. 新增指标扩展步骤

1. 在 `src/musicgen/metrics/core.py` 实现计算函数（输入 `PieceFeatures` 返回 `float`）；
2. 在 `METRIC_SPECS` 注册名称、方向、分组与「不能用来判断什么」；
3. 在 `compute_metrics` 调用，并在 `tests/test_dataset_metrics.py` 增加可复算的单元测试断言。
