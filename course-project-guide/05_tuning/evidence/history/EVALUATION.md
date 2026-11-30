# 评估体系

> 旧仓库只有 `loss`。loss 只能说明「模型多确定」，不能说明「音乐是否成立」。
> 本文定义本仓库的 25 个指标、统计口径，以及**每个指标不能用来判断什么**。

本文保留早期评估方案。第 4 节的 128/896 token 属于历史对照口径。当前 v4 按完整小节划定试听窗口，复查时使用对应结果和代码。[历史与 v4 结果](RESULTS.md) · [v4 冻结指标](../frozen_v4/summary.json) · [本地复验](../../README.md)

## 1. 为什么不是「一个总分」

音乐质量至少有四个互相独立的维度，任何一个维度的崩塌都不能被其它维度补偿：

| 维度 | 崩塌的样子 | 对应指标 |
|---|---|---|
| 调性 / 音高 | 只会 C 大调、音符挤在中央 C 附近、乱跳 | 音级熵、调性强度、调内音比例、音域、音程统计 |
| 节奏 | 所有音一样长、全挤在第一拍、大片静音 | 时值熵、IOI 熵、空拍率、节奏一致性 |
| 织体 | 全是和弦、复调过重、小二度乱撞 | 和弦率、平均复调、不协和音程占比 |
| 结构 | 复读机（无止境重复）或完全随机 | n-gram 重复率、相邻小节相似度、动机复用、压缩率 |

因此本仓库给的是**分组指标表**，不合成单一分数。README / `report.md` 里也只做分组比较。

## 2. 三层结构

```
单曲指标  compute_metrics(PieceFeatures)      每个生成片段算出 25 个标量
   ↓
集合统计  summarize(pieces) → 均值 ± 标准差    9 首 test 曲目 vs 9 段生成
   ↓
对比      compare(gen, ref, bootstrap=1000)   差值 + 95% 置信区间 + 基线对照
```

- **集合级分布距离**（`distribution_comparison`）：音级 / 音程 / 时值 / 力度的 JS 散度，反映整体分布是否跑偏。
- **基线**包括 random（语法合法但随机）、unigram（训练集 token 频率）和 order-1 Markov。三者用同一个采样器与同一套约束，保证「赢是赢在哪」可归因。[基线实现](../../../04_implementation/project/src/musicgen/baselines.py)

## 3. 指标定义

时间网格统一为 480 PPQ、每拍 4 格（1/16 音符）。`n` 为音符数，`T` 为总格数。

| 指标 | 定义 | 范围 | 方向 | **不能用来判断什么** |
|---|---|---|---|---|
| `pitch_class_entropy` | 12 音级直方图的归一化熵 /log2(12) | 0–1 | 过低=只用少数音 | 高不代表好听，随机音阶也能很高 |
| `scale_consistency` | 按 Krumhansl 估计的调性，时值加权落在调内音的比例 | 0–1 | ↑ | 只衡量「是否守调」，不衡量和声进行是否合理 |
| `key_strength` | Krumhansl-Schmuckler 相关峰值 | 0–1 | ↑ | 小片段上不稳定 |
| `groove_consistency` | 相邻小节 onset 0/1 向量的 1 − 归一化 Hamming 距离 | 0–1 | — | 高也可能是「每小节都一样」的贫乏 |
| `empty_beat_rate` | 没有任何 onset 的拍数占比 | 0–1 | — | 慢速抒情曲天然偏高 |
| `duration_entropy` | 时值分布归一化熵（按 32 个可能值） | 0–1 | — | 低=节奏平板，高也可能只是噪声 |
| `mean_duration_steps` | 平均时值（格） | ≥1 | — | 与 tempo 无关，不能当速度用 |
| `ioi_entropy` / `mean_ioi_steps` | 相邻 onset 间隔的熵与均值 | — | — | 复调/和弦会掩盖真实节奏 |
| `chord_rate` | 多音同击的 onset 占比 | 0–1 | — | 高不是缺点，取决于织体 |
| `mean_polyphony` | 每个 onset 的平均音数 | ≥1 | — | 钢琴织体里 2–3 是常态，>5 通常偏重 |
| `harsh_interval_rate` | 同击音里小二度/大七度（音级差 1）占比 | 0–1 | ↓ | 只是「刺耳」的粗代理，现代和声里也会有 |
| `mean_abs_interval` | 旋律线（每 onset 最高音）平均绝对音程 | 半音 | — | 分解和弦会被误判成大跳 |
| `leap_rate` | ≥5 半音的音程占比 | 0–1 | — | 同上 |
| `interval_entropy` | 音程分布熵（49 档） | 0–1 | — | 高=多样，也可能是乱跳 |
| `repetition_rate` / `novelty` | 4-gram（onset, pitch, dur）重复率 / 唯一率 | 0–1 | ↓ / ↑ | 短片段（<400 token）几乎恒为 0，**只在长片段上有意义** |
| `bar_similarity` | 相邻小节特征（音级直方图 + onset 模式）余弦相似度 | 0–1 | — | 太高=单调，太低=没有结构 |
| `motif_reuse` | 每个小节与间隔 ≥4 小节的其他小节的最大相似度均值 | 0–1 | — | 依赖小节数，短片段不稳定 |
| `compression_ratio` | 音高序列 zlib 压缩率 | 0–1 | ↓ | **越低 = 越可压缩 = 越重复**；越高 = 越接近噪声。早先版本把它命名成 compressibility 且方向写反了 |
| `notes_per_bar` | 每小节平均音符数 | ≥0 | — | 与 tempo、织体强相关，跨风格不可比 |
| `pitch_range` / `mean_pitch` | 音域 / 平均音高（MIDI 号） | — | — | 转调类指标，策略性移调会整体偏移 |
| `velocity_mean/std/entropy` | 力度统计 | — | — | 8 档量化后再解码，**参考集方差会被量化抹平** |

## 4. 统计口径

- **划分**：按曲目哈希切 74/9/9（`splits.json`），测试曲目从不参与训练。
- **对齐**：从上位 test 曲第 128 个 token 处切开，所有方法续写 896 token；
  参考集取同一首的**同长度后续**，保证长度、风格、音域可比。
- **区间**：对「曲目」做 bootstrap（1000 次，可放回重采样），给差值的 2.5%/97.5% 分位。
  `report.md` 里 `显著=是` 表示 95% CI 不含 0。
- **9 首 test 曲目**：这是本仓库最大的统计弱点。差值 <0.05 的音乐指标基本不必解读。
- **多 seed**：`remi_1337` 与 `remi_1338` 的 best val 差 0.013，说明单 seed 的似然差异在 0.01 量级内不可信。

## 5. 明确不用的指标

| 指标 | 为什么不用 |
|---|---|
| **FMD**（Fréchet Music Distance） | n≈92 时噪声地板在 10 量级（论文 Table 3：1276 参考 vs 100 测试已是 11.14），模型间 <10 的差异不可解读；且它对力度不敏感 |
| **CLaMP 语义分** | 需要数百 MB 预训练权重，且其训练语料与「游戏/影视钢琴转录」分布差异大；列入 roadmap |
| **单一 perplexity** | 似然与听觉质量脱钩（REMI 1.525 vs TSD 1.497，但结构指标 REMI 明显更好），本仓库只用它做训练监控 |

## 6. 告警阈值

`report.md` 末尾自动列出越界项，阈值在 `ALERTS` 定义。[报告实现](../../../04_implementation/project/src/musicgen/metrics/report.py)

| 指标 | 阈值 | 含义 |
|---|---|---|
| `pitch_class_entropy` | < 0.55 | 音级过于集中（调性崩塌） |
| `empty_beat_rate` | > 0.55 | 大面积静音 |
| `repetition_rate` | > 0.55 | 复读机 |
| `duration_entropy` | < 0.35 | 节奏平板 |
| `harsh_interval_rate` | > 0.18 | 和声刺耳 |
| `motif_reuse` | < 0.30 | 结构松散 |
| `notes_per_bar` | > 40 | 音簇 |

阈值来自 test 参考分布的观察值，只用于「明显异常」，不用于排序。

## 7. 新增一个指标

1. 实现输入为 `PieceFeatures`、返回 `float` 的指标函数。[指标实现](../../../04_implementation/project/src/musicgen/metrics/core.py)
2. 在 `METRIC_SPECS` 注册（名字、说明、方向、分组）——**必须写清「不能用来判断什么」**；
3. 在 `compute_metrics` 里调用；
4. 加一个可复算的断言（例如全同音曲子的熵应为 0）。[指标测试](../../../04_implementation/project/tests/test_dataset_metrics.py)

## 8. 接缝指标（只用于「条件控制」实验）

整段均值之比**不是**接缝指标：密度变化有正有负，取平均会互相抵消
（实测 `ff8-lfp` 2.64 → 5.75、`sobf` 11.33 → 8.22，整段均值却「几乎不变」）。
接缝脚本改成逐曲配对。[度量脚本](../../../04_implementation/project/scripts/measure_seam.py) · [v4 接缝报告](../frozen_v4/seam.md)

| 量 | 定义 |
|---|---|
| 接缝前 | 前奏最后 2 个**完整**小节 |
| 接缝后 | 续写最初 2 个**完整**小节 |
| 接缝比 | 接缝后 / 接缝前（`notes_per_bar`、`mean_duration_steps`、`polyphony`） |
| 汇总 | `log2 比值` 的绝对值，再计算中位数 / p90 / max |
| **自然比** | 同一首真曲在 prompt 之后那 2 小节的同样比值 |
| 整段比 | 全段均值之比，保留只为对照，不用于结论 |

判读规则：

- 接缝比 ≈ 1 **且**来自方法定义（把前奏节奏铺开）→ 这是**操作检查**，说明条件控住了，
  不说明音乐更好；
- 接缝比落在自然比量级内 → 可以说「和真人发展时的波动同量级」；
- 只有当接缝比超出自然比的 p90 时，才说「接缝不自然」。

## 9. 盲听协议（偏好题）

审计指出旧页面的三个问题，现已固定为流程：

1. **等长且同接缝**：两侧共用同一个前奏、同一条时间轴、同一段时长；接缝处不插静音、
   不做淡入淡出。生成没覆盖窗口就记为失败，**不允许补静音凑长度**；
2. **中性**：选中只是选中，不显示绿/红、不立即揭示方法名；全部答完才揭晓；
3. **可导出**：逐题记录 `choice / 揭晓后的方法名 / 时间戳`，页面提供 JSON 导出，
   同时写 `localStorage` 防误刷新。

统计口径：只报 A / B / 听不出 的分布，**不算命中率**（偏好题没有正确答案）。
`n=9` 只能看出方向；要谈显著性需要同学互相独立做一轮，且不要在他们做之前讨论方法差异。

公开包省略历史试听页及音频，保留 v4 音频检查和试点 A/B 映射。按实验指南在本地生成成对 MIDI 后，可用盲听脚本创建独立的试听页。[本地复验](../../README.md) · [盲听页脚本](../../../04_implementation/project/scripts/make_pair_test.py) · [v4 音频检查](../frozen_v4/ab_v2_audio_check.json) · [试点 A/B 映射](../pilot/phrase_pilot_20261130/listening/audit.json)

下面的示例在 `04_implementation/project` 根目录运行，沿用实验指南中四组生成命令的 `$v4Recheck`。打开新输出中的 `listening/index.html` 即可试听，分析以同目录的 `trials.json` 为准。用完整四组冻结产物验证过此命令，生成了三个对照、每个九题的页面。

```powershell
python scripts/make_pair_test.py --out "$v4Recheck/listening" `
    --compare "自由续写=${v4Recheck}/ft/free:节奏骨架=${v4Recheck}/ft/skeleton" `
    --compare "从零骨架=${v4Recheck}/scratch/skeleton:预训练骨架=${v4Recheck}/ft/skeleton" `
    --compare "从零自由=${v4Recheck}/scratch/free:预训练自由=${v4Recheck}/ft/free"
```
