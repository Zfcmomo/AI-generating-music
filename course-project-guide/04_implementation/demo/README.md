# 合成数据端到端演示

这里的 MIDI 由只训练八步的小模型基于合成钢琴前奏生成，WAV 为项目默认加法音源，用于核对处理、训练、推理和渲染路径。长度约 9.1 秒。

- [离线 WAV](preview.wav)
- [MIDI](preview.mid)
- [生成设置](generation.json)
- [八步训练记录](run_summary.json)

使用 [合成 MIDI 生成脚本](../../../scripts/make_demo_midis.py) 和 [短训练配置](../../../configs/course_smoke.yaml)，从 [复现与验收](../README.md) 第二节重新生成。课堂讨论真实课程模型与音色请另看 [实验记录](../../05_tuning/README.md)。

## 真实冻结 v4 骨架对照（`v4_samples/`）

`v4_samples/` 收录 **2 首真实冻结 v4 输出**的骨架条件对照，供审阅者在不训练、不还原权重的情况下立即试听真实模型：

| 作品 | `ft_maestro`（MAESTRO 预训练后微调） | `scratch_92`（从零训练） |
|---|---|---|
| `Eternal_Harvest` | [ft_maestro 骨架 MIDI](v4_samples/Eternal_Harvest__ft_maestro_skeleton.mid) | [scratch_92 骨架 MIDI](v4_samples/Eternal_Harvest__scratch_92_skeleton.mid) |
| `ff4_piano_collections-main_theme` | [ft_maestro 骨架 MIDI](v4_samples/ff4_piano_collections-main_theme__ft_maestro_skeleton.mid) | [scratch_92 骨架 MIDI](v4_samples/ff4_piano_collections-main_theme__scratch_92_skeleton.mid) |

文件名规则为 `<作品>__<模型>_skeleton.mid`。每对使用**同一前奏、同一节奏计划**：骨架强制复制前奏最后两小节的起音位置、每位置音数与各音时值，两个模型只采样音高和力度。因此可以直接 A/B 对比「同节奏下两个初始化的音高选择」。

四个 MIDI 的字节数与 SHA-256 前 12 位均已核验：

| 文件 | 字节数 | SHA-256 前 12 位 |
|---|---:|---|
| `Eternal_Harvest__ft_maestro_skeleton.mid` | 2,411 | `cc147d4b93e5` |
| `Eternal_Harvest__scratch_92_skeleton.mid` | 2,411 | `f052c7ae3bf5` |
| `ff4_piano_collections-main_theme__ft_maestro_skeleton.mid` | 1,109 | `e0c513d882c2` |
| `ff4_piano_collections-main_theme__scratch_92_skeleton.mid` | 1,109 | `41ddb8e08a68` |

同一作品的两个骨架文件字节长度相同，是因为骨架条件固定了起音位置、每位置音数与时值（相同的 onset/count/duration 网格），文件结构因而等长；但它们的 SHA-256 与音高序列完全不同，并不是重复文件。

`ff4_piano_collections-main_theme` 的两版另渲染为可直接播放的 16 秒、16 kHz 单声道采样钢琴 WAV（各约 500 KB，音源为 [florestan-subset.sf2](../../../assets/soundfonts/florestan-subset.sf2)）：

- [ft_maestro 骨架 WAV](v4_samples/ff4_piano_collections-main_theme__ft_maestro_skeleton.wav)
- [scratch_92 骨架 WAV](v4_samples/ff4_piano_collections-main_theme__scratch_92_skeleton.wav)

试听时请保留这些边界：

- 这些是**骨架条件**输出，密度被前奏钉死；稀疏前奏会得到近乎空白的续写，不能代表自由续写效果。
- 2 首作品只用于演示，样本极小；同起音不协和比例等冻结指标见 [05 调优](../../05_tuning/README.md)，不要从两段 MIDI 推断整体质量。
- 输出是 MIDI，播放音色取决于你的合成器或 SoundFont；公开采样音源见 [assets/soundfonts/README.md](../../../assets/soundfonts/README.md)。
