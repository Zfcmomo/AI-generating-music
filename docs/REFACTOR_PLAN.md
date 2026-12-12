# 重构方案：从「CNN 预测下一个音」到「REMI + Transformer + 可复现评估」

> **历史归档（v2–v4 时期重构方案，当前主线见 `v5-pop909`）**：本文档保留了项目从原始 `main.ipynb` CNN 推倒重构为 REMI + Transformer 的初期架构论证与反面问题体检；当前 `v5-pop909` 主线（POP909 真实节拍对齐、`64/10/18` 主切分、全事件迁移与 5 种子纯自由解码）请以 [README.md](../README.md)、[docs/RESULTS.md](RESULTS.md) 与 [course-project-guide/README.md](../course-project-guide/README.md) 为准。

> 原始版本：v2 · 适用仓库：`AI-generating-music`（92 首钢琴 MIDI，单卡 MX450 2GB）
> 本文回答三个问题：**旧实现到底错在哪、为什么换成现在这套、换完之后怎么证明变好了。**

---

## 0. 结论摘要

1. **旧实现不是"模型太弱"，而是三处基础错误让训练信号本身是错的**：
   输入与输出用了两套互不相同的词表；只保留音高、丢掉全部时值/力度/拍位；样本级随机划分导致同曲片段同时出现在训练与验证集。
2. **正确的第一步不是换更大的网络，而是换表示**：把 MIDI 变成**带小节/拍位的事件 token 流**（REMI），
   让"节奏"和"结构"进入模型可以学习的对象。架构上采用 2.7M 参数的 decoder-only Transformer（RoPE + RMSNorm + SwiGLU + 权重共享），
   在 92 首、2GB 显存上是能训得动且不容易过拟合的规模。
3. **评估必须换**：26 个客观指标 + 参考集分布距离 + 3 个基线（random / unigram / Markov）+ bootstrap 置信区间。
   不看单一 perplexity；也不使用 FMD —— 在 n≈92 上它的噪声地板就在 10 量级，模型间差异无法解读（见 §3.4）。

**明确不做的三件事**（不是"没来得及"，是判断后不做）：

| 不做 | 原因 |
|---|---|
| Compound Word / OctupleMIDI | 需要多输出头 + 多损失，MidiTok 官方文档明确"不推荐小模型用于生成"；92 首上每个头的标签都更稀疏 |
| Mamba / SSM 主干 | 2024–2025 的 SSM 音乐工作主要是 pianoroll 扩散，没有小数据 token-LM 的正面证据；`mamba-ssm` 与 PyTorch 2.0.1 的兼容性也未验证。放进 roadmap，不作为基线 |
| 音频扩散（MusicGen/AudioLDM2 路线） | 需要音频数据与数量级更大的算力，与"92 首 MIDI + 2GB 显存"不匹配 |

---

## 1. 旧实现体检

旧仓库只有 `main.ipynb` + `best_model.pth` + `music.mid`，问题按严重程度排列：

### 1.1 输入和输出用了两套独立的词表（致命）

```python
# cell 8
unique_x = list(set(x.ravel())); x_note_to_int = {note: i for i, note in enumerate(unique_x)}
# cell 10
unique_y = list(set(y));        y_note_to_int = {note: i for i, note in enumerate(unique_y)}
```

`x` 与 `y` 是各自用 `set()` 构造的映射，**同一个音名在两个映射里的 id 通常不同**。
模型实际学的是「把输入 id 空间里的模式映射到另一个 id 空间」，而不是"音符 → 音符"。
这不是精度问题，是任务定义问题：即使训练 loss 下降，输出的 id 解码回音符也没有语义保证。
（复现方式：任意跑一遍 notebook，打印 `x_note_to_int['C4']` 与 `y_note_to_int['C4']`，两者几乎必然不等。）

### 1.2 只保留音高，丢掉音乐的全部时间结构

`read_midi` 只 append `str(element.pitch)`；chord 变成 `'0.4.7'` 这样的**音级集合字符串**。
后果：

- 时值、力度、tempo、拍位、休止全部丢失 —— 模型无从学习节奏；
- 和弦被压成"无序音级集合"，八度与声部进行信息丢失；
- 生成端 `offset += 1`（每音固定 1 拍）进一步把节奏拍平。

这解释了为什么旧版生成结果"音高像音乐、节奏完全不像"。

### 1.3 样本级随机划分 → 验证集泄漏

```python
x_tr, x_val, y_tr, y_val = train_test_split(x_seq, y_seq, test_size=0.2, random_state=0)
```

滑动窗口 stride=1，同一首曲子的相邻窗口重叠 31/32 个 token；随机划分后训练集与验证集几乎必然共享同曲片段。
验证 loss 因此系统性偏低，无法反映"对没听过的曲子"的泛化。

### 1.4 CNN 结构与代码注释不符，且全局池化抹掉了时间

- `padding=2` 配 `kernel_size=3` **不是** causal（注释里写了"如果是 causal 要注意"），信息从未来泄漏；
- 每层 `MaxPool1d(2)` 把时间分辨率压到 1/8，32 步的上下文只剩 4 步；
- 最后 `torch.max(dim=2)` + 全连接：输出对时间顺序**不敏感**，等价于 bag-of-ngram 分类器。
  这种结构做"风格分类"可以，做"逐音生成"在结构上就不成立。

### 1.5 生成用 argmax，且没有解码约束

`predict_next` 直接 `argmax`，每步喂回固定长度窗口（`random_music[1:]`）。
贪心解码在语言/音乐生成里会稳定退化成重复（Holtzman et al., 2019, [arXiv:1904.09751](https://arxiv.org/abs/1904.09751)），
旧版生成结果里"单音反复"就是它的直接体现。

### 1.6 没有评估协议

只有 `total_loss / len(dataloader)`。没有验证集曲线、没有客观指标、没有基线、没有可比对象。
最后 `music.mid` 是唯一产出，无法判断一次改动是变好还是变坏。

### 1.7 工程形态：单 notebook，无配置、无测试、无复现路径

无随机种子、无超参记录、无数据版本；`frequent_notes` 用 `count >= 60` 硬编码过滤音符，
换数据集即失效且不可追溯。

---

## 2. 先把任务定义改对

旧 README 写的是 "Classical Piano"，Copilot 的建议也沿用"古典钢琴"。
**但语料并不是古典**：文件名如 `balamb.mid`（FF8）、`ahead_on_our_way_piano.mid`、`BlueStone_LastDungeon.mid`
是游戏/动画/影视钢琴改编。

因此新的任务定义是：

> **在给定语料（92 首游戏/影视风钢琴独奏转录）上，学习其符号层面的风格与织体，做可续写的钢琴生成。**

这带来两个具体决策：

1. **不引入"古典风格"先验**（比如强约束和声进行、严格对位），避免用错误的先验污染指标解释；
2. 报告里所有指标都以**同语料 test 集**为参考，而不是与 MAESTRO/古典数据集对比。

---

## 3. 技术选型与依据

### 3.1 表示：REMI（小节 + 拍位显式建模）

| 方案 | 是否采用 | 理由 |
|---|---|---|
| **REMI**（Pop Music Transformer, Huang & Yang, ACM MM 2020, [arXiv:2002.00212](https://arxiv.org/abs/2002.00212)） | ✅ 主方案 | 显式 `Bar` / `Position` 让"第 n 拍"成为可学习对象；`Duration` 是显式时长而不是靠 note-off 推导，避免悬空 Note-On；小节线抑制长序列的时间漂移 |
| TSD / 扁平事件流（`Shift/Pitch/Duration`） | ✅ 消融对照 | 实现成本低，用来量化"REMI 的节拍结构到底带来多少收益"。相对时间会累积漂移（REMI 原文 §3.3 的论点），正好做对照 |
| Compound Word（[arXiv:2101.02402](https://arxiv.org/abs/2101.02402)）/ OctupleMIDI（MusicBERT, [arXiv:2106.05630](https://arxiv.org/abs/2106.05630)） | ❌ | 多输出头 + 多损失，小模型难训；MidiTok 文档明确不推荐小模型用其做生成（[docs](https://miditok.readthedocs.io/en/latest/tokenizations.html)） |
| 音高列表 / piano-roll 帧 | ❌ | 前者丢掉节奏（旧实现），后者序列过长且稀疏 |

实现细节（`src/musicgen/tokenizer.py`、`events.py`）：

- 统一重采样到 **480 PPQ**、**1/16 音符网格**（`steps_per_beat=4`）；
- token 类型：`Bar`(1) + `Position`(32) + `Pitch`(88) + `Duration`(64) + `Velocity`(8 档) + `TimeSig`(9) + 4 个特殊符号 = **206**；
- 力度只用 8 档而非原论文的 32 档：92 首里 32 档会有大量 token 只出现几次，纯粹增加稀疏度；
- **关闭 Tempo token**：整曲只出现一次，模型学不到条件关系。启用那 32 个 Tempo token 时词表为 238，关闭后为 206；当前 v4 冻结权重使用 206 词表；
- 只取整曲第一个拍号（92 首中 17 首中途变拍），是已知损失，写进 `NormalizeReport` 并在审计表里可见；
- 全语料编解码**无损**（round-trip 音符集合完全一致，测试 `tests/test_tokenizer.py`）。

### 3.2 模型：decoder-only Transformer（2.7M 参数）

| 组件 | 选择 | 理由 |
|---|---|---|
| 结构 | Pre-Norm decoder-only，6 层，d=192，6 头，SwiGLU | 小数据下"宽度够用、深度适中"；SwiGLU 在同等参数下优于 GELU-MLP |
| 位置编码 | **RoPE**（旋转位置编码） | 相对位置，能外推到训练未见长度；音乐里"第 n 拍重复动机"是相对关系。是 Music Transformer 相对注意力（[arXiv:1809.04281](https://arxiv.org/abs/1809.04281)）思想的现代实现 |
| 归一化 | RMSNorm | 小模型 + 小 batch 更稳，无均值项、开销小 |
| 输出层 | 与输入 embedding **共享权重** | 少 4.5 万参数，减少小数据上的过拟合入口 |
| 注意力 | `F.scaled_dot_product_attention(is_causal=True)` | fused kernel，2GB 显存下的实际选择；推理时接 KV cache |
| 正则 | dropout 0.12 + weight decay 0.1（只作用于矩阵参数）+ 早停 | 92 首的过拟合风险高于欠拟合风险 |
| 实测 | 2.70M 参数，batch 16×1024 tokens，峰值 **1.35GB**，~2700 tok/s | 本地压测实测记录（一次性基准脚本已清理） |

**为什么不是更大**：2GB 显存 + 7.4M 训练 token 的预算下，模型参数超过 ~5M 只会加深过拟合。
`configs/remi_small.yaml` 里的规模是按显存与语料量反推的，不是拍脑袋。

### 3.3 解码：采样策略 + 语法约束

- 采样：temperature / top-k / top-p / repetition penalty（`src/musicgen/sampling.py`）；
- **语法约束解码**（本项目特有增益）：用状态机保证 `Pitch → Velocity → Duration` 的顺序、
  `Position` 不超过当前拍号的小节长度、EOS 只出现在合法位置。
  2.7M 参数不可能学会全部语法细节，而语法是确定的 —— 用代码保证比让模型学更便宜。
  实现见 `sampling.REMIStateMachine`，测试 `tests/test_model_sampling.py`。

### 3.4 评估：三层 + 基线 + 置信区间

详见 `docs/EVALUATION.md`，这里只列关键判断：

- **不用 FMD**：FMD（[arXiv:2412.07948](https://arxiv.org/abs/2412.07948)）在 1276 参考 vs 100 测试时就已经是 11.14；
  n≈92 时噪声地板与信号同量级，模型间 <10 的差异不可解读。与其报一个不能解读的数字，不如不报。
- **不用 CLaMP 语义分**：需要下载数百 MB 预训练权重，且其训练语料与"游戏/影视钢琴转录"分布差异大；
  列入 roadmap。
- **必须有基线**：random（语法合法但随机）/ unigram / order-1 Markov。三者都跑同一套约束与采样器，
  保证"模型赢在哪、输在哪"可归因。
- **必须给区间**：9 首 test 曲目下，均值差 0.02 可能完全是噪声；bootstrap 1000 次给 95% CI。

---

## 4. 近三年（2022–2025）的工作怎么用

这是本方案与"抄一个最新架构"路线的核心分歧：**当前瓶颈是数据量与表示，不是架构代际。**
近三年的强结果几乎都依赖数量级更大的数据与算力：

| 工作 | 规模前提 | 对本项目的可用部分 |
|---|---|---|
| Museformer（NeurIPS 2022, [arXiv:2210.10349](https://arxiv.org/abs/2210.10349)） | 长序列 + 大量曲目 | **bar-level attention mask**：只让注意力看前 1/2/4/8 小节 + 全局摘要。已列入 roadmap，不是当前版本 |
| Anticipatory Music Transformer（TMLR, [arXiv:2306.08620](https://arxiv.org/abs/2306.08620)） | Lakh MIDI 级数据 | **infilling 作为数据增广**：把"给定左手生成右手"变成序列内条件。对 92 首是性价比最高的一步，roadmap 第一项 |
| MMT（ICASSP 2023, [arXiv:2207.06983](https://arxiv.org/abs/2207.06983)） | 中等规模 | 更短序列 + 更快推理的工程结构；本仓库的脚本/配置分层参考了它的组织方式 |
| NotaGen（2025, [arXiv:2502.18008](https://arxiv.org/abs/2502.18008)） | 1.6M 预训练 + 9K 微调 + DPO | **离线 rerank**：用一个小打分器在多次采样里挑最好的。不需要重训主模型，roadmap 可做 |
| MusicBERT / MidiBERT（[arXiv:2106.05630](https://arxiv.org/abs/2106.05630)） | 百万曲预训练 | 冻结特征提取器用于评估；本仓库不引入（会带来不可控的分布偏移） |

**结论**：把 2023–2025 的方法拆成"可迁移的机制"（bar mask、infilling、rerank），而不是"换主干"。

---

## 5. 新目录结构与职责

```
AI-generating-music/
├─ configs/                  # 唯一事实来源：数据/tokenizer/模型/训练/采样/评估
│  ├─ remi_small.yaml        # 主方案
│  └─ tsd_small.yaml         # 消融
├─ src/musicgen/
│  ├─ config.py              # dataclass + YAML + 点号覆盖
│  ├─ midi_io.py             # 零依赖 SMF 读写（不引入 mido/music21）
│  ├─ events.py              # 规范化：PPQ 重采样、网格吸附、去重/去重叠/复调上限
│  ├─ tokenizer.py           # REMI / TSD，词表可序列化、可人工审阅
│  ├─ dataset.py             # 按曲目划分、不跨曲窗口、移调增强
│  ├─ model.py               # TransformerLM + KV cache + 生成循环
│  ├─ sampling.py            # 采样策略 + REMI 语法状态机
│  ├─ train.py               # AMP、warmup-cosine、早停、断点续训
│  ├─ generate.py            # 续写/无条件生成 → Piece → MIDI
│  ├─ baselines.py           # random / unigram / Markov
│  ├─ metrics/               # 26 个指标 + 聚合 + bootstrap CI + 告警
│  └─ plots.py               # 钢琴卷帘、指标柱状图
├─ scripts/                  # 四个薄入口：prepare_data / train / generate / evaluate
├─ tests/                    # 31 个测试：SMF、tokenizer、模型、采样、数据、指标
├─ docs/                     # 本文件、ARCHITECTURE、EVALUATION
├─ legacy/                   # 旧 notebook / 旧权重 / 旧生成的 MIDI（只读留存）
└─ data/, runs/, reports/    # 生成物（gitignore）
```

**依赖方向**：`scripts → musicgen.*`，包内 `config/midi_io/events → tokenizer → dataset/model → train/generate → metrics`。
`metrics` 不 import `model`，保证指标可以在没有模型的情况下单独复算。

---

## 6. 迁移步骤与状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 旧产物留在根目录（沙箱不允许删除根目录文件；README 已注明可手动删） | ✅ |
| P1 | 零依赖 SMF 读写 + 全语料解析（92/92） | ✅ |
| P2 | 规范化 + REMI/TSD tokenizer + 无损往返 | ✅ |
| P3 | 按曲目划分 + 窗口数据集 + 移调增强 | ✅ |
| P4 | Transformer + KV cache + 语法约束采样 | ✅ |
| P5 | 训练/生成/评估脚本 + 26 指标 + 3 基线 + bootstrap | ✅ |
| P6 | 31 个测试 + 五份文档 | ✅ |
| P7 | 基线/消融/采样温度实验（ModelArts T4，约 40 分钟） | ✅ 见 RESULTS.md |
| P8 | bar-level attention mask / infilling 增广 / rerank | ⏳ roadmap，见 §4 |

---

## 7. 验收标准（可测量）

一次重构是否成功，用下面五条判断，而不是"听起来更高级"：

1. **表示无损**：`encode → decode` 的音符集合与规范化后的 Piece 完全一致（测试断言）。
2. **无泄漏**：`splits.json` 中 train/val/test 的曲名两两不相交（测试断言）。
3. **生成合法**：约束采样 400 步解码后，所有音符 `duration > 0` 且音高在 21–108（测试断言）。
4. **能赢基线**：在 test 集同长度续写任务上，模型在 `pitch_class_entropy / key_strength / motif_reuse / repetition_rate` 上不劣于 Markov 基线。
   —— 若赢不了，说明问题在训练预算或表示，而不是"架构不够新"。
5. **可复现**：同一条命令 + 同一个 seed 产出同样的划分、同样的报告结构；超参与词表随 checkpoint 一起保存。

---

## 8. 风险与已知局限

| 风险 | 现状 / 缓解 |
|---|---|
| 语料只有 92 首 | 这是硬上限：模型能学局部织体与和声习惯，学不到长曲式。报告只用同分布参考，不外推"古典风格"结论 |
| 中途变拍（17 首） | 只保留首个拍号；`audit.csv` 记录每首的拍号与 tempo 变化数，评估时可按子集过滤 |
| rubato（13 首 tempo 变化 >10） | 只保留主速度，不建模自由速度；生成结果按统一 BPM 渲染 |
| 单卡 2GB | 峰值 1.35GB，配置已留余量；更大的模型需要换卡或梯度检查点 |
| 只做了 1 个 seed | 92 首上多 seed 更诚实，但 1 seed × 45 分钟已是当前时间预算上限；`--seed` 与 `train.py` 已支持复跑 |
| 客观指标 ≠ 好听 | 所有指标都是代理量；`docs/EVALUATION.md` 明确写了每个指标"不能用来判断什么" |

---

## 9. 参考资料

- Huang & Yang, *Pop Music Transformer: Beat-based Modeling and Generation of Expressive Pop Piano Compositions*, ACM MM 2020. [arXiv:2002.00212](https://arxiv.org/abs/2002.00212)（REMI 的出处；网传"It's Time to Play"并不存在）
- Huang et al., *Music Transformer: Generating Music with Long-Term Structure*, ICLR 2019. [arXiv:1809.04281](https://arxiv.org/abs/1809.04281)
- Hsiao et al., *Compound Word Transformer*, AAAI 2021. [arXiv:2101.02402](https://arxiv.org/abs/2101.02402)
- Zeng et al., *MusicBERT*, ACL 2021 Findings. [arXiv:2106.05630](https://arxiv.org/abs/2106.05630)
- Dong et al., *Museformer*, NeurIPS 2022. [arXiv:2210.10349](https://arxiv.org/abs/2210.10349)
- Thickstun et al., *Anticipatory Music Transformer*, TMLR 2024. [arXiv:2306.08620](https://arxiv.org/abs/2306.08620)
- Dong et al., *Multitrack Music Transformer*, ICASSP 2023. [arXiv:2207.06983](https://arxiv.org/abs/2207.06983)
- Wang et al., *NotaGen*, 2025. [arXiv:2502.18008](https://arxiv.org/abs/2502.18008)
- Wu et al., *Fréchet Music Distance*, 2024. [arXiv:2412.07948](https://arxiv.org/abs/2412.07948)
- Wu et al., *CLaMP 2*, 2024. [arXiv:2410.13267](https://arxiv.org/abs/2410.13267)
- Holtzman et al., *The Curious Case of Neural Text Degeneration*, ICLR 2020. [arXiv:1904.09751](https://arxiv.org/abs/1904.09751)
- Lerch et al., *Survey on the Evaluation of Generative Models in Music*, 2025 preprint. [arXiv:2506.05104](https://arxiv.org/abs/2506.05104)
- MidiTok 文档（各 tokenizer 的适用性说明）：[miditok.readthedocs.io](https://miditok.readthedocs.io/en/latest/tokenizations.html)
