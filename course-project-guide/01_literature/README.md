# 01 论文阅读与技术选型

本节回答三个核心问题：为什么用显式小节和拍位表示 MIDI（REMI）、为什么采用因果 Transformer + RoPE 进行全事件监督预训练与纯自由续写，以及为什么必须结合多随机种子配对统计与离线盲听进行评估。组内交付一页文献对照、一页 MIDI→REMI 示例讲解幻灯片和各自报告所需的原文引用。[重构与选型背景](../../docs/REFACTOR_PLAN.md)

## 五篇核心文献怎么读

| 文献 | 阅读重点 | 项目中的对应关系（v5-pop909） |
| --- | --- | --- |
| Yu-Siang Huang、Yi-Hsuan Yang，*Pop Music Transformer: Beat-based Modeling and Generation of Expressive Pop Piano Compositions*，ACM Multimedia 2020 | 显式 `Bar / Position / Duration` 如何让节拍与结构成为可学习对象？读摘要与 REMI 编码设计。[论文](https://arxiv.org/abs/2002.00212) | **核心表示范式。** 本项目采用 206 词表 REMI（`Bar`、`Position`、`Pitch`、`Velocity(8 档)`、`Duration(1–64 格)`、`TimeSig`，关闭稀疏的 Tempo token），并保留 TSD 分词用于消融对照。[分词实现](../../src/musicgen/tokenizer.py) |
| Cheng-Zhi Anna Huang 等，*Music Transformer*，arXiv 2018 / ICLR 2019 | 相对位置注意力如何支持长距离动机呼应与给定前奏续写？读摘要、相对位置机制与续写任务设置。[论文](https://arxiv.org/abs/1809.04281) | **架构与续写任务范式。** 项目实现 6 层 / d=192 / 2.70M 参数的因果 decoder-only Transformer，以 RoPE 替代经典相对位置偏置，配合 RMSNorm + SwiGLU + KV cache 支持高效自回归续写。[模型实现](../../src/musicgen/model.py) |
| Ziyu Wang 等，*POP909: A Pop-song Dataset for Music Arrangement Generation*，ISMIR 2020 | POP909 的主旋律/伴奏织体结构与 `beat_midi.txt` 节拍标注如何组织？读数据集采集与节拍对齐说明。[论文](https://arxiv.org/abs/2008.07142) | **同构预训练源域。** 项目将 POP909 909 首钢琴编配经 `beat_midi.txt` 强拍锚定（网格命中率中位 2.08% → 97.65%）与 CC64 延音展开后，作为与 VGM-92 高度同构的全事件监督预训练语料。[对齐实现](../../src/musicgen/pop909.py) |
| Yashan Wang 等，*NotaGen: Advancing Musicality in Symbolic Music Generation with Large Language Model Training Paradigms*，2025 预印本 | 符号音乐的「预训练 → 域内微调 → 偏好对齐」范式与空小节过滤工程细节（§3.1）。[论文](https://arxiv.org/abs/2502.18008) | **训练范式参照与工程启发。** 本项目呼应其预训练→微调两阶段范式，并借鉴 §3.1 压缩曲首与曲中过长连续空小节防止退化；NotaGen 的 ABC 乐谱表示、大模型规模与 CLaMP-DPO 归属原论文，作对比讨论。[调参证据](../05_tuning/README.md) |
| Alexander Lerch 等，*Survey on the Evaluation of Generative Models in Music*，2025 预印本 | 如何区分似然指标、客观音乐指标与主观听评，避免「单指标误判」？[论文](https://arxiv.org/abs/2506.05104) | **评估体系理论依据。** 支撑本项目拒绝单一 NLL 或总分：用 `eval_multiseed.py` 5 种子纯自由解码防伪重复配对检验 + 26 维多样性验证 + 共享增益 A/B 试听分别回答不同维度的质量问题。[评估体系](../../docs/EVALUATION.md) |

## 把阅读转化为 S1–S4 汇报证据（成员 A）

1. **真实 MIDI → REMI 事件流拆解**：选取目标语料中约 1 小节的真实前奏，对照展示钢琴卷帘与 `TimeSig / Pos / Pitch / Vel / Dur / Bar` token 序列，解释同一起音位置上多音升序排列如何自然表达复调与和弦，以及 `Duration` 显式时长为何避免悬空 Note-On。
2. **阐明 206 词表与状态机约束**：结合 `src/musicgen/tokenizer.py` 与 `src/musicgen/events.py` 说明 8 档力度与关闭 `Tempo` token 的工程权衡，并用 `baselines.py`（`random` / `unigram` / `Markov`）展示共享同一语法状态机的公平对比基线。
3. **对应文献评估观与盲听后端**：结合 Lerch et al. (2025) 阐述本项目为何同时报告多随机种子自由解码、26 维防复读指标与离线盲听工具（`deploy/listening-results/` 与 `scripts/make_listening_test.py`、`scripts/collect_submissions.py`）。

## 提交前检查

- [ ] 文献对照表包含全部 5 篇论文的准确作者、年份、原文链接及与 `v5-pop909` 的精确对应关系。
- [ ] S1–S4 幻灯片包含真实 MIDI 到 REMI 206 词表事件序列的直观示例，明确区分原论文成果与本项目自研实现。
- [ ] 盲听页面与提交汇总工具（`test_tokenizer.py`、`test_collect_submissions.py`）通过测试且口径与 [docs/EVALUATION.md](../../docs/EVALUATION.md) 一致。
