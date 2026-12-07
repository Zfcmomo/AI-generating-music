# 架构与数据流

## 1. 分层

```
         scripts/                     四个薄入口，只做参数解析与调用
             │
   ┌─────────┴──────────┐
   │                    │
train.py            evaluate.py  generate.py  prepare_data.py
   │                    │            │
   ▼                    ▼            ▼
musicgen.train    musicgen.metrics  musicgen.generate
   │                    ▲            │
   ├── dataset ─────────┘            ├── sampling
   ├── model ────────────────────────┘
   ├── tokenizer ── events ── midi_io
   └── config
```

**依赖方向单向**：`metrics` 不 import `model`，所以指标可以在没有 checkpoint 的情况下独立复算；
`midi_io` 不 import 任何第三方库，保证解析行为不随依赖版本漂移。

## 2. 数据流

```
*.mid ──read_smf──▶ Piece(notes, ppq, tempos, time_signatures)
         │
         ▼ normalize_piece()            # events.py
   Piece@480PPQ, 1/16 网格, 去重叠/去重/复调上限, 单拍号单速度
         │
         ▼ tokenizer.encode()           # tokenizer.py
   [BOS, TimeSig_4_4, Pos_0, Pitch_60, Vel_4, Dur_2, ...]
         │
         ▼ WindowDataset                # dataset.py
   (x, y) 各 1024 长；窗口不跨曲目；训练集可随机移调
         │
         ▼ TransformerLM                # model.py
   logits (B, T, V) → cross entropy
```

### REMI token 序列长什么样

```
<bos> TimeSig_4_4 Pos_0 Pitch_33 Vel_6 Dur_3 Pitch_40 Vel_6 Dur_3 ...
      └ 拍号       └第0格  └ 同一格上的每个音：Pitch → Vel → Dur

... Dur_3 Bar Pos_0 Pitch_36 Vel_5 Dur_2 ...
          └ 进入下一个小节
```

- `encode()` **不在第 0 小节前发 `Bar`**：`Bar` 只在进入下一小节时出现（与 `course-project-guide/03_model/README.md` 的说明一致）；连续多个 `Bar` = 空小节；
- 同一个 `Position` 下可以有多个 `Pitch` 组 —— 这就是和弦；
- `Duration` 是显式时长（1–64 格），不依赖 note-off 推导。

## 3. 张量形状

| 位置 | 形状 | 说明 |
|---|---|---|
| 输入 token | `(B, T)` int64 | T=1024（含目标偏移） |
| embedding | `(B, T, 192)` | d_model=192 |
| attention | `(B, 6, T, 32)` | 6 头，head_dim=32，RoPE 作用于 q/k |
| MLP（SwiGLU） | `(B, T, 512)` | 8/3·d 向上取整到 64 |
| logits | `(B, T, 206)` | 与 embedding 共享权重；238 是启用 32 个 Tempo token 的历史 v2/v3 词表 |
| KV cache（推理） | 每层 `(B, 6, t, 32)` | 单 token 步进，t 单调增长 |

显存实测（batch 16×1024，AMP）：**1.35GB**。T4 15GB 上严重欠载，说明瓶颈是模型规模而不是显存。

## 4. 模块职责

| 文件 | 职责 | 关键点 |
|---|---|---|
| `midi_io.py` | SMF 读写 | 零依赖；running status、velocity=0 视为 note-off、跳过 SysEx；format 1 写出 |
| `events.py` | 规范化 | PPQ 重采样、网格吸附、同音高重叠截断、复调上限；每一步都有审计计数 |
| `tokenizer.py` | 事件 ↔ token | REMI / TSD 两套；词表可 JSON 序列化；编解码**无损**（实测 92/92） |
| `dataset.py` | 划分与切片 | 按曲目哈希切分；窗口不跨曲；移调增广在 token id 空间完成，无需重解码 |
| `plan.py` | 节奏骨架 | 从前奏抽节奏模式并按输出小节铺开成强制解码计划；槽显式标 `pitch`/`velocity`；预算不足直接报错，不裁 prompt |
| `model.py` | Transformer | Pre-Norm + RMSNorm + RoPE + SwiGLU + 权重共享；`generate()` 支持 KV cache |
| `sampling.py` | 采样与约束 | 温度 / top-k / top-p / 重复惩罚；REMI 与 TSD 各自的语法状态机 |
| `phrase.py` | 四小节乐句试点 | 先强制骨架前缀，再在下一个外小节边界前自由采样；可选每小节密度上限；上下文不足记为失败而非截断 |
| `melody.py` | 旋律候选 | 启发式保留「新起音的最高音」，并在下一保留起音处截短重叠成单音；**不是声部分离**，需人工核查 |
| `motif.py` | 动机提示原型 | 从人工确认的旋律候选映射节奏槽，对对应音高槽按 `-1.0 ×` 音高绝对差扣分；软提示，不强制复制 |
| `train.py` | 训练 | AMP、warmup-cosine、梯度累积、按 token 加权验证、早停、断点续训 |
| `checkpoint.py` | 权重读取兼容层 | 统一 `torch.load` 的 `weights_only` 参数，兼容 PyTorch 2.0–2.6+ |
| `baselines.py` | 基线 | random / unigram / order-1 Markov，共用同一采样器 |
| `metrics/` | 指标 | 25 个标量 + 分布距离 + bootstrap CI + 告警 |
| `generate.py` | 推理入口 | 续写 / 无条件；prompt 超长时保留尾部并重新加 BOS（RoPE 相对位置） |
| `audio.py` | 离线渲染 | 纯 numpy 五谐波加法合成；共享增益、同一时间轴，用于 A/B 与试听 |
| `piano_audio.py` | SoundFont 渲染（可选） | 依赖 `tinysoundfont`、Python ≥3.10；不打开音频设备，显式 bank/preset，保留 note-off 释放 |

## 5. 关键设计取舍

1. **为什么不用 music21 / mido**：解析慢、对异常 MIDI 容忍度低、会静默丢音符；自写 SMF 解析只有 200 行，换来确定性与零依赖。
2. **为什么先规范化再 tokenize**：语料 PPQ 从 48 到 1024 不等，直接 tokenize 会让时间轴随文件漂移。
3. **为什么词表只有 206**：力度 8 档、无 Chord/Tempo token。`Bar`(1) + `Position`(32) + `Pitch`(88) + `Duration`(64) + `Velocity`(8) + `TimeSig`(9) + 特殊符号(4) = 206；238 是启用 32 个 Tempo token 时的历史 v2/v3 词表。92 首里更细的粒度只会制造稀疏度。
4. **为什么约束解码**：2.7M 参数学不全语法，但语法是确定的；用状态机保证 `Pitch→Velocity→Duration` 与 Position 不越界。
5. **为什么指标不合成总分**：四个维度不可互相补偿，见 `docs/EVALUATION.md`。

## 6. 扩展点

| 想做的事 | 改哪里 |
|---|---|
| 新分词方案（CPWord / Octuple / BEAT） | 在 `tokenizer.py` 加类，实现 `encode/decode/build_vocab/config`，注册到 `TOKENIZER_REGISTRY`；采样器按词表类型选状态机 |
| 新架构（如 bar-level attention mask） | 在 `model.py` 加 `*LM` 类，在 `build_model` 注册；保持 `forward(idx, targets, past_kv, use_cache)` 签名 |
| 新指标 | `metrics/core.py` 实现 + 注册 `METRIC_SPECS` + 在 `compute_metrics` 调用（详见 EVALUATION.md §7） |
| 新基线 | `baselines.py` 实现 `logits()`，注册到 `make_baseline` |
| 新训练增强 | `dataset.py`（数据层）或 `train.py`（优化层），并新增配置字段 |

## 7. 配置

`configs/*.yaml` 是唯一事实来源，七段：`run / data / tokenizer / model / train / sampling / eval`。
命令行可点号覆盖：`--override train.lr=2e-4 data.transpose_aug=6`。
未知字段会直接报错（防止拼写错误静默生效）；tokenizer 配置与已处理数据不一致时训练会拒绝启动。
