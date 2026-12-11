# 架构与数据流

## 1. 分层

```text
       scripts/                           薄命令行入口，负责参数解析、编排与报告落盘
          │
  ┌───────┼─────────────┬──────────────┬─────────────────┐
  ▼       ▼             ▼              ▼                 ▼
prepare_  prepare_   train.py    eval_multiseed.py   evaluate.py /
pop909.py data.py        │        (5 种子纯自由评测)   generate.py
  │       │              │              │                 │
  ▼       ▼              ▼              ▼                 ▼
musicgen.pop909    musicgen.train  musicgen.generate  musicgen.metrics
  │       │              │              │                 ▲
  └───┬───┘              ├── dataset ───┼─────────────────┘
      │                  ├── model ─────┤
      │                  │              ├── sampling + prompt_cut
      └─────► tokenizer ── events ── midi_io
                         └── config / checkpoint / plots / audio / piano_audio
```

**依赖方向单向**：`metrics` 不 import `model`，指标可在无 checkpoint 时独立复算；`midi_io` 零第三方依赖，保证 SMF 解析与 CC64 延音展开行为完全确定；`pop909` 仅依赖标准库与 `midi_io`/`events`。

## 2. 数据流

### 2.1 POP909 源域预处理流（`prepare_pop909.py` + `pop909.py`）

```text
POP909/{id}/{id}.mid + beat_midi.txt
   │
   ▼ read_smf(..., apply_sustain_pedal=True)     # midi_io.py：展开 CC64 延音踏板
   │
   ▼ align_piece_to_beats()                      # pop909.py：分段积分 tempo map → 强拍锚定至 480 PPQ
   │                                             # 恢复真实拍号(4/4, 3/4)与速度、处理弱起拍、压缩过长空小节
   ▼ normalize_piece()                           # events.py：1/16 网格吸附、去重、截断同音高重叠、复调上限
   │
   ▼ REMITokenizer.encode()                      # tokenizer.py：206 词表，与目标域逐 token 完全同构
   │
   ▼ data/processed_pop909/                      # 909 首（727/91/91），5,252,677 tokens
```

### 2.2 VGM-92 目标域与训练推理流

```text
Classical Piano Midi Music/midi_songs/*.mid (92 首 VGM 钢琴改编)
   │
   ▼ read_smf() → normalize_piece()              # midi_io.py + events.py（480 PPQ，1/16 网格）
   │
   ▼ tokenizer.encode()                          # tokenizer.py（206 词表）
   │
   ▼ piece_split() + WindowDataset               # dataset.py：按曲目哈希切 64/10/18 或 74/9/9
   │                                             # 窗口长度 1024，不跨曲，短曲右填充 <pad>（损失忽略）
   ▼ TransformerLM                               # model.py：6 层 / d=192 / 2.70M，RoPE + RMSNorm + SwiGLU
   │
   ▼ cut_prompt() → Generator.continue_free()    # prompt_cut.py + generate.py + sampling.py
                                                 # 完整小节边界切前奏 + 强制首个 Bar 进下一小节 + 语法状态机纯自由采样
```

### REMI token 序列格式

```text
<bos> TimeSig_4_4 Pos_0 Pitch_33 Vel_6 Dur_3 Pitch_40 Vel_6 Dur_3 ...
      └ 拍号       └第0格  └ 同一格上的每个音：Pitch → Vel → Dur

... Dur_3 Bar Pos_0 Pitch_36 Vel_5 Dur_2 ...
          └ 进入下一个小节
```

- `encode()` **不在第 0 小节前发 `Bar`**：`Bar` 只在进入下一小节时出现；连续多个 `Bar` 表示空小节；
- 同一个 `Position` 下可出现多个按音高升序排列的 `Pitch → Vel → Dur` 组，自然表达复调与和弦；
- `Duration` 为显式时长（1–64 格，即 1/16 音符到 4 小节），避免 note-off 悬空。

## 3. 张量形状与计算资源

| 位置 | 形状 | 说明 |
|---|---|---|
| 输入 token | `(B, T)` int64 | `T=1024`（训练窗口步长 512，验证步长 1024） |
| Embedding | `(B, T, 192)` | `d_model=192`，与输出线性层共享权重 |
| Attention | `(B, 6, T, 32)` | 6 头，`head_dim=32`，RoPE（`theta=10000`）作用于 `q`/`k` |
| MLP（SwiGLU） | `(B, T, 512)` | `8/3 · d` 向上取整至 64 |
| Logits | `(B, T, 206)` | 206 词表（总可训练参数 **2,696,256**） |
| KV cache（推理） | 每层 `(B, 6, t, 32)` | 单 token 自回归步进，`t` 单调增长 |

实测 CUDA 峰值显存（`batch=16 × 1024`，AMP FP16）：**1,350.8–1,383.3 MB**。单卡 2GB 显存即可本地调试，华为云 ModelArts T4 上 POP909 4,000 步全量预训练仅耗时 **330.7 秒**（~5.5 分钟），单次目标域微调仅 **25–33 秒**。

## 4. 核心模块职责

| 文件 | 职责 | 关键实现 |
|---|---|---|
| `src/musicgen/midi_io.py` | SMF 读写与踏板展开 | 零第三方依赖；支持 running status、`vel=0` note-off、跳过 SysEx，内置可选 `apply_sustain_pedal=True` 展开 CC64 延音踏板 |
| `src/musicgen/pop909.py` | POP909 真实节拍对齐 | 分段积分 MIDI tempo map（`ticks_to_seconds`）；解析 `beat_midi.txt` 锚定强拍至 480 PPQ，推断真实拍号与 BPM，处理弱起拍并压缩过长空小节，输出逐曲 `AlignStats` |
| `src/musicgen/events.py` | 乐谱事件规范化 | 统一 480 PPQ 与 1/16 网格、保留首拍号与主速度、去同起音重复、截断同音高重叠、限制最大复调，全程记录审计计数 |
| `src/musicgen/tokenizer.py` | 事件 ↔ token 编解码 | REMI（206 词表）与 TSD（消融对照）；支持 JSON 序列化；REMI 编解码在 92 首目标语料上往返无损 |
| `src/musicgen/dataset.py` | 曲目级划分与滑窗 | 按曲名稳定哈希切分（支持 `64/10/18` 与 `74/9/9`）；窗口不跨曲；短曲右填充 `<pad>` 并在损失中忽略；训练集移调增广在 token id 空间原地完成 |
| `src/musicgen/config.py` | 配置加载与校验 | 解析 `configs/*.yaml`（7 段配置），支持 `--override a.b=c` 点号覆盖；未知字段立即报错 |
| `src/musicgen/model.py` | Decoder-only Transformer | Pre-Norm + RMSNorm + RoPE + SwiGLU + 权重共享；`forward` 支持 KV cache 增量推理 |
| `src/musicgen/train.py` | 训练引擎 | AMP、warmup-cosine 学习率调度、梯度累积、按有效 token 加权验证 NLL、早停、`--init-from` 迁移与 `--resume` 续训 |
| `src/musicgen/checkpoint.py` | 权重兼容加载 | 统一 `torch.load` 的 `weights_only` 兼容处理（PyTorch 2.0–2.6+） |
| `src/musicgen/sampling.py` | 约束采样器 | 温度、top-k、top-p、滑动窗口重复惩罚（`repetition_window`）；REMI 与 TSD 语法状态机（确保 `Pitch→Vel→Dur`、小节内 `Position` 单调不减、同位置不重复音高、持续音不重触） |
| `src/musicgen/prompt_cut.py` | 完整小节边界前奏切分 | `cut_prompt()` 确保前奏严格切在完整小节线（`Dur`/`Bar` 收尾），区分 `boundary_seconds` 与 `last_note_seconds`；`bars_for_seconds()` 按真实拍号与速度换算固定窗口小节数 |
| `src/musicgen/generate.py` | 纯自由解码推理入口 | 封装 `Generator`；自由续写显式喂入首个 `Bar` 进入下一小节，校验模型与数据词表逐 token 一致，严格区分前奏与续写时间轴 |
| `src/musicgen/baselines.py` | 统计基线 | `random` / `unigram` / `order-1 Markov`，共用同一约束采样器 |
| `src/musicgen/metrics/` | 26 维客观指标与报告 | `core.py` 计算调性、节奏、织体、旋律、结构、密度、力度 26 项标量；`report.py` 计算分布 JS 散度、Bootstrap 95% CI 与失效告警 |
| `src/musicgen/plots.py` | 曲线与卷帘绘图 | 训练/验证曲线（自动换算 Step + Epoch 双轴）与钢琴卷帘对比图 |
| `src/musicgen/audio.py` | 离线加法合成渲染 | 纯 NumPy 五谐波钢琴加法合成，支持共享增益（`shared_peak`）保证 A/B 试听同一前奏响度严格一致 |
| `src/musicgen/piano_audio.py` | SoundFont 采样渲染（可选） | 依赖 `tinysoundfont` 与公开 SF2 音源，显式设定 bank/preset 并保留 note-off 释放 |

### 核心编排脚本（`scripts/`）

- `scripts/prepare_pop909.py`：调用 `pop909.py` 与 `events.py`/`tokenizer.py` 构建 909 首全量预训练语料与对齐审计表。
- `scripts/prepare_data.py`：构建 VGM-92 目标语料（`configs/remi_small_test18.yaml` 输出 `64/10/18`，`configs/remi_small.yaml` 输出 `74/9/9`）。
- `scripts/eval_multiseed.py`：执行多随机种子纯自由解码配对评测（固定小节窗口、覆盖率检查、逐曲均值聚合、零 SciPy 依赖的精确符号/置换/Bootstrap 检验）以及原曲节奏延续性审计（`--audit-continuity`）。
- `scripts/evaluate.py`：执行 26 维标准评测（含 `random`/`unigram`/`markov` 基线对照与分布 JS 散度）。

## 5. 关键设计取舍

1. **为什么自写零依赖 `midi_io.py`**：第三方库对非标准 MIDI 容忍度不一且易静默丢音；约 200 行自研 SMF 解析器换来跨平台确定性，并能干净植入 CC64 延音踏板展开逻辑。
2. **为什么用 POP909 真实节拍对齐替代裸 tick 量化**：POP909 原始 MIDI 含 617 首 `1/4` 假拍号与音频前导偏移（对齐前网格命中率中位仅 2.08%）；锚定 `beat_midi.txt` 后命中率达 97.65%，使源域的 `Bar/Position/Duration` 语义与目标域完全对齐，从而支持无补丁的全事件监督预训练。
3. **为什么选择 206 词表**：`Bar`(1) + `Position`(32) + `Pitch`(88) + `Duration`(64) + `Velocity`(8) + `TimeSig`(9) + 特殊符号(4) = **206**。关闭 `Tempo` token（每曲仅出现一次，无条件学习价值）并将力度压缩至 8 档，在 92 首小语料上避免词表稀疏。
4. **为什么采用纯自由解码而非固定节奏骨架**：对全部 92 首原曲的延续性实证审计（[vgm92_continuity_audit.md](../course-project-guide/02_data/v5_pop909_audit/vgm92_continuity_audit.md)）表明，硬复制前奏末 2 小节模板的完整小节逐格一致率均值仅 0.444，且 7.6% 曲目为稀疏前奏（如 `ff8-lfp` 接缝后密度突增 6.7 倍）；固定骨架会永久锁死稀疏前奏，因此 v5 全面转向语法约束下的纯自由解码，并用多随机种子配对检验如实度量模型自身能力。

## 6. 配置规范

`configs/*.yaml` 是数据与训练配方的唯一事实来源，共 6 份（`remi_pop909_pretrain.yaml`、`remi_ft_pop909.yaml`、`remi_small_test18.yaml`、`remi_small.yaml`、`tsd_small.yaml`、`course_smoke.yaml`），均按 `run / data / tokenizer / model / train / sampling / eval` 七段组织。命令行通过 `--override train.lr=1e-4 data.transpose_aug=6` 动态覆盖，未知键或词表不匹配均会立即报错终止。
