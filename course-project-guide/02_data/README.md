# 02 数据集选取、对齐制作与泄露审计（v5-pop909）

**本节交付**（成员 B，S5–S7）包括双语料数据卡、POP909 `beat_midi.txt` 强拍对齐与 CC64 延音展开实证、VGM-92 双切分冻结清单（主切分 `64/10/18` 见 [`v5_pop909_audit/splits_t18.json`](v5_pop909_audit/splits_t18.json)，复核切分 `74/9/9` 见 [`evidence/target/splits.json`](evidence/target/splits.json)）与延续性审计报告，以及跨曲库 0 泄露 / 域内同主题候选核查记录。核心证据归档于 [`v5_pop909_audit/`](v5_pop909_audit/pop909_manifest.json) 与 [`evidence/target/`](evidence/target/manifest.json)。

## 1. 双语料来源与定位

| 语料 | 领域与作用 | 实测规模与切分 | 关键预处理 |
|---|---|---|---|
| **POP909**（预训练源域） | 909 首中文流行钢琴编配（清晰主旋律 + 伴奏织体），与目标域在织体与乐谱拍节语义上高度同构，用于**全事件监督预训练** | **909 首 / 0 失败**，**5,252,677 token**，1,486,001 音符；按曲目哈希切分 **727 / 91 / 91** | `beat_midi.txt` 强拍锚定至 480 PPQ + CC64 延音展开 + 曲首/曲中过长空小节压缩 |
| **VGM-92**（微调与评测目标域） | 92 首 **JRPG / 视频游戏钢琴改编（VGM Piano）**（《最终幻想》《王国之心》《塞尔达》《宝可梦》等），定义续写目标分布 | **92 首 / 0 失败**，**293,166 token**，81,721 音符；主切分 **64 / 10 / 18**（测试集扩大 2×），复核切分 **74 / 9 / 9** | 统一 480 PPQ、1/16 网格、保留首拍号与主速度、去重与同音重叠截断、复调上限 10 |

### 领域命名澄清：`Classical Piano Midi Music` 是上游遗留目录名

目标库在仓库根目录的路径仍为 `Classical Piano Midi Music/midi_songs/`，沿用了公开教育数据集上游（[Skuldur/Classical-Piano-Composer](https://github.com/Skuldur/Classical-Piano-Composer/tree/15724e2600ff0a1d53afcdfb0565a095c74cf369/midi_songs) · [上游许可](https://github.com/Skuldur/Classical-Piano-Composer/blob/15724e2600ff0a1d53afcdfb0565a095c74cf369/LICENSE)）的目录命名，**仅用于兼容既有配置与脚本，不代表这 92 首是古典钢琴作品**。全部 92 份文件已按 Git blob 哈希与上游逐一核对一致，实际内容为旋律驱动的 VGM 钢琴改编。POP909 不随本仓库分发，按上游论文（Wang et al., ISMIR 2020）学术许可获取并置于 `data/raw/pop909/POP909/`。

## 2. POP909 真实节拍对齐与 CC64 延音展开实证

POP909 原始 MIDI 直接裸量化存在三大致命畸变（详见 `src/musicgen/pop909.py`）：

1. **617/909 首头部拍号被写成 `1/4`**，且带音频同步前导偏移（例如 `001.mid` 首拍在 `0.055333s` = 40 ticks，导致全曲整体偏离 1/16 网格）；
2. **365/909 首含多段 tempo map 变化**（最多 178 段），直接按 raw tick 量化产生持续拍点漂移；
3. **832/909 首广泛使用 CC64 延音踏板**，忽略踏板会导致 1 格极短音暴涨至 34.5%。

`src/musicgen/pop909.py` 与 `scripts/prepare_pop909.py` 通过分段积分 tempo map → 解析 `beat_midi.txt` 锚定强拍至 `bar_idx * beats_per_bar * 480` → 分段线性插值对齐音符 → 开启 `read_smf(..., apply_sustain_pedal=True)` 展开延音踏板 → 压缩曲首与曲中超长连续空小节，全部 909 首实测统计如下（来源：[pop909_manifest.json](v5_pop909_audit/pop909_manifest.json)）：

| 审计指标 | 实测值 | 工程意义 |
|---|---:|---|
| 处理曲目 / 失败数 | **909 / 0** | 全量无损转换（耗时 75.53 s） |
| 1/16 网格命中率（对齐前 → 对齐后） | 中位 **2.08% → 97.65%** | 均值 30.04% → **94.18%**，音符加权 30.74% → **94.45%** |
| 恢复真实拍号分布 | `4/4`: **880** 首 / `3/4`: **29** 首 | 彻底消除原始 `1/4` 假拍号 |
| CC64 延音展开后截断极短音（`<1/16` 格） | **2.29%**（33,998 / 1,486,001） | 1 格音符占 21.87%，截断长音仅 0.48%；平均时值 **4.67 格**（中位 3.0 格） |
| 空小节压缩与保留率 | 曲首 **646** 节 / 曲中 **17** 节 | 曲目保留比例中位 **97.46%**；平均密度 **19.99 音/小节**（中位 20.04） |
| 词表与目标域一致性 | **206 tokens（100% 逐 token 同构）** | 预训练无需时值屏蔽补丁，直接实施全事件联合监督 |

## 3. VGM-92 双切分与原曲节奏延续性审计

### 3.1 目标语料规范化与双切分

92 首 VGM 原始 PPQ 跨度 48–1024（74 首首拍号 4/4，36 首含多速度事件、最多 896 个）；规范化解析 83,707 音符，合并 1,986 重复后保留 **81,721 音符**（另有 3,179 次同音重叠截短），编码为 **293,166 token**（单曲中位 2,589，最大 12,301，词表 **206**）。详见 [目标清单](evidence/target/manifest.json) 与 [目标清洗审计](evidence/target/audit.csv)。

为克服历史 9 首测试集统计检验力偏弱的问题，`v5-pop909` 采用双切分设计（均按曲名稳定哈希切分，短曲在 `WindowDataset` 中右填充 `<pad>` 且损失忽略，零曲目丢失）：

- **主切分 `64 / 10 / 18`**（`configs/remi_small_test18.yaml` → `data/processed_v5_test18`，冻结曲目清单归档于 [`v5_pop909_audit/splits_t18.json`](v5_pop909_audit/splits_t18.json)）：独立测试集扩大 2 倍至 **18 首**，348 训练窗 / 34 验证窗，支撑主线 5 种子纯自由解码配对检验。
- **复核切分 `74 / 9 / 9`**（`configs/remi_small.yaml` → `data/processed`，冻结曲目清单归档于 [`evidence/target/splits.json`](evidence/target/splits.json)）：418 训练窗 / 22 验证窗，用于完整 2×2 初始化 × 移调增广消融与跨切分稳健性复核。

### 3.2 原曲节奏延续性实证诊断（为什么摒弃固定节奏模板）

对全部 92 首原曲在 8.0s 完整小节接缝处执行 `scripts/eval_multiseed.py --audit-continuity`（完整报告见 [vgm92_continuity_audit.md](v5_pop909_audit/vgm92_continuity_audit.md)）：

| 划分 | 曲数 | 真实接缝 `\|log2\|` 中位 [IQR] / p90 | 真实连续 Groove 中位 | 硬复制末 2 小节模板 Jaccard 中位 | 完整小节逐格一致率均值 | 稀疏前奏（<4 音/节） | 稀疏转密突增（≥2×） |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 74 | 0.283 [0.419] / 0.847 | 0.871 | 0.780 | 0.451 | 5/74 (6.8%) | 4/74 (5.4%) |
| val | 9 | 0.138 [0.080] / 0.758 | 0.887 | 0.661 | 0.413 | 0/9 (0.0%) | 1/9 (11.1%) |
| test | 9 | 0.263 [0.265] / 1.078 | 0.875 | 0.744 | 0.419 | 2/9 (22.2%) | 1/9 (11.1%) |
| **all** | **92** | **0.258 [0.418] / 0.860** | **0.875** | **0.778** | **0.444** | **7/92 (7.6%)** | **6/92 (6.5%)** |

真实原曲在 8.0s 接缝处存在显著密度发展（如 `ff8-lfp` 由 1.00 跃升至 6.71 音/小节，`|log2|=2.747`），硬复制前奏末 2 小节模板仅能匹配 **44.4%** 的完整小节。该审计直接确立了 v5 采用**纯自由解码**而非硬模板复读的方法论基础。

## 4. 数据泄露审计与敏感性边界

1. **跨曲库泄露审计（POP909 vs VGM-92）**：POP909 为中文流行钢琴编配（909 首），VGM-92 为 JRPG/游戏钢琴改编（92 首），跨曲库 **0 曲目重合、0 泄露**。
2. **VGM-92 域内同主题候选披露**：基于移调不变 12 事件窗口核查，发现 `FF4`（train）与 `ff4_piano_collections-main_theme`（test）存在 108 个重叠窗口（占较小集合的 **37.1%**），属于同主题不同编配候选。为保持可复现性，主切分保留原始确定性哈希划分，同时在 [docs/RESULTS.md](../../docs/RESULTS.md#32-主线配对检验完整-22-与双敏感性复核) 中显式给出**剔除该曲后的 N=17 敏感性复核**——剔除后 `in_key_ratio`（0.870 vs 0.774，`p_perm=0.0002`）与 `clash_rate`（0.038 vs 0.080，`p_perm=0.0002`）双指标均更加显著。

## 5. 从原始 MIDI 重建全部数据

以下命令均在**仓库根目录**运行：

```powershell
# 1) 重建 POP909 预训练语料（需先将 POP909 解压至 data/raw/pop909/POP909）
python scripts/prepare_pop909.py --config configs/remi_pop909_pretrain.yaml --root data/raw/pop909/POP909 --out data/processed_pop909

# 2) 重建 VGM-92 主切分（64/10/18，扩大测试集）
python scripts/prepare_data.py --config configs/remi_small_test18.yaml --out data/processed_v5_test18

# 3) 重建 VGM-92 复核切分（74/9/9，2×2 消融对照）
python scripts/prepare_data.py --config configs/remi_small.yaml --out data/processed

# 4) 验证三份语料词表 100% 逐 token 一致（206 tokens）
python -c "import json; from pathlib import Path; v=[json.loads((Path(d)/'vocab.json').read_text(encoding='utf-8'))['tokens'] for d in ('data/processed_pop909','data/processed_v5_test18','data/processed')]; assert v[0]==v[1]==v[2]; print('OK vocab =', len(v[0]))"

# 5) 复现原曲延续性审计
python scripts/eval_multiseed.py --audit-continuity --data data/processed --out reports/continuity_audit
```
