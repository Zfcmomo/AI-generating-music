# 多随机种子纯自由解码配对评测报告

## 评测配置

- 数据目录：`data/processed_v5_test18`（split=`test`，曲目数=`18`）
- 随机种子：`[1337, 2024, 3407, 42, 777]`（每模型 `90` 次自由解码试验）
- 续写窗口：前奏目标 `8.0s`（完整小节边界，上限 `320` token），续写目标 `12.0s`（固定小节窗口 `[seam_bar, seam_bar + window_bars)`，不补静音）
- 采样超参：`T=1.0`, `top_k=40`, `top_p=0.95`, `rep_pen=1.05` (win=64), `constrained=True`
- 配对检验基准模型：`pop909_zeroshot` | 代码哈希：`36d54710b8fd`

| 模型标签 | Checkpoint | SHA256(12) | 窗口覆盖率 (covered/total) | 至少1种子覆盖曲数 |
|---|---|---|---:|---:|
| pop909_zeroshot | `runs\pop909_pretrain\checkpoints\best.pt` | `49a96599acf4` | 80/90 (88.9%) | 17/18 |

## 核心指标汇总（逐曲跨成功种子均值 → 再跨曲均值，无伪重复）

| 模型 | notes/bar | mean_dur | in_key ↑ | pc_ent | clash ↓ | groove | seam \|log2\| | pc_js ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **human_ref (真曲)** | 13.343 | 3.644 | 0.879 | 0.731 | 0.037 | 0.863 | 0.396 | 0.146 |
| pop909_zeroshot | 17.749 | 3.363 | 0.917 | 0.780 | 0.025 | 0.856 | 0.833 | 0.237 |

## 全样本参考汇总（全部成功试验 pieces × seeds，均值 / 中位数）

| 模型 | notes/bar | mean_dur | in_key ↑ | pc_ent | clash ↓ | groove | seam \|log2\| | pc_js ↓ |
|---|---|---|---|---|---|---|---|---|
| pop909_zeroshot | 17.283 / 16.000 | 3.456 / 2.496 | 0.916 / 0.938 | 0.781 / 0.767 | 0.025 / 0.016 | 0.853 / 0.875 | 0.862 / 0.678 | 0.241 / 0.205 |

## 与人类真实续写（human_ref）的贴近度（逐曲均值）

重点关注 `|notes_per_bar - human_ref|` 与 `seam_abs_log2_density` 是否贴近人类真曲分布：

| 模型 | notes/bar (vs human Δ) | \|notes/bar - human\| MAE ↓ | seam \|log2\| (vs human Δ) | \|seam \|log2\| - human\| MAE ↓ | \|groove - human\| MAE ↓ | \|mean_dur - human\| MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| pop909_zeroshot | 17.749 (+4.731) | **4.731** | 0.833 (+0.424) | **0.428** | 0.087 | 1.333 |
## 原曲节奏延续性附注

完整统计见唯一权威副本 [vgm92_continuity_audit.md](../../../02_data/v5_pop909_audit/vgm92_continuity_audit.md) 与同目录 `vgm92_continuity_audit.json`。
- 全体原曲（N=92）：真实 `seam_abs_log2_density` 中位=0.258（IQR=0.418，p90=0.860），硬复制末2小节模板起音 Jaccard 中位=0.778，稀疏前奏占比=7.6%。

