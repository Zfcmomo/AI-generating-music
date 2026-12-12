# 05 调优与实验证据索引（`evidence/`）

本目录按权威层级归档 `v5-pop909` 分支的全部轻量化定量证据（零历史废弃归档残留），所有数字均可从本目录 CSV / JSON / JSONL 文件直接复算。

| 目录 / 文件 | 权威层级 | 切分 / 词表 | 包含内容与引用口径 |
|---|---|---|---|
| [v5_multiseed_test18/](v5_multiseed_test18/summary.md) | **主线核心证据** | `64/10/18` · 206 词表 | 18 首独立测试曲 × 5 种子纯自由解码配对检验：[summary.md](v5_multiseed_test18/summary.md)（`ft_pop909_t18_aug6 vs scratch_t18_aug6`）、[aug0_summary.md](v5_multiseed_test18/aug0_summary.md)（`ft_pop909_t18_aug0` 敏感性复核）、[zeroshot_summary.md](v5_multiseed_test18/zeroshot_summary.md) & [three_tier_comparison.json](v5_multiseed_test18/three_tier_comparison.json)（Zero-shot POP909 三阶因果拆解）、`per_piece.csv` / `per_trial.csv`、[vgm92_continuity_audit.md](../../02_data/v5_pop909_audit/vgm92_continuity_audit.md)（唯一权威副本）、26 维标准报告（[ft_pop909_t18_aug6_report.md](v5_multiseed_test18/ft_pop909_t18_aug6_report.md) · [scratch_t18_aug6_report.md](v5_multiseed_test18/scratch_t18_aug6_report.md)）及 4 首案例 MIDI（`case_study/`）。 |
| [v5_multiseed_74/](v5_multiseed_74/summary.md) | **完整 2×2 消融复核** | `74/9/9` · 206 词表 | 9 首测试曲 × 5 种子 `{scratch, ft_pop909} × {aug=0, aug=±6}` 完整 2×2 消融：[summary.md](v5_multiseed_74/summary.md)、`summary.json`、`per_piece.csv`、`per_trial.csv`，支撑「移调增广双刃剑」与「POP909 纯预训练 9/9 全胜」结论。 |
| [runs/](runs/) | **全量训练日志与曲线** | POP909 + VGM-92 · 206 词表 | 8 个 v5 训练 run（`pop909_pretrain`、`ft_pop909_t18_aug6`、`ft_pop909_t18_aug0`、`scratch_t18_aug6`、`ft_pop909_lr1e4_aug6`、`ft_pop909_lr1e4_aug0`、`scratch_92_v5_aug6`、`scratch_92_v5_aug0`）的 `config.json`、`metrics.jsonl`、`run_summary.json` 与统一 220 DPI Step+Epoch 双轴 `curves.png`。 |
| [v5_temp_sweep/](v5_temp_sweep/v5_temp_sweep_summary.json) | **冻结权重扫温、分类型控温与惩罚窗诊断** | `64/10/18` · 206 词表 | `v5_temp_sweep_summary.json`（5 档扫温）、`token_type_temp_ablation.json`（`struct_temperature` 分类型控温 + 优雅小节收尾）与 `rep_window_diagnostic.json`（`FF3` & `waltz_de_choco` 惩罚窗 `64/192/256` 定向治理）。 |

## 关联证据位置

- **数据对齐与延续性审计**：[02_data/v5_pop909_audit/pop909_manifest.json](../../02_data/v5_pop909_audit/pop909_manifest.json) · [02_data/v5_pop909_audit/vgm92_continuity_audit.md](../../02_data/v5_pop909_audit/vgm92_continuity_audit.md)
- **解码扫温与惩罚窗诊断**：[v5_temp_sweep/v5_temp_sweep_summary.json](v5_temp_sweep/v5_temp_sweep_summary.json) · [v5_temp_sweep/rep_window_diagnostic.json](v5_temp_sweep/rep_window_diagnostic.json)（完整对照表见 [05_tuning/README.md](../README.md#5-冻结权重扫温与尾部重复治理诊断成员-d) 与 [docs/RESULTS.md](../../../docs/RESULTS.md#6-冻结权重温度扫描与尾部重复治理解码超参解耦)）
- **离线 A/B 速听 WAV**：[04_implementation/demo/v5_samples/](../../04_implementation/demo/README.md)
- **4 份 v5 Checkpoint 清单**：[assets/checkpoint_parts/manifest.json](../../../assets/checkpoint_parts/manifest.json)
