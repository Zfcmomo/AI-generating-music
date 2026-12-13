# 实验实证图表（`figures/`）

本目录收录 8 张 300 DPI 中文高清实证图表，全部数值均直接读取自本仓库已追踪证据目录 [`../evidence/`](../evidence/README.md) 与盲听封存目录 [`../../../reports/bws_archive_20261213_1439/`](../../../reports/bws_archive_20261213_1439/盲听测评结果-封存.md)（零硬编码）。

| 文件 | 数据来源 | 核心发现 |
|---|---|---|
| `fig1_v5_transfer_learning.png` | `evidence/runs/{pop909_pretrain,ft_pop909_t18_aug6,ft_pop909_t18_aug0,scratch_t18_aug6}` | POP909 全事件预训练（Val NLL `1.196`）→ VGM-92 `64/10/18` 微调 125 步达 **`1.060`**（较从零 `1.450` 降 **`0.391 nats`**） |
| `fig2_v5_aug_double_edged.png` | `evidence/runs/*_t18_*` + `evidence/v5_multiseed_test18/t18_full_comparisons.json` | 主切分 `64/10/18` 完整 2×2 移调消融：从零开 ±6 移调虽降 Val NLL `-0.150`，调内音比例反跌 `-3.6 pp`（Bootstrap 95% CI < 0，`p_perm=0.051`）；预训练打底后稳住调性，无移调下微调对从零撞音 **17 胜 1 负**（`p_perm=0.0013`） |
| `fig3_v5_temperature_decoupling.png` | `evidence/v5_temp_sweep/multiseed_decoding_sweep.json` | 冻结同一权重（Val NLL 恒定 `1.060`）5 种子扫 `T ∈ [0.8, 1.2]`（90 次/档）：调内音严格单调 `0.902 → 0.793`、撞音扩大 3.1 倍，`T=0.9` 达 90/90 全达标；独立配对实验验证自然小节收尾 `6.7% → 100%` 无损 |
| `fig4_v5_multiseed_main.png` | `evidence/v5_multiseed_test18/{summary,aug0_summary,zeroshot_summary,scratch_aug0_summary,keynorm_summary}.json` + `per_piece.csv` | `64/10/18` 完整 6 模型 5 种子横向评测与 18 曲配对哑铃图：微调对比从零调内音 **17 胜 1 负（`p=0.0001`）**、撞音 **16 胜 2 负（`p_sign=0.0013`）**，`Keynorm` 指标最高但听感偏保守单调 |
| `fig5_v5_case_and_failure.png` | `evidence/v5_multiseed_test18/case_study/*.mid` | 3 面板钢琴卷帘直观对比：`ff4-fight1` 同起音撞音由 `8.2% → 0.0%`，`ff8-lfp` 稀疏前奏自然展开 |
| `fig6_v5_ff3_rep_window.png` | `evidence/v5_temp_sweep/rep_window_diagnostic.json` | 高密曲 `FF3` 与 3/4 拍 `waltz` 重复惩罚窗扫描：保持 `α=1.05` 将窗从 64 扩至 192，两曲尾段同音重复分别从 `7→4`、`4→1` 且调内音双升；过度惩罚（`256, α=1.10/1.15`）则表现分化 |
| `fig7_v5_blind_overall.png` | `reports/bws_archive_20261213_1439/submissions/*.json` | 16 位听众 × 4 曲 = 64 次匿名三轨盲听整体结果：微调多选认可率 **`59.4%`** 近追人类原曲 **`62.5%`**，显著击败从零基线 **`21.9%`**（12 胜 1 负，`p=0.0034`） |
| `fig8_v5_blind_by_piece.png` | `reports/bws_archive_20261213_1439/submissions/*.json` | 4 首测试曲逐曲拆解：单选“最喜欢”呈 **2:2 分裂**（抒情曲 `ff8-lfp` 9:2、`sandy` 9:5 微调反超原曲；高密战斗曲 `ff4-fight1` 4:11 与 3/4 拍 `waltz_de_choco` 1:11 原曲领先） |
