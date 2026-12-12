# v5-pop909 汇报级复现图表（`figures/`）

本目录的 5 张 300 DPI 图表均由 [`scripts/make_presentation_figures.py`](../../../scripts/make_presentation_figures.py) 从本仓库已追踪证据目录 [`../evidence/`](../evidence/README.md) 零硬编码自动生成。

| 文件 | 对应汇报页 | 数据来源 | 核心发现 |
|---|---|---|---|
| `fig1_v5_transfer_learning.png` | S10 | `evidence/runs/{pop909_pretrain,ft_pop909_t18_aug6,ft_pop909_t18_aug0,scratch_t18_aug6}` | POP909 全事件预训练（Val NLL 1.196）→ VGM-92 `64/10/18` 微调 125 步即达 **1.060**（较从零 `1.450` 降 **0.391 nats**） |
| `fig2_v5_aug_double_edged.png` | S11 | `evidence/runs/*_v5_*` + `evidence/v5_multiseed_74/summary.json` | `74/9/9` 完整 2×2 消融：从零开 ±6 移调虽降 NLL `-0.112`，却使自由解码调内率跌 `-7.8 pct`（`p_perm=0.0078`）；POP909 预训练守住调性并将撞音压至 `4.0%`（9/9 全胜） |
| `fig3_v5_temperature_decoupling.png` | S13 | `evidence/v5_temp_sweep/multiseed_decoding_sweep.json` | 冻结同一权重（Val NLL 恒定 `1.0598`）5 种子扫 `T ∈ [0.8, 1.2]`（90 次/档）：`in_key` 严格单调 `0.902 → 0.793`、撞音扩大 3.1 倍，`T=0.9` 达 90/90 全覆盖甜点；优雅小节收尾 `6/90 → 90/90 (100%)` 零损 |
| `fig4_v5_multiseed_main.png` | S14 | `evidence/v5_multiseed_test18/{summary,aug0_summary,zeroshot_summary,scratch_aug0_summary,keynorm_summary}.json` + `per_piece.csv` | `64/10/18` 完整 6 模型 5 种子纯自由解码阶梯（`scr0/scr6 → ZS → ft6/ft0 → keyN`）：`ft6` 调内 **17W/1L（`p=0.0001`）**、撞音 **16W/2L（`p=0.0013`）**，`keyN` 指标登顶（`0.906 / 0.036`）并如实揭示白键化听感权衡 |
| `fig5_v5_case_and_failure.png` | S15 | `evidence/v5_multiseed_test18/case_study/*.mid` + `evidence/v5_temp_sweep/rep_window_diagnostic.json` | `ff4-fight1` 撞音 `8.2% → 0.0%`、`ff8-lfp` 稀疏前奏自然续写，以及 `FF3` 惩罚窗 `64 → 192` 消除尾段连击同时反升调内率 |

## 一键重绘

```powershell
python scripts/make_presentation_figures.py
```
