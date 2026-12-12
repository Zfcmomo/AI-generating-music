# 05 参数调优、消融对照与实验结论（v5-pop909）

**本节交付**（成员 C 负责训练期曲线与移调/学习率对照，成员 D 负责纯自由解码多随机种子评测、26 维验证与惩罚窗治理）汇总 `v5-pop909` 分支的全部实测结果与可复现命令。详细技术分析见单一事实来源 [docs/RESULTS.md](../../docs/RESULTS.md)。

## 1. 证据目录权威层级总表

[evidence/](evidence/README.md) 收录 `v5-pop909` 全部归档证据，按用途与权威层级组织如下：

| 目录 / 文件 | 权威层级 | 内容与引用口径 |
|---|---|---|
| [evidence/v5_multiseed_test18/](evidence/v5_multiseed_test18/summary.md) | **主线对外结论（`64/10/18`）** | 18 首独立测试曲 × 5 解码种子（90 次自由解码试验/模型）完整 6 模型阶梯无伪重复配对检验；含 `summary.md`、`aug0_summary.md`、`scratch_aug0_summary.md`、`zeroshot_summary.md`、`keynorm_summary.md`、`t18_full_comparisons.json`、26 维标准报告及 4 首案例 MIDI（`case_study/`）。 |
| [evidence/v5_multiseed_74/](evidence/v5_multiseed_74/summary.md) | **完整 2×2 消融复核（`74/9/9`）** | 9 首测试曲 × 5 种子（45 次试验/模型）完整 `{scratch, ft_pop909} × {aug=0, aug=±6}` 2×2 消融；揭示小语料移调增广双刃剑效应及 POP909 纯预训练主效应。 |
| [evidence/runs/](evidence/runs/) | **全量训练日志与双轴曲线** | 11 个 v5 训练 run 的 `config.json`、`metrics.jsonl`、`run_summary.json` 及统一 220 DPI Step+Epoch 双轴 `curves.png`（2 个 POP909 预训练 + 5 个 `64/10/18` 运行 + 4 个 `74/9/9` 运行）。 |
| [evidence/v5_temp_sweep/](evidence/v5_temp_sweep/multiseed_decoding_sweep.md) | **5 种子冻结权重扫温与惩罚窗诊断** | `ft_pop909_t18_aug6` 18 首测试曲 × 5 种子 × 9 组解码配置（810 次试验，`multiseed_decoding_sweep.md`）及 `FF3` / `waltz_de_choco` 重复惩罚窗诊断（`rep_window_diagnostic.json`）。 |
| [figures/](figures/README.md) | **5 张汇报级复现图（300 DPI）** | 由 `python scripts/make_presentation_figures.py` 从上述追踪证据零硬编码生成的 `fig1`–`fig5`。 |

## 2. 训练期超参、学习率与移调增广对照（成员 C）

全部 11 个 run 使用统一 2.70M 参数（6 层 / 6 头 / d=192）与 206 词表 REMI，采用 AdamW + 线性 warmup + 余弦退火。关键调优机制：

1. **全事件监督预训练**：`pop909_pretrain`（`lr=3e-4`，4,000 步，65.5M tokens，耗时 330.7 s，峰值显存 1,350.8 MB）在真实节拍对齐 + CC64 展开的 POP909 上以 `mask_token_types: []` 联合训练，best val NLL **1.1956 @ step 3750**（[曲线](evidence/runs/pop909_pretrain/curves.png)）；C/Am 调性归一化版本 `pop909_pretrain_keynorm` 进一步达 **1.1520 @ step 3750**（[曲线](evidence/runs/pop909_pretrain_keynorm/curves.png)）。
2. **微调降学习率 + 密验证早停**：[configs/remi_ft_pop909.yaml](../../configs/remi_ft_pop909.yaml) 与 [configs/remi_ft_pop909_t18.yaml](../../configs/remi_ft_pop909_t18.yaml) 将微调学习率降至 **`1.0e-4`**（`warmup=40`）并将验证间隔加密至 **`eval_every=25`、`patience=10`**，精准捕捉 50–125 步泛化谷底，防止小语料快速过拟合反弹：

| 切分 | Run | 初始化 | 移调 `aug` | `lr` | 步数 | Best Step | Best Val NLL | 曲线 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `64/10/18` | `ft_pop909_t18_aug6` | POP909 | ±6 | `1e-4` | 375 | 125 | **1.0598** | [curves](evidence/runs/ft_pop909_t18_aug6/curves.png) |
| `64/10/18` | `ft_pop909_t18_aug0` | POP909 | 0 | `1e-4` | 100 | 75 | **1.1483** | [curves](evidence/runs/ft_pop909_t18_aug0/curves.png) |
| `64/10/18` | `ft_pop909_t18_keynorm` | POP909 C/Am | 0 (C/Am) | `1e-4` | 300 | 50 | **1.0976** | [curves](evidence/runs/ft_pop909_t18_keynorm/curves.png) |
| `64/10/18` | `scratch_t18_aug6` | 从零 | ±6 | `3e-4` | 800 | 750 | 1.4504 | [curves](evidence/runs/scratch_t18_aug6/curves.png) |
| `64/10/18` | `scratch_t18_aug0` | 从零 | 0 | `3e-4` | 725 | 425 | 1.6000 | [curves](evidence/runs/scratch_t18_aug0/curves.png) |
| `74/9/9` | `ft_pop909_lr1e4_aug6` | POP909 | ±6 | `1e-4` | 350 | 100 | **1.0775** | [curves](evidence/runs/ft_pop909_lr1e4_aug6/curves.png) |
| `74/9/9` | `ft_pop909_lr1e4_aug0` | POP909 | 0 | `1e-4` | 300 | 50 | **1.1169** | [curves](evidence/runs/ft_pop909_lr1e4_aug0/curves.png) |
| `74/9/9` | `scratch_92_v5_aug6` | 从零 | ±6 | `3e-4` | 800 | 725 | 1.4025 | [curves](evidence/runs/scratch_92_v5_aug6/curves.png) |
| `74/9/9` | `scratch_92_v5_aug0` | 从零 | 0 | `3e-4` | 675 | 375 | 1.5143 | [curves](evidence/runs/scratch_92_v5_aug0/curves.png) |

## 3. 主线 `64/10/18` 5 种子纯自由解码配对结果与双敏感性复核（成员 D）

固定采样 `T=1.0, top_k=40, top_p=0.95, rep_pen=1.05 (win=64), constrained=True`，5 个解码种子 `[1337, 2024, 3407, 42, 777]`，在逐曲跨成功种子均值上检验（详见 [v5_multiseed_test18/summary.md](evidence/v5_multiseed_test18/summary.md) 与 [aug0_summary.md](evidence/v5_multiseed_test18/aug0_summary.md)）：

- **`in_key_ratio`（调内音比例，真曲 0.879）**：
  - `ft_pop909_t18_aug6` **0.866** vs `scratch_t18_aug6` **0.771**（+0.095，**17 胜 1 负**，`p_sign = 0.0001`，`p_perm = 0.0001`，95% CI `[+0.0678, +0.1233]`）。
  - `ft_pop909_t18_aug0` 进一步达 **0.877**（vs scratch **16 胜 2 负**，`p_perm = 0.0004`）。
- **`clash_rate`（同起音撞音率，真曲 0.037）**：
  - 全量 18 曲：`ft_pop909_t18_aug6` **0.052** vs `scratch_t18_aug6` **0.081**（**16 胜 2 负**，`p_sign = 0.0013`，`p_perm = 0.0558`）。
  - **敏感性 1（剔除与训练集 `FF4` 存在 37.1% 窗口重合的极端离群曲 `ff4_piano_collections-main_theme`，N=17）**：**0.0383 vs 0.0799**（**16 胜 1 负**，`p_sign = 0.0003`，`p_perm = 0.0002`，CI `[-0.0544, -0.0271]`）。
  - **敏感性 2（微调关闭移调 `ft_pop909_t18_aug0`，全量 N=18 不剔除任何曲）**：**0.0441 vs 0.0812**（**17 胜 1 负**，`p_sign = 0.0001`，`p_perm = 0.0024`，CI `[-0.0521, -0.0146]`），且 `|notes_per_bar - human|` MAE 降至全组最优 **2.111**。
- **三阶因果拆解（`Scratch → Zero-shot POP909 → FT POP909→VGM`）**：补测未微调 `pop909_pretrain` 零样本基线（[zeroshot_summary.md](evidence/v5_multiseed_test18/zeroshot_summary.md) · [three_tier_comparison.json](evidence/v5_multiseed_test18/three_tier_comparison.json)，共同覆盖 N=17 曲）显示，Zero-shot 虽具高调性（0.917）与低撞音（0.025），但在 VGM 上密度暴涨至 **17.75 音/小节**（MAE=4.731）、接缝剧烈跳变（0.833）且覆盖率跌至 **80/90（88.9%）**；微调后过密织体显著回拉（`ft_aug6` 原始密度 17.75 → 12.57，16/17 曲回落 `p_sign=0.0003`，贴近真曲 MAE 降至 3.498，`12/17 p_sign=0.1435`；`ft_aug0` 贴近真曲 MAE 降至 **2.231**，**14 胜 3 负 `p_sign=0.0127`**，接缝跳变降至 0.639，**13 胜 4 负 `p_sign=0.0490`**），并恢复 97.8% 覆盖率，严格拆解出预训练与目标域微调各自不可替代的贡献。
- **完整 `64/10/18` 2×2 与 C/Am 调性归一化闭环**：补齐 `scratch_t18_aug0` 后（[scratch_aug0_summary.md](evidence/v5_multiseed_test18/scratch_aug0_summary.md) · [t18_full_comparisons.json](evidence/v5_multiseed_test18/t18_full_comparisons.json)），纯预训练 `ft_aug0 vs scratch_aug0` 在全 18 曲上达 `in_key` **0.877 vs 0.807**（16/18 胜，`p_perm=0.0003`）、`clash` **0.044 vs 0.091**（17/18 胜，`p_perm=0.0013`），且从零开 ±6 移调再次复现“降 NLL（1.600→1.450）却降调内（0.807→0.771，CI 显著）”；进一步施加零泄露 C/Am 调性归一化（[keynorm_summary.md](evidence/v5_multiseed_test18/keynorm_summary.md)，0/20,712 音符越界）可将 `in_key` 推至 **0.906**（vs `ft_aug6` `p_perm=0.0046`）、`pc_js` 漂移压至 **0.236**（`p_perm=0.0454`）、`clash` 平齐真曲（**0.036 vs 0.037**），但同步人工听感复核揭示了“白键化偏保守单调”（`in_key` 反超真曲 `0.879`、`pc_ent` 压低至 `0.787`）的新权衡，完整印证代理指标与主观审美的差异。
- **26 维零机械复读验证**：[ft_pop909_t18_aug6_report.md](evidence/v5_multiseed_test18/ft_pop909_t18_aug6_report.md) 显示 test NLL **1.2195**（`scratch` 为 1.5109）、0 项告警、`repetition_rate = 0.023`（参考 0.308）、`novelty = 0.977`、`bar_similarity = 0.705`、`motif_reuse = 0.791`，且 `scale_consistency`（0.838）、`key_strength`（0.800）、`harsh_interval_rate`（0.047）均与真曲在 95% CI 内无显著差异。

## 4. `74/9/9` 完整 2×2 消融：移调增广双刃剑发现

在 9 首测试曲 × 5 种子上（详见 [v5_multiseed_74/summary.md](evidence/v5_multiseed_74/summary.md)）：

| 对比 | 核心效应 | 机制解释 |
|---|---|---|
| `scratch_aug6 vs scratch_aug0` | val NLL 降（1.5143→1.4025），但自由解码 `in_key` **0.844 → 0.766**（1/8/0，`p_perm=0.0078`）、`clash` **0.073 → 0.099**（`p_sign=0.0391`） | **移调双刃剑**：纯小语料 ±6 随机移调拉低似然却打散原生调性先验，证明不可单凭 NLL 选模型 |
| `ft_pop909_aug0 vs scratch_aug0` | `clash` **0.040 vs 0.073**（**9/0/0 全胜**，`p_perm=0.0039`），`in_key` **0.882 vs 0.844**（`p_perm=0.0469`），`seam \|log2\|` **0.653 vs 0.804**（8/1/0，`p_sign=0.0391`） | **纯预训练主效应**：POP909 预训练同时改善和声、调性、节奏型与自由续写接缝稳定性 |
| `ft_pop909_aug6 vs scratch_aug6` | `in_key` **0.8895 vs 0.7660**（**9/0/0 全胜**，`p_perm=0.0039`），`clash` **0.0570 vs 0.0988**（8/1/0，`p_sign=0.0391`） | 预训练先验吸收了移调副作用，但微调时关闭移调（`aug0`）覆盖率更高（97.8% vs 91.1%）且撞音更低 |

## 5. 冻结权重 5 种子扫温与尾部重复治理诊断（成员 D）

### 5.1 冻结权重 5 种子温度扫描、分类型控温与优雅收尾（810 次试验）

在固定权重 `ft_pop909_t18_aug6`（验证 NLL 恒定 **1.0598**，18 首 `64/10/18` 测试曲 × 5 种子 = 90 次试验/配置，权威证据：[multiseed_decoding_sweep.md](evidence/v5_temp_sweep/multiseed_decoding_sweep.md)）：

| 配置 | 覆盖率 | 完整小节收尾 | `in_key` ↑ | `clash` ↓ | `pc_ent` | `groove` | `notes/bar` | `rep_rate` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_T0.8` | 87/90 (96.7%) | 2/90 (2.2%) | **0.902** | **0.0231** | 0.741 | 0.941 | 12.35 | 0.0808 |
| **`uniform_T0.9`** | **90/90 (100%)** | 3/90 (3.3%) | **0.886** | **0.0399** | 0.782 | 0.925 | 11.84 | 0.0458 |
| `uniform_T1.0` | 88/90 (97.8%) | 5/90 (5.6%) | 0.866 | 0.0524 | 0.818 | 0.884 | **13.01** | 0.0228 |
| `uniform_T1.1` | 89/90 (98.9%) | 4/90 (4.4%) | 0.832 | 0.0551 | 0.856 | 0.863 | 13.03 | 0.0050 |
| `uniform_T1.2` | 89/90 (98.9%) | 2/90 (2.2%) | 0.793 | 0.0720 | 0.889 | 0.825 | 12.53 | 0.0012 |
| `struct0.85_note1.0` | **90/90 (100%)** | 6/90 (6.7%) | 0.862 | 0.0419 | 0.806 | **0.912** | 9.50 | 0.0176 |
| **`struct0.85_note1.0_graceful`** | **90/90 (100%)** | **90/90 (100%)** | 0.862 | 0.0419 | 0.806 | **0.912** | 9.50 | 0.0176 |

- **全局温度严格单调解耦**：`T = 0.8 → 1.2` 全程 `in_key` 单调降（`0.902 → 0.793`）、`clash` 扩大 3.1 倍、`pc_ent` 单调升、`rep_rate` 单调降，**`T = 0.9`** 为全能甜点（90/90 全覆盖且直贴真曲）。
- **优雅小节收尾 90/90 完胜**：开启 `stop_at_bar_after` 使完整小节收束率由 **6/90（6.7%）升至 90/90（100%）**，12s 窗口 8 项指标逐位零损。
- **5 种子诚实纠偏分类型控温**：此前单种子 `1337`（[token_type_temp_ablation.json](evidence/v5_temp_sweep/token_type_temp_ablation.json)）上的 `in_key` 提升未能跨 5 种子复现（`p_perm = 0.72`）；其真实稳定效应是**显著提高 `groove`（`+0.028, p_perm = 0.010`）与覆盖率（100%）**，代价为音符密度变稀（`-3.52 notes/bar, p_perm = 0.0004`）。

### 5.2 尾部重复治理诊断（`FF3` 惩罚窗 `64 → 192`）

对抽听发现局部尾音反复的 `FF3_Third_Phase_Final_(Piano)` 及 3/4 拍对照曲 `waltz_de_choco` 扫描惩罚窗与强度（[rep_window_diagnostic.json](evidence/v5_temp_sweep/rep_window_diagnostic.json)）：

| 参数（`rep_window`, `rep_penalty`） | `FF3` `max_same_pitch_run` / `tail_unique` | `FF3` `in_key` / `clash` | `waltz` `max_run` / `tail_run` | `waltz` `in_key` / `clash` | 判读 |
|---|---:|---:|---:|---:|---|
| `64`, `1.05`（默认） | 7 / 11 | 0.8125 / 0.0294 | 4 / 4 | 0.7664 / 0.0000 | `FF3` 尾段同音连击 7 次 |
| **`192`, `1.05`（推荐）** | **4 / 18** | **0.8893 / 0.0312** | **2 / 1** | **0.8781 / 0.0182** | 消除局部卡顿且双曲调内率均反升，零副作用 |
| `256`, `1.10` | 1 / 24 | 0.6507 / 0.0635 | 2 / 1 | 0.9232 / 0.0204 | `FF3` 过度抑制：调性崩塌、撞音翻倍 |
| `256`, `1.15` | 2 / 17 | 0.7467 / 0.0870 | 2 / 1 | 0.7837 / 0.0656 | 双曲均过度抑制：撞音显著恶化 |

## 6. 一键复现训练曲线与评测

```powershell
# 1) 从归档日志重绘全部 11 个 run 的 Step+Epoch 双轴训练曲线
foreach ($r in 'pop909_pretrain','pop909_pretrain_keynorm','ft_pop909_t18_aug6','ft_pop909_t18_aug0','ft_pop909_t18_keynorm','scratch_t18_aug6','scratch_t18_aug0','ft_pop909_lr1e4_aug6','ft_pop909_lr1e4_aug0','scratch_92_v5_aug6','scratch_92_v5_aug0') {
    python scripts/plot_curves.py --run "course-project-guide/05_tuning/evidence/runs/$r" --out "reports/course_figures/$r.png"
}

# 2) 复现 64/10/18 主线 5 种子自由解码评测（需先执行 python scripts/restore_checkpoints.py）
python scripts/eval_multiseed.py `
  --models scratch_t18_aug6=runs/scratch_t18_aug6/checkpoints/best.pt `
           ft_pop909_t18_aug6=runs/ft_pop909_t18_aug6/checkpoints/best.pt `
  --data data/processed_v5_test18 --seeds 1337,2024,3407,42,777 --out reports/recheck_t18
```
