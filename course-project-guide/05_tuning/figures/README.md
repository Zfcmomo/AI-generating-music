# 汇报级实验图表（05 调优与证据）

本目录收录由仓库真实冻结日志与 MIDI 自动生成的 **5 张 300 DPI 论文级汇报图**，所有数据均从原记录直接读取，不手填数值。

## 图表索引

| 图表 | 文件 | 展示内容与呼应的深度学习原理 | 数据来源 |
|---|---|---|---|
| **图 1** | [fig1_transfer_learning.png](fig1_transfer_learning.png) | `ft_maestro` vs `scratch_92` 同轴 Train/Val Loss（底部 Step + 顶部 Epoch 双轴）与 `maestro_pretrain` 预训练曲线：**跨域迁移学习（MAESTRO 古典 → VGM 钢琴）加速收敛 + 小样本早停** | [evidence/runs/](../evidence/runs/) |
| **图 2** | [fig2_overfitting_and_aug.png](fig2_overfitting_and_aug.png) | 左：双种子经典 U 形验证过拟合曲线（238 词表）；右：**206 词表干净单因素 ±6 半音移调增广对照**（`course_aug0` best **1.5165 @400** vs `course_aug6` best **1.4009 @700**，第 400 步交叉反超）：**泛化间隙与领域不变性数据增广** | [remi_1337](../evidence/runs/remi_1337/metrics.jsonl)、[remi_1338](../evidence/runs/remi_1338/metrics.jsonl)、[course_aug0](../evidence/runs/course_aug0/metrics.jsonl)、[course_aug6](../evidence/runs/course_aug6/metrics.jsonl) |
| **图 3** | [fig3_temperature_decoupling.png](fig3_temperature_decoupling.png) | **训练似然与解码分布解耦**：左（历史 v2 238 词表 3 点）密度翻倍（13.87→26.71）而 Test NLL 恒为 1.5404；右（当前 v4 206 词表 5 点）密度温和上升约 8%（15.05→16.24，`T=1.0` 略有回落），但调内率（0.902→0.843）与熵（0.725→0.862）单调偏移、不协和率总体攀升（0.011→0.074 @ `T=1.1`，`T=1.2` 为 0.061），而同一 checkpoint 验证 NLL 恒为 1.1820 | [history/](../evidence/history/)、[v4_temp_sweep_summary.json](../evidence/v4_temp_sweep_summary.json) |
| **图 4** | [fig4_v4_ablation_and_dissonance.png](fig4_v4_ablation_and_dissonance.png) | 冻结 v4 `2×2` 受控消融多指标对比 + 9 首曲目骨架条件下同起音不协和率配对哑铃图（**0.012 vs 0.057，6 胜 0 负 3 平，精确双侧符号检验 p = 0.03125**）：**控制混杂变量与配对统计检验** | [frozen_v4/summary.json](../evidence/frozen_v4/summary.json)、[harsh_pairs.json](../evidence/frozen_v4/harsh_pairs.json) |
| **图 5** | [fig5_pianoroll_case_study.png](fig5_pianoroll_case_study.png) | Piano Roll 案例对照（展示前 3 小节前奏 + 后 5 小节续写）：上排 `ff4-fight1` 固定节奏下 5 小节窗口撞音对比（8/71 vs 3/71）；下排 `ff8-lfp` 展示自由续写接缝突变与稀疏前奏骨架锁死（其 `ft_skeleton` 仅 **196 B / 12 音 = 4 prompt + 8 续写**；图内 5 小节仅 6 个续写音 = 1.2 音/小节，**非截断**）：**诚实误差分析与模型边界** | [frozen_v4/case_study/](../evidence/frozen_v4/case_study/manifests.json) |

## 图 5d 的 196 字节 MIDI：刻意选择的负例，不是导出缺陷

[ff8-lfp__ft_skeleton.mid](../evidence/frozen_v4/case_study/ff8-lfp__ft_skeleton.mid) 只有 **196 字节**（SHA-256 前 12 位 `dba1738823d5`，与生成时的冻结组输出逐字节一致），容易被误读为截断、写盘失败或空文件。用 `src/musicgen/midi_io.py` 的 `read_smf` 复核可以确认它是**完整可解析的 SMF**，共 **12 个音**：

- **前奏（prompt）4 个音**：位于接缝 tick 9600 之前；`ff8-lfp` 的 5 小节前奏本身极稀疏，开头还保留整小节休止。
- **续写（continuation）8 个音**：接缝之后生成；Fig 5d 只展示接缝后 **5 小节**，落在该窗口内的续写音为 **6 个 = 1.2 音/小节**，其余 2 个在 +6/+7 小节（窗口外）。

Fig 5d 只画前 3 小节前奏（可见 2 个 prompt 音）与后 5 小节续写（6 个音），所以图上共 8 个音，而文件完整含 12 个音；数量差异来自画图窗口，不是文件缺音。

这正是图 5d 要展示的负例 **`sparse prompt lock-in`**：骨架条件复制前奏末两小节的稀疏节奏后，模型在接缝后 5 小节内只在这 6 个骨架起音点上各写一个音（整段续写的 8 个音也全是单音），于是“克隆节奏”被放大成“几乎不生成”。因此 196 字节是**内容稀疏的必然结果**，也是该文件被刻意选入案例的原因；它不是 bug，不应“修复”或从证据中删除。复核命令：

```powershell
@'
import sys
sys.path.insert(0, "src")
from musicgen.midi_io import read_smf

p = read_smf("course-project-guide/05_tuning/evidence/frozen_v4/case_study/ff8-lfp__ft_skeleton.mid")
prompt = sum(n.start < 9600 for n in p.notes)
print(len(p.notes), prompt, len(p.notes) - prompt)
'@ | python -
```

输出应为 `12 4 8`。

## 单条训练曲线

`evidence/runs/` 下全部 **9 个** run 的 `curves.png` 均由同一脚本重绘，统一为 **2527×856 px / 220 DPI**、底部 Step + 顶部 Epoch 双轴；下表列出 5 个重点 run。生成脚本见 [plot_curves.py](../../../scripts/plot_curves.py)：

| 曲线 | 文件 | 用途 |
|---|---|---|
| MAESTRO 源域预训练 | [curves.png](../evidence/runs/maestro_pretrain/curves.png) | 源域收敛；`Duration` 目标损失被屏蔽，NLL 不与目标域直接比较 |
| MAESTRO → 92 曲 VGM 微调 | [curves.png](../evidence/runs/ft_maestro/curves.png) | 迁移学习主曲线，best val NLL **1.1820** @ step 100 |
| 92 曲从零训练 | [curves.png](../evidence/runs/scratch_92/curves.png) | 同预算对照，best val NLL **1.5224** @ step 400 |
| 206 词表单因素无增广对照 | [curves.png](../evidence/runs/course_aug0/curves.png) | 800 步固定预算对照（`transpose_aug=0`），best val NLL **1.5165** @ step 400 |
| 206 词表单因素 ±6 半音增广 | [curves.png](../evidence/runs/course_aug6/curves.png) | 同预算单因素对照（`transpose_aug=6`），best val NLL **1.4009** @ step 700 |

## 复现命令

在**仓库根目录**运行下面这一条即可**一键重绘全部 5 图**（无参数时只读 Git 跟踪的 `evidence/` 数据，不依赖 `reports/` 或仓库根的 `runs/`）：

```powershell
python scripts/make_presentation_figures.py
```

需要变更输入时才加参数：

```powershell
# 显式指定同一份跟踪副本（与默认等价）
python scripts/make_presentation_figures.py --v4-temp-json course-project-guide/05_tuning/evidence/v4_temp_sweep_summary.json

# 若要用本地补跑（未跟踪）的完整产物，可指向 reports/ 下的同一结构 JSON
python scripts/make_presentation_figures.py --v4-temp-json reports/v4_temp_sweep_20261207/temp_sweep_summary.json

# 若在华为云跑完 206 词表单因素移调增广对照（runs/course_aug0 & runs/course_aug6），同步升级图 2 右 panel
python scripts/make_presentation_figures.py --aug-clean-dir runs
```

`reports/` 下的完整扫描产物不入库；图 3 所需的数字已轻量复制到 [evidence/v4_temp_sweep_summary.json](../evidence/v4_temp_sweep_summary.json)（含 206 词表、五点温度、自然参照与逐点可用曲数），因此仅靠 Git 跟踪文件即可复现。省略 `--v4-temp-json` 时脚本会自动使用该副本；文件不存在才回退到历史次级指标。

默认调用不读取被 gitignore 的 `reports/` 或仓库根的 `runs/`：图 1–2 的 run 数据来自 [evidence/runs/](../evidence/runs/)，图 3 来自 [evidence/history/](../evidence/history/) 与跟踪的 `v4_temp_sweep_summary.json`，图 4 来自 [frozen_v4/summary.json](../evidence/frozen_v4/summary.json) 与 [harsh_pairs.json](../evidence/frozen_v4/harsh_pairs.json)，图 5 来自 [frozen_v4/case_study/](../evidence/frozen_v4/case_study/manifests.json)（`manifests.json` 与同目录 4 个 MIDI）。因此新克隆仓库可直接复现；本机验证 5 张输出与入库 PNG 逐字节一致。

## 解释边界提醒

- 图 1 中源域 `maestro_pretrain` 屏蔽了 `Duration` 目标损失，其 NLL 不可与目标域微调 NLL 直接比较。
- 图 2 右 panel 已自动升级为华为云 ModelArts 实测的 **206 词表单因素移调增广对照**（`course_aug0` vs `course_aug6`，相同种子 1337、800 步预算、`eval_every=100`、`patience=20`，唯一变化量为 `data.transpose_aug`），不再受旧版 `remi_aug` 验证频率差异混杂；左 panel 仍保留历史双种子 1,200 步长训以直观展示深度过拟合反弹。
- 图 3 右 panel 是 v4 206 词表、单一 `ft_maestro` checkpoint（seed 1337）的自由条件五点扫描；T = 0.8 / 0.9 时 `FF3_Third_Phase_Final_(Piano)` 续写为 11.13 / 11.49 s，略短于 12 s 窗口，故按 8/9 可用标注，T ≥ 1.0 为 9/9。该图只说明解码温度与似然解耦，不替代听感结论。
- 图 4 的 `0.012 vs 0.057`（`p = 0.03125`）来自 2026-11-17 冻结批次，仅度量同一时刻新起音的小二度/大七度冲突率（n = 9 开发/验证曲），不代表整体好听或可外推到新曲库。在 2026-12-07 修复解码缺陷后的本机复验（[evidence/recheck_20261207/](../evidence/recheck_20261207/)）中，双骨架起音密度仍精确一致（10.603 音/小节），方向不变但差距收窄为 `0.038 vs 0.049`（逐曲 **4 胜 1 负 4 平**，精确双侧符号检验 **`p = 0.375`**，不再统计显著），提示小样本单一种子的绝对差值存在采样轨迹敏感性，汇报时应并列说明。
- 图 5d 的 `ff8-lfp__ft_skeleton.mid` 仅 196 B，是**刻意选择的稀疏前奏负例**（`sparse prompt lock-in`），不是截断/导出 bug：完整 SMF 共 12 音（4 prompt + 8 续写），图内 5 小节只有 6 个续写音（1.2 音/小节）。详见上文专节。
