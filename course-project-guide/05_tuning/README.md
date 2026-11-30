# 05 参数调优、对照实验与报告证据

**本节交付**包括一张训练曲线图、一张参数或解码对照图、可复算的结果表，以及对音乐性反馈的解释。当前已有训练步数选择、温度扫描、初始化对照及两轮解码试点。先用这些真实记录完成课程材料，再根据旋律候选试听决定是否追加实验。

## 已完成的训练与解码比较

| 实验 | 可以用在报告中的结果 | 比较条件与限制 |
| --- | --- | --- |
| 训练步数与早停 | 旧 REMI 无增广的两个种子均在第 400 步达到最低验证 NLL，分别为 1.5252 和 1.5384。继续训练到 1,200 步，验证 NLL 分别升至 2.2096 和 2.1309 | 历史 238 词表。两次训练配置只差随机种子和输出路径。它们支持从验证曲线选 checkpoint |
| MAESTRO 初始化 | 当前从零版 best val NLL 1.5224 @400，预训练微调版 1.1820 @100。两者实际训练 800/700 步。相同第 100 步时为 2.1492/1.1820 | 当前 206 词表、目标训练配置和种子相同。微调只加载源域模型权重，优化器从头开始。预训练额外用了 6,000 步和另一批数据，结论限于本项目的初始化对照 |
| 移调增广 | 历史无增广与 ±6 半音在共同第 400 步为 1.5252/1.4670，最佳值为 1.5252/1.4036 | 种子与标称训练预算相同。增广组同时改了验证间隔、早停次数和保存频率。可报告训练探索及观察结果，单一因果结论需要更严格的重复 |
| 温度 | 同一旧 REMI checkpoint 的温度从 0.9、1.0 到 1.1，旧评估音数为 13.87、20.55、26.71 音/小节。三组 NLL 均为 1.5404 | 参照 MIDI 内容一致，top-k=40、top-p=0.95、重复惩罚 1.05 不变。此处是旧评估协议。似然来自模型在真实序列上的预测，温度作用于生成，听感仍需另外验证 |
| REMI/TSD | 保留表示方案的实施记录和修过语法状态机后的 TSD 结果 | TSD 先前出现时间位移 token 被错误屏蔽。两组梯度累积、warmup 和 token 单位也有差别。报告应逐项说明，单 token NLL 不能直接证明表示优劣 |

训练全程使用 AdamW、线性 warmup 和余弦退火。已留档的运行峰值学习率均为 `3e-4`，当前目标运行 warmup 为 60 步、最低学习率为 `3e-5`、每 100 步验证一次、早停耐心值为 6 次验证。这里有学习率调度与训练步数选择记录。若老师问是否做过不同峰值学习率的对照，应回答没有。[训练配置](evidence/runs/ft_maestro/config.json) · [训练日志](evidence/runs/ft_maestro/train.log) · [从零日志](evidence/runs/scratch_92/train.log)

源域预训练屏蔽的是 `Duration` **目标损失**。输入仍含时值，且预训练与目标微调的验证集及损失项不同，源域 NLL 不放入同一排名。[源域配置](evidence/runs/maestro_pretrain/config.json)

## 从记录生成两张课堂图

从指南根目录进入 `04_implementation/project`，使用实现节的 Python 环境。下列代码从冻结日志画图，无需加载 checkpoint。

```powershell
Set-Location .\04_implementation\project
foreach ($runName in 'remi_1337','remi_1338','remi_aug','ft_maestro','scratch_92') {
    python scripts/plot_curves.py --run "../../05_tuning/evidence/runs/$runName" --out "reports/course_figures/$runName.png"
    if ($LASTEXITCODE -ne 0) { throw "训练曲线生成失败：$runName" }
}
```

第一张图在**同一版本**内比较。讲过拟合时并排放 `remi_1337` 和 `remi_1338`，标出第 400 步以及后期验证曲线上升。讲迁移时使用 `ft_maestro` 和 `scratch_92`，同时标出第 100 步与各自最佳点。横轴为优化步，纵轴为每个 token 的交叉熵。历史与当前模型的词表不同，保留各自的图注。

第二张图可用三点折线展示温度对生成密度的影响。以下命令从历史报告读数，参考虚线来自同组评估的原曲片段。

```powershell
@'
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

history = Path('../../05_tuning/evidence/history')
runs = ('remi_t09', 'remi_1337', 'remi_t11')
data = [json.loads((history / name / 'report.json').read_text(encoding='utf-8')) for name in runs]
temperature = [run['head']['sampling']['temperature'] for run in data]
density = [run['sets']['model']['notes_per_bar'] for run in data]
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(temperature, density, 'o-', label='Generated')
ax.axhline(data[0]['sets']['reference']['notes_per_bar'], color='grey', linestyle='--', label='Reference')
ax.set(xlabel='Temperature', ylabel='Notes per bar', xticks=temperature)
ax.legend()
out = Path('reports/course_figures/historical_temperature.png')
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=180, bbox_inches='tight')
plt.close(fig)
'@ | python -
```

图注写清该图来自同一个旧 REMI 模型、九首曲目和固定采样对照。可以用它回答「调什么、看到什么」，音乐性由另一套证据回答。[温度 0.9](evidence/history/remi_t09/report.json) · [温度 1.0](evidence/history/remi_1337/report.json) · [温度 1.1](evidence/history/remi_t11/report.json)

## 当前 v4 复核与推理复验

冻结结果中，两个骨架组的平均起音密度均为 **10.603 音/小节**，即固定节奏条件确实执行。该条件下预训练微调组和从零组的同起音半音类音程比例分别为 **0.012 与 0.057**。这个指标比较同一时刻新起音的音高对，持续音之间的冲突、旋律组织和句尾不能用这项数值推断。接缝密度指标 `|log2(续写起始两小节 / 前奏末两小节)|` 度量变化幅度，零来自骨架复制。可选 `ff8-lfp` 说明原曲保留开头休止、随后展开的变化。[冻结汇总](evidence/frozen_v4/summary.json) · [逐曲接缝](evidence/frozen_v4/seam.md)

在代码包项目目录先按数据节生成 `data/processed`。检查目标权重，包内缺失时从并排的原项目复制相应 `best.pt`。冻结版哈希前 12 位为 `ft_maestro=2d8e2c9a0904`、`scratch_92=bc44e4b5d87c`。在原项目位置不同的机器上，替换 `$checkpointSource`。

```powershell
$checkpointSource = '..\..\..\AI-generating-music\runs'
$weightHashes = @{ ft_maestro = '2d8e2c9a0904'; scratch_92 = 'bc44e4b5d87c' }
foreach ($runName in 'ft_maestro','scratch_92') {
    $weightPath = "runs/$runName/checkpoints/best.pt"
    if (-not (Test-Path -LiteralPath $weightPath -PathType Leaf)) {
        $sourceWeight = Join-Path $checkpointSource "$runName/checkpoints/best.pt"
        if (-not (Test-Path -LiteralPath $sourceWeight -PathType Leaf)) { throw "缺少权重：$sourceWeight" }
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $weightPath) | Out-Null
        Copy-Item -LiteralPath $sourceWeight -Destination $weightPath
    }
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $weightPath).Hash.ToLowerInvariant()
    if (-not $hash.StartsWith($weightHashes[$runName])) { throw "权重校验不匹配：$weightPath" }
}
```

以下命令以新目录保留复验结果。两权重在同样曲目和采样参数下各跑自由与骨架解码。重新生成用于核对协议、结果和失败记录。硬件或 PyTorch 版本有差异时应记录环境，将新输出与冻结版并列展示。

```powershell
python scripts/restore_checkpoints.py
if ($LASTEXITCODE -ne 0) { throw 'v4 checkpoint 还原失败' }
$v4Recheck = "reports/course_v4_recheck_$(Get-Date -Format yyyyMMdd_HHmmss)"
$sampling = @('--data','data/processed','--condition','free,skeleton','--n','9','--seed','1337',
              '--temperature','1.0','--top-p','0.95','--top-k','40',
              '--repetition-penalty','1.05','--repetition-window','64')
python scripts/generate_groups.py --checkpoint runs/ft_maestro/checkpoints/best.pt --out "$v4Recheck/ft" @sampling
if ($LASTEXITCODE -ne 0) { throw '微调组生成失败' }
python scripts/generate_groups.py --checkpoint runs/scratch_92/checkpoints/best.pt --out "$v4Recheck/scratch" @sampling
if ($LASTEXITCODE -ne 0) { throw '从零组生成失败' }

$groups = @('--group',"$v4Recheck/ft/free",'--group',"$v4Recheck/ft/skeleton",
            '--group',"$v4Recheck/scratch/free",'--group',"$v4Recheck/scratch/skeleton")
python scripts/verify_groups.py @groups --pair "${v4Recheck}/scratch/skeleton:${v4Recheck}/ft/skeleton" --quiet
if ($LASTEXITCODE -ne 0) { throw '四组验证失败，请保留输出并查看原因' }
python scripts/summarize_groups.py @groups --json "$v4Recheck/summary.json"
python scripts/measure_seam.py @groups --json "$v4Recheck/seam.json" --md "$v4Recheck/seam.md"
```

四组 MIDI 重建后，可用 [v4 本地试听页命令](evidence/history/EVALUATION.md#9-盲听协议偏好题) 生成三类 A/B、共 27 对试听题。

完整重训涉及重新处理 MAESTRO、重新预训练并用其 checkpoint 初始化。原项目已核对现存的冻结权重是两份目标任务权重。旧温度和增广试验有日志与报告，可直接复核；相关历史 checkpoint 和预训练第 6,000 步权重不在当前项目的原路径中。[v4 证据](evidence/frozen_v4/)

## 最新试点与待做事项

- **试点已有结果。** 同一微调权重在 `ff6shap`、`ff7themep`、`ultros` 上各取两个种子，对照四小节骨架和前二骨架、后二自由。用户开发试听未给出稳定方法偏好，具体问题是旋律走向断裂、末尾不自然，部分样本后半偏密。随后只试一次 1.5 倍密度上限，有四对 MIDI 未改变，只有 P3/P5 改变，新的偏好仍待观察。三首作品乘两个种子是六对输出。[试点证据](evidence/pilot/)
- **评估组员**让组员核查同一首的完整前奏和候选单线。逐首记「抓住主旋律／明显混入伴奏／主要不是旋律／无明确主旋律」和时间点。三首候选来自现成前奏，代码只用同起音最高音加持续高音过滤。保留发现，作为下一项实验的条件判断。若候选可靠，再用固定节奏、权重和种子做一个有无短动机提示的比较，注明人工、规则和模型各自产出的内容。若候选明显错误，就把它作为诊断结果，优先完成材料。更多细节可查原项目 `docs/MELODY_NEXT_DECISION_2026-11-30.md`。
- **训练组员**从现有日志产出一页曲线和一张数值表。表中固定写清语料、种子、词表版本、控制量、变化量和连接到原日志的路径。把 NLL、v4 客观指标和听感结果放在各自对应的试验语境下。附上自己执行过的命令及输出，按实际分工写进个人报告。
- **如果老师明确要求新增单因素训练比较**，优先补移调干净对照。用同一份当前目标数据、种子 1337、峰值学习率、800 步总预算、每 100 步验证和相同保存设置，只改 `data.transpose_aug`。耐心值统一设成 20，使两组能走完固定预算，仍记录各自 best。先看多个公共步数和最佳验证点，再考虑需要时补第二个种子。该实验回答训练敏感性，旋律听感仍由试听回答。

```powershell
$sameTraining = @('train.max_steps=800','train.eval_every=100','train.patience=20','train.save_every=150')
python scripts/train.py --config configs/remi_small.yaml --seed 1337 --out runs/course_aug0 --override @sameTraining 'data.transpose_aug=0'
python scripts/train.py --config configs/remi_small.yaml --seed 1337 --out runs/course_aug6 --override @sameTraining 'data.transpose_aug=6'
```

两周内优先完成可核对材料和试听诊断。既有参数证据可以覆盖通常的训练与解码参数讨论。若没有新的曲目与听者支持，展示按「已确立的技术结果、探索性听感反馈、尚待验证的旋律条件」据实陈述。
