# 04 代码编写与复现

以下命令从本目录的 [project](project/) 执行。独立检查时建议检出完整仓库，再从 `course-project-guide/04_implementation/project` 起步。若只取这份文件夹，合成数据演示仍可运行。

## 1. 环境与模块

建议使用 PowerShell 和 Python 3.10–3.12。第一条流程需要 PyTorch、NumPy 和 PyYAML，依赖见 [requirements.txt](project/requirements.txt)。有可用 CUDA 时正式权重生成可用 GPU，下面的八步短训练固定在 CPU。源码中的音符约束、渲染链和实验审计适合分给组员逐项复核。

| 阶段 | 入口 | 看什么 |
|---|---|---|
| 数据处理 | [prepare_data.py](project/scripts/prepare_data.py) | 失败数、分词配置、划分及逐曲审计 |
| 训练 | [train.py](project/scripts/train.py) | 配置快照、训练／验证 NLL、best checkpoint |
| 生成 | [generate_groups.py](project/scripts/generate_groups.py) | 曲目、Bar 切点、采样设置、导出时间轴 |
| 四小节原型 | [generate_phrase_pilot.py](project/scripts/generate_phrase_pilot.py) | 前两小节一致、后两小节自由或受密度上限约束 |
| 旋律诊断 | [inspect_melody_candidates.py](project/scripts/inspect_melody_candidates.py) | 候选单线供人工核对，三首开发前奏 |
| 验收 | [tests](project/tests/) 与 [verify_groups.py](project/scripts/verify_groups.py) | 状态机、MIDI 回读、声部候选、冻结对照一致性 |

## 2. 在干净目录跑最小端到端流程

按顺序执行。运行中任一命令出现错误，先看最后一条错误再往下走。安装可在项目专属虚拟环境内完成。

```powershell
python -m venv .venv
$coursePython = ".\.venv\Scripts\python.exe"
& $coursePython -m pip install -r requirements.txt
& $coursePython -m pytest -q -p no:cacheprovider tests
& $coursePython scripts/make_demo_midis.py --out data/demo_raw
& $coursePython scripts/prepare_data.py --config configs/course_smoke.yaml
& $coursePython scripts/train.py --config configs/course_smoke.yaml
& $coursePython scripts/generate.py --checkpoint runs/course_smoke/checkpoints/best.pt --data data/demo_processed --out reports/course_smoke --n 1 --prompt-tokens 32 --tokens 64 --seed 1337
$demoMIDI = Get-ChildItem reports/course_smoke -File -Filter '*.mid' | Select-Object -First 1
& $coursePython scripts/render_demo_wav.py --input $demoMIDI.FullName --out reports/course_smoke/preview.wav
```

依次检查 `data/demo_processed/manifest.json`、`runs/course_smoke/run_summary.json`、`reports/course_smoke/manifest.json` 与 WAV。预期 10 首合成 MIDI、8 个优化步、一份生成 MIDI 和一份 WAV。演示目的为验证接口与文件流；课程模型效果见 [05 的冻结资料](../05_tuning/README.md)。短训练输出默认复用路径，重跑请在新的检出目录执行。新生成的 WAV 路径已有文件时渲染脚本会报错，可以给 `--out` 一个新文件名。

## 3. 复跑课程模型

先按 [数据指南](../02_data/README.md) 在当前 PowerShell 窗口处理目标语料并保留 `$targetMidi` 变量，把目标语料写到 `data/processed`，并复核 **92 首、74/9/9、206 token**。从 GitHub 检出后先用下方还原命令组合权重分块并校验 SHA-256。本地整理版已有完整权重，命令会校验现有文件。还原后的 checkpoint 位于 `runs/scratch_92/checkpoints/best.pt` 与 `runs/ft_maestro/checkpoints/best.pt`。以下各条输出用新目录。

```powershell
python scripts/restore_checkpoints.py
Get-FileHash -Algorithm SHA256 runs/scratch_92/checkpoints/best.pt, runs/ft_maestro/checkpoints/best.pt
python scripts/generate_groups.py --checkpoint runs/ft_maestro/checkpoints/best.pt --out reports/recheck_ft --condition free,skeleton --n 9 --seed 1337 --temperature 1.0 --top-p 0.95 --top-k 40 --repetition-penalty 1.05 --repetition-window 64
python scripts/generate_groups.py --checkpoint runs/scratch_92/checkpoints/best.pt --out reports/recheck_scratch --condition free,skeleton --n 9 --seed 1337 --temperature 1.0 --top-p 0.95 --top-k 40 --repetition-penalty 1.05 --repetition-window 64
python scripts/verify_groups.py --group reports/recheck_ft/free --group reports/recheck_ft/skeleton --group reports/recheck_scratch/free --group reports/recheck_scratch/skeleton --pair reports/recheck_scratch/skeleton:reports/recheck_ft/skeleton --quiet
```

比对哈希前 12 位 `bc44e4b5d87c`、`2d8e2c9a0904` 及[冻结清单](../05_tuning/evidence/frozen_v4/freeze.json)。PyTorch、设备和采样实现可能影响重跑的逐音输出，报告所用环境和 manifest。完整训练配方和预训练初始化文件的情况见 [模型指南](../03_model/README.md)。

### 四小节原型、密度与候选

```powershell
python scripts/generate_phrase_pilot.py --config configs/phrase_pilot.json --out reports/recheck_phrase
python scripts/generate_phrase_pilot.py --config configs/phrase_density_cap.json --out reports/recheck_cap
py -3.12 -m pip install -r requirements-audio.txt
py -3.12 scripts/render_phrase_pilot.py --input reports/recheck_phrase
py -3.12 scripts/render_phrase_pilot.py --input reports/recheck_cap
py -3.12 scripts/inspect_melody_candidates.py --pilot reports/recheck_phrase --out reports/recheck_melody --midi-dir $targetMidi
```

试听分别打开各自生成目录中的 HTML。候选诊断用 `reports/recheck_melody/index.html`。原型自己的两种音源有独立试题，方法对照请用同一种音源。旋律候选页是开发检查；按[旋律诊断记录](../05_tuning/evidence/pilot/MELODY_NEXT_DECISION_2026-11-30.md)记录人工判读。

## 4. 给提交负责人

1. 在另一台机器或另一目录按第二节完成端到端流程。记录日期、系统、Python、PyTorch、CPU/GPU、通过和跳过的测试数。
2. 从同目录打开至少一组课堂实际要播的音乐，核对前奏时间、两侧共同前奏、A/B 标签和失败案例。
3. 交付课堂代码、配置、运行入口、必要的权重、离线音频与贡献记录。课程原曲音频按组内材料管理；对公开链接可直接用[合成演示](demo/README.md)。

交付包中的代码副本有三处复现适配：CPU 训练和验证跳过 CUDA 专用 FP16 autocast，语料回归测试查找仓库原 MIDI 目录，旋律诊断支持显式传入 `--midi-dir`。原工作区与历史权重未改动。
