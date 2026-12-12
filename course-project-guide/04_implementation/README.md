# 04 代码编写、纯自由解码复现与验收（v5-pop909）

以下命令均从**仓库根目录**执行（本文件位于 `course-project-guide/04_implementation/`，仓库根目录即 `../../`）。`src/`、`configs/`、`scripts/`、`tests/` 与 `assets/soundfonts/` 仅在根目录维护唯一事实来源，不再保存副本。

## 1. 环境安装与核心入口

已验证环境：**Python 3.9–3.12**（实测 Python 3.9.13 / 3.12）、**PyTorch 2.0.1+cu118**。核心运行仅依赖 PyTorch、NumPy、PyYAML、Matplotlib（见 [pyproject.toml](../../pyproject.toml) 与 [requirements.txt](../../requirements.txt)），安装二选一：

```powershell
pip install -e ".[dev]"           # 可编辑安装 + pytest
pip install -r requirements.txt   # 安装运行与测试依赖（已含 pytest）
```

如需采样钢琴音色（SoundFont）离线渲染，另装可选依赖：`pip install -e ".[audio]"` 或 `pip install -r requirements-audio.txt`（需 Python ≥3.10 + `tinysoundfont`）。

| 阶段 | 命令行入口 | 核查重点 |
|---|---|---|
| POP909 源域准备 | [prepare_pop909.py](../../scripts/prepare_pop909.py) | 909 首 0 失败、网格命中率中位 2.08%→97.65%、CC64 截断短音 2.29%、206 词表 |
| 目标域准备 | [prepare_data.py](../../scripts/prepare_data.py) | 92 首 0 失败、206 词表、`64/10/18`（`remi_small_test18.yaml`）与 `74/9/9`（`remi_small.yaml`） |
| 训练与微调 | [train.py](../../scripts/train.py) | 配置快照、全事件监督（`mask_token_types: []`）、`lr=1e-4` 每 25 步密验证、`best.pt` |
| 单模型纯自由生成 | [generate.py](../../scripts/generate.py) | 完整小节边界切前奏、显式首个 `Bar` 进入下一小节、REMI 状态机纯自由采样 |
| 5 种子自由解码评测 | [eval_multiseed.py](../../scripts/eval_multiseed.py) | 18 曲×5 种子无伪重复配对检验（`p_sign`/`p_perm`/Bootstrap CI）与原曲延续性审计 |
| 26 维标准评测 | [evaluate.py](../../scripts/evaluate.py) | 26 项标量 + JS 散度 + `random`/`unigram`/`markov` 基线对照 + 零机械复读告警检查 |
| 权重还原与校验 | [restore_checkpoints.py](../../scripts/restore_checkpoints.py) | 校验或拼装 4 份 v5 checkpoint（`assets/checkpoint_parts/manifest.json`） |
| 单元测试套件 | [tests/](../../tests/) | **118 passed, 1 skipped**（SMF、POP909 对齐、调性归一化、tokenizer、状态机、分类型控温、多随机种子统计、三轨盲听） |

## 2. 干净环境最小端到端冒烟流程（纯 CPU）

在仓库根目录按顺序执行，用于验证数据、训练、纯自由解码、音频渲染与全部单元测试链路：

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -e ".[dev]"
& $py -m pytest -q -p no:cacheprovider
& $py scripts/make_demo_midis.py --out data/demo_raw
& $py scripts/prepare_data.py --config configs/course_smoke.yaml
& $py scripts/train.py --config configs/course_smoke.yaml
& $py scripts/generate.py --checkpoint runs/course_smoke/checkpoints/best.pt --data data/demo_processed --out reports/course_smoke --n 1 --prompt-tokens 32 --tokens 64 --seed 1337
$demoMIDI = Get-ChildItem reports/course_smoke -File -Filter '*.mid' | Select-Object -First 1
& $py scripts/render_demo_wav.py --input $demoMIDI.FullName --out reports/course_smoke/preview.wav
```

预期产物：`data/demo_processed/manifest.json`（10 首合成 MIDI）、`runs/course_smoke/run_summary.json`（8 步短训）、`reports/course_smoke/`（1 份生成 MIDI 与 `preview.wav`）。冒烟仅验证代码与文件流，真实效果见 [05 调优指南](../05_tuning/README.md)。当前测试套件实测为 **118 passed, 1 skipped**（跳过项为可选 `tinysoundfont` 音频测试）。

## 3. 复跑 v5 课程模型与 5 种子评测

### 3.1 准备目标数据并还原 4 份 v5 权重

4 份 v5 checkpoint 各约 32.6 MB，**不直接提交到 Git**；仓库跟踪 [assets/checkpoint_parts/manifest.json](../../assets/checkpoint_parts/manifest.json) 记录字节数与完整 SHA-256：

| Checkpoint 名称 | 字节数 | SHA-256 前 12 位 | 还原路径 |
|---|---:|---|---|
| `pop909_pretrain` | 32,564,721 | `49a96599acf4` | `runs/pop909_pretrain/checkpoints/best.pt` |
| `ft_pop909_t18_aug6` | 32,564,721 | `e9586071a330` | `runs/ft_pop909_t18_aug6/checkpoints/best.pt` |
| `ft_pop909_t18_aug0` | 32,564,294 | `c09aabf6a9ab` | `runs/ft_pop909_t18_aug0/checkpoints/best.pt` |
| `scratch_t18_aug6` | 32,564,721 | `a426d6af70d7` | `runs/scratch_t18_aug6/checkpoints/best.pt` |

```powershell
# 1) 生成 VGM-92 主切分（64/10/18）与复核切分（74/9/9）
python scripts/prepare_data.py --config configs/remi_small_test18.yaml --out data/processed_v5_test18
python scripts/prepare_data.py --config configs/remi_small.yaml --out data/processed

# 2) 还原或校验 4 份 v5 checkpoint
python scripts/restore_checkpoints.py
# 本地无分片时，显式指定 GitHub Release 基址下载并校验：
# python scripts/restore_checkpoints.py --release-url <release_base_url>
# 仅校验本机已有权重：
# python scripts/restore_checkpoints.py --verify-only
```

### 3.2 复现主线 5 种子纯自由解码配对评测与 26 维标准评测

```powershell
# 1) 复现 64/10/18 主线 18 首 × 5 种子纯自由解码配对评测
python scripts/eval_multiseed.py `
  --models scratch_t18_aug6=runs/scratch_t18_aug6/checkpoints/best.pt `
           ft_pop909_t18_aug6=runs/ft_pop909_t18_aug6/checkpoints/best.pt `
           ft_pop909_t18_aug0=runs/ft_pop909_t18_aug0/checkpoints/best.pt `
  --data data/processed_v5_test18 `
  --seeds 1337,2024,3407,42,777 `
  --save-midis `
  --out reports/recheck_multiseed_t18

# 2) 复现 26 维标准评测（含 random / unigram / markov 基线与零复读验证）
python scripts/evaluate.py --checkpoint runs/ft_pop909_t18_aug6/checkpoints/best.pt --data data/processed_v5_test18 --out reports/recheck_eval_ft_t18
python scripts/evaluate.py --checkpoint runs/scratch_t18_aug6/checkpoints/best.pt --data data/processed_v5_test18 --out reports/recheck_eval_scratch_t18

# 3) 推荐惩罚窗治理参数（rep_window=192, rep_penalty=1.05）单曲自由续写示例
python scripts/generate.py --checkpoint runs/ft_pop909_t18_aug6/checkpoints/best.pt --data data/processed_v5_test18 --out reports/recheck_gen_win192 --n 4 --repetition-penalty 1.05 --repetition-window 192
```

## 4. 离线试听与交付核对

[`demo/`](demo/README.md) 直接内置两类无需训练即可播放的材料：

- **8 步合成冒烟演示**：`preview.mid` / `preview.wav`，核对端到端代码与渲染链路；
- **真实 v5 纯自由解码 A/B 速听对比（`demo/v5_samples/`）**：收录 `ff4-fight1` 与 `ff8-lfp` 两首代表曲目的等长共享增益 A/B 对比 WAV（A = `scratch_t18_aug6`，B = `ft_pop909_t18_aug6`）与完整 4 曲审计清单 `listening_manifest.json`，课堂可直接脱机播放。

独立环境复验记录见 [VERIFICATION.md](VERIFICATION.md)。
