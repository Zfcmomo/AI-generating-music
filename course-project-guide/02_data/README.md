# 02 数据集选取、制作与验收

**本节交付**包括数据来源记录、一张数据及划分图、一份可复核的处理命令记录，以及报告中的数据限制。现有证据在 [`evidence/target`](evidence/target/) 和 [`evidence/maestro`](evidence/maestro/)。训练所需的逐曲中间文件由脚本生成。

## 数据来源与用途

| 语料 | 为什么选 | 已有产物核对 |
| --- | --- | --- |
| 小组收集的目标 MIDI | 包含《最终幻想》等游戏音乐的钢琴改编。课题聚焦钢琴前奏续写，用这批曲目定义目标分布。仓库目录名 `Classical Piano Midi Music` 可用于定位原件 | 92 个 MIDI，293,166 token。train/val/test 为 74/9/9，按曲名和固定种子做稳定哈希划分 |
| MAESTRO v3.0.0 | 规模更大的演奏 MIDI，用于预训练初始化。源域的演奏时间和风格与目标库有差异，可在项目中检验迁移效果 | 1,276 段演奏 MIDI，24,736,568 token。沿用官方 train/validation/test 列，分别为 962/137/177 |

目标库的项目内入口是仓库根目录下的 `Classical Piano Midi Music/midi_songs`。整理时将本地 92 份文件按 Git blob 哈希与 Skuldur 的公开目录核对，文件逐一一致。这能确定一份可核对的公开副本。请最初收集者补记实际取得渠道、取得日期，以及原曲和具体 MIDI 编配的可分享范围。仓库 MIT 文本说明软件与文档的许可，逐曲授权仍需核对。MAESTRO 从官方页面下载 **V3.0.0 MIDI-only**，来源与许可记为 CC BY-NC-SA 4.0。[目标 MIDI 对照目录](https://github.com/Skuldur/Classical-Piano-Composer/tree/15724e2600ff0a1d53afcdfb0565a095c74cf369/midi_songs) · [上游许可文本](https://github.com/Skuldur/Classical-Piano-Composer/blob/15724e2600ff0a1d53afcdfb0565a095c74cf369/LICENSE) · [MAESTRO 官方页面](https://magenta.tensorflow.org/datasets/maestro)

冻结统计见 [目标数据清单](evidence/target/manifest.json)、[目标清洗审计](evidence/target/audit.csv)、[MAESTRO 清单](evidence/maestro/manifest.json)。

## 从原始 MIDI 生成当前数据

以下命令在 PowerShell 中运行。从 `course-project-guide` 根目录进入代码包。`python` 使用实现部分安装依赖的环境。下列命令覆盖完整仓库检出和本地并排两种布局。请在完成一次 `Set-Location` 后保留当前目录，再执行同一节的其他命令。

```powershell
Set-Location .\04_implementation\project
$workspace = (Resolve-Path '../../..').Path
$targetMidi = Join-Path $workspace 'Classical Piano Midi Music/midi_songs'
if (!(Test-Path -LiteralPath $targetMidi -PathType Container)) {
    $targetMidi = Join-Path $workspace 'AI-generating-music/Classical Piano Midi Music/midi_songs'
}
$targetMidi = (Resolve-Path -LiteralPath $targetMidi -ErrorAction Stop).Path
$targetConfig = Join-Path ([System.IO.Path]::GetTempPath()) ("musicgen-target-{0}.yaml" -f [guid]::NewGuid())

@'
from pathlib import Path
import sys
import yaml

cfg = yaml.safe_load(Path('configs/remi_small.yaml').read_text(encoding='utf-8'))
cfg['data']['midi_dir'] = sys.argv[1]
Path(sys.argv[2]).write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding='utf-8')
'@ | python - $targetMidi $targetConfig

python scripts/prepare_data.py --config $targetConfig --out data/processed
```

目标脚本从配置中的 `data.midi_dir` 读 `.mid` 文件。临时配置继承训练和分词配置，只改数据入口。生成结果包括 `pieces.json`、`tokens.npz`、`tokenizer.json`、`vocab.json`、`splits.json`、`audit.csv` 和 `manifest.json`。复验时检查命令退出状态与清单中的 `n_failures`，脚本会记录并跳过无法处理的单个文件。

需要复做预训练数据时，将 `$maestroRoot` 指向解压后同时包含 `maestro-v3.0.0.csv` 和年份目录的那一级。只运行现有目标权重的生成和 v4 推理复现时，处理目标库即可。

```powershell
$maestroRoot = Read-Host '输入包含 maestro-v3.0.0.csv 的本机绝对路径'
$maestroRoot = (Resolve-Path -LiteralPath $maestroRoot -ErrorAction Stop).Path
python scripts/prepare_maestro.py --config configs/remi_small.yaml --root $maestroRoot --out data/processed_maestro
```

复现旧 TSD 分词入口时，可单独生成 `data/processed_tsd`。历史产物的模型和指标另见调优节，当前权重使用 REMI。

```powershell
python scripts/prepare_data.py --config $targetConfig --tokenizer tsd --out data/processed_tsd
```

## 数据验收与课堂图表

运行下列核对命令。目标库应与冻结清单的总数、划分和词表一致。MAESTRO 已处理时还会比较两份词表 JSON 的内容，核对 token 的顺序、索引与类型。

```powershell
@'
from pathlib import Path
import json

def load(directory, name):
    return json.loads((directory / name).read_text(encoding='utf-8'))

target = Path('data/processed')
reference = Path('../../02_data/evidence/target')
manifest = load(target, 'manifest.json')
for key in ('n_pieces', 'n_failures', 'total_tokens', 'vocab_size', 'split_sizes'):
    expected = load(reference, 'manifest.json')[key]
    assert manifest[key] == expected, (key, manifest[key], expected)
for name in ('splits.json', 'vocab.json'):
    assert load(target, name) == load(reference, name), name
maestro = Path('data/processed_maestro')
if (maestro / 'manifest.json').is_file():
    source_reference = Path('../../02_data/evidence/maestro')
    source = load(maestro, 'manifest.json')
    for key in ('n_pieces', 'n_failures', 'total_tokens', 'vocab_size', 'split_sizes'):
        assert source[key] == load(source_reference, 'manifest.json')[key], key
    assert load(maestro, 'splits.json') == load(source_reference, 'splits.json')
    assert load(maestro, 'vocab.json') == load(target, 'vocab.json')
print('target verified; MAESTRO verified when present')
'@ | python -
```

课堂图可以用四个框画出「原始 MIDI → 规范化 → REMI → 按曲目划分的训练窗口」，下方加两组划分数量。框内写以下实测数和处理动作，报告附 `audit.csv` 核对方法。

| 图中位置 | 应展示的事实 |
| --- | --- |
| 原始 MIDI | 目标库原始 PPQ 为 48–1024。92 首中 74 首的首拍号为 4/4。36 首记录了多个速度事件，最多 896 个 |
| 规范化 | 统一 480 PPQ、每四分音符 4 格、音高范围 MIDI 21–108。使用首拍号和一个主速度，合并同起音同音高重复，处理同音重叠。审计计数为解析 83,707 个音符，合并 1,986 个重复后保留 81,721 个音符，另有 3,179 次重叠截短 |
| REMI | 当前词表 206，八档力度，事件包括 `Bar`、`Position`、`Pitch`、`Velocity`、`Duration` 和拍号。历史实验中 238 是旧词表 |
| 划分与窗口 | 按文件曲名先划分，再在单曲内部切 1,024 token 窗口，步长 512。当前目标运行训练窗口 411、验证窗口 20。显示曲目数与窗口数的独立单位 |

## 证据边界及具体剩余任务

- **数据组员**用原曲 MIDI 和审计 CSV 核对一首常规曲与一首存在多速度或不同拍号的曲目，画出量化前后的同一小段。报告写明保留首拍号和主速度后会损失部分原始节拍、速度变化及演奏细节。MAESTRO 的琴键按下时长与乐谱时值有别，量化得出的小节未必与原曲真实小节一致。
- **数据组员**补目标语料的收集来源记录，并人工核查 `FF4`（train）与 `ff4_piano_collections-main_theme`（test）。初查发现两首有 108 个重叠的移调不变 12 事件窗口，约为较小集合的 37.1%。这是可能同主题编曲的线索。报告写明划分键是文件曲名，日后的外部评测按作品和编曲关系归组，当前 v4 数字仍按冻结时的划分引用。MAESTRO 写明沿用官方拆分列，标题相同的不同演奏或乐章需要另查。
- **训练组员**收到可复核的目标清单、词表对照和数据目录后，记录 checkpoint 对应的 run 配置。移调只在训练窗口执行，使用时确认实验配置及训练日志，避免把旧增广 run 写进当前微调设定。
- **评估组员**标明试点 `ff6shap`、`ff7themep`、`ultros` 来自验证集，三个作品各有两个种子。六首保留验证曲已参与过训练 checkpoint 的选择，可检验新解码在其他曲目上的表现。若要给出独立泛化结论，另做去重确认并选未用于训练、选参和反复试听的作品。
