# 下一步：先验收旋律候选，再决定旋律条件实验

## 当前推荐

接受决策者更新：分段解码及一次密度上限作为已完成的探索性对照，暂不作为最终推荐方法。旧输出全部保留，不继续扫描阈值、温度、种子。

目标仍是更像人写、更有音乐性。下一项最小工作是检查“算法能否找到我们要控制的旋律”，而不是立即再生成一批续写。

## 已立刻完成的前置检查

公开包省略三首候选的原试听页、MIDI、WAV 和衍生文件。清单保留逐曲候选结果及音源、源码哈希。可按本页末尾步骤重新生成试听页。[冻结候选清单](melody_diagnostic_20261130/manifest.json)

- 只用已调试过的ff6shap、ff7themep、ultros前奏，不用真人后续，不动保留六首。
- 每首提供完整前奏、候选单线、叠加钢琴卷帘、MIDI和逐音CSV。
- 算法：每个起音选最高音；若已有更高音仍在持续，则不选这个新起音；对选中音符的重叠做截短，保留休止。
- 它是待人工检查的基线，不是已验证的旋律分离。未用“让跳跃尽量小”的评分挑一个看起来平滑的声部。
- 未加载模型、未训练、未生成新续写、未调用云服务。

| 曲目 | 前奏音数 | 候选音数 | 检查中已见的风险 |
|---|---:|---:|---|
| ff6shap | 26 | 14 | 没有超过八度的候选相邻跳跃，但这不能证明它找对了旋律 |
| ff7themep | 41 | 11 | 候选中出现-33、+17半音跳跃，可能串入低音伴奏，需听评确认 |
| ultros | 88 | 34 | 开头高低音交替，候选中多次超过八度，不能直接当可靠旋律 |

这些是**真人前奏被算法提取后的候选统计**，不能用于证明AI旋律比真人差，也不能据此惩罚模型的大跳。必须区分原音乐的声部交织、候选算法错误和生成模型错误。

原始MIDI分别有10/6/3条轨道，但轨道可能含元数据，轨道数不等于声部数。ultros原始文件有两个音符通道；当前规范化过程和REMI表示未保留旋律/伴奏角色。不能假设现有模型可直接按“右手旋律轨”条件生成。

## 现在只需要一次短试听

每首先听完整前奏，再听候选单线。判断候选是否抓住你会跟随/哼唱的主线：

- 基本抓住主旋律；
- 夹入明显伴奏（记秒数）；
- 主要不是旋律；
- 这段本来就没有明确主旋律。

无需重新做12题或导出JSON，聊天回复三首的判断即可。音符少的候选会更轻，两段采用同一音源和增益；音量不是该诊断的目标。为了只审查前奏，边界延音被截到前奏终点，另留1秒释放，因此不据此评价句尾质量。

## 后续分支和停止条件

**若候选基本可靠**：只在通过检查的开发前奏上预先固定一个短动机，再设计一次“有/无旋律条件”的小对照。先写清如何控制音域、动机与角色，保持同权重/同种子/同节奏背景。需要明确：人工或规则提供了哪些结构，模型还生成什么；不能把硬给的旋律叫模型自己学会。不要同时加入和弦库、声部分离训练和密度新阈值。

**若候选明显错误**：不把这条简单规则接进生成器。最多用一天确认原始轨道/通道能否提供可靠标签；若不能，提交给决策者二选一：接受“人工指定旋律提示的辅助创作”这个较窄任务，或停止本轮算法研发并如实收尾。人工选一个好动机可用于原型，但不是自动系统性能的证据。

**无论哪个分支**：不承诺小步跳进就更好听；不把末尾强行落主音当完整乐句；不在反复试听中挑最好种子。单个乐句的旋律发展可能还依赖和声、节奏与声部，当前小模型未必具备这些能力。

建议下一次开发决策最多用1–2天，沿用原定第5天收口线（2026-12-04，若课程时间变更另调）。任何新实验无跨曲目/种子的稳定可听收益，就保留为负结果，转报告与展示。此时的课程结论仍然完整：训练与迁移→节奏硬控制→分段释放→密度诊断→旋律局限。

## 文件与验收

- [候选实现](../../../04_implementation/project/src/musicgen/melody.py)
- [诊断生成脚本](../../../04_implementation/project/scripts/inspect_melody_candidates.py)
- [候选边界测试](../../../04_implementation/project/tests/test_melody_candidate.py)
- [首轮试点协议](phrase_pilot_20261130/protocol.json) · [首轮生成清单](phrase_pilot_20261130/manifest.json)

### 在公开代码包本地生成试听页

在 `04_implementation/project` 根目录准备 `data/processed`、相应微调权重和三首原始 MIDI。沿用数据准备步骤设置的 `$targetMidi` 路径。候选脚本从首轮输出取前奏，并读取原始 MIDI 的轨道与通道信息。[数据准备](../../../02_data/README.md) · [权重与环境](../../README.md) · [音源](../../../04_implementation/project/assets/soundfonts/README.md)

```powershell
$candidateStamp = Get-Date -Format yyyyMMdd_HHmmss
$pilotRecheck = "reports/phrase_pilot_recheck_$candidateStamp"
$candidateOut = "reports/melody_diagnostic_recheck_$candidateStamp"
python scripts/generate_phrase_pilot.py --config configs/phrase_pilot.json --out $pilotRecheck
if ($LASTEXITCODE -ne 0) { throw '首轮试点生成失败' }
py -3.12 -m pip install -r requirements-audio.txt
if ($LASTEXITCODE -ne 0) { throw '音频依赖安装失败' }
py -3.12 scripts/inspect_melody_candidates.py --pilot $pilotRecheck --midi-dir $targetMidi --out $candidateOut
```

打开新目录中的 `index.html`，逐首比较完整前奏与提取出的候选单线。

### 历史复现命令（原项目检出目录）

仅当原项目已保留首轮试点的默认完整输出和原始 MIDI 时，从该版本的原项目根目录可运行下列命令。

```powershell
py -3.12 scripts/inspect_melody_candidates.py --out reports/melody_diagnostic_reproduction
```

新增测试涵盖高音持续时排除新低音、候选单音化且不改写源音符、空窗口不补音。它们验证算法行为，不验证旋律提取准确率。声部是否选对等待人工判断。
