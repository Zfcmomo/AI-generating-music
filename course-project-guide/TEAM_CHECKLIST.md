# 组员交付记录

由实际负责人填写。把文件链接或复现命令写到最后一列。使用助理生成或修改的代码时，个人报告可以具体记录本人提出的假设、审核的逻辑、亲自复跑的步骤和独立分析。

| 环节 | 需验收的材料 | 负责人 | 文件／验证记录 |
|---|---|---|---|
| 01 | 一页论文比较、核对过的引用、方法年份口径 | 成员 A（待填姓名） | 待填 |
| 02 | 数据卡、处理示例、同主题候选及划分限制 | 成员 B（待填姓名） | 待填 |
| 03 | 模型图、固定与预测事件标注、训练曲线 | 成员 C（待填姓名） | 待填 |
| 04 | 干净目录复现日志、最终代码包和离线音频 | 成员 D（待填姓名） | 待填 |
| 05 | 调优表、至少一个失败案例、指标和听感的边界 | 成员 C（训练实验）/ 成员 D（解码评估） | 待填 |

## 四人仓库模块与汇报分工映射（与 20 分钟 PPT 一致）

将 5 个课程环节按代码边界与「机制 → 对应实验」闭环均衡划分给 4 位成员，确保每人均承担独立源码、测试与 3,000+ 字个人技术报告，且台上讲解与仓库权属一一对应：

| 组员 | 汇报页码与时长 | 对应课程环节 | 仓库核心代码与文档归属 |
|---|---|---|---|
| **成员 A**（文献与符号表征） | S1–S4（4.5 min） | `01_literature` + 表征层与盲听收集 | `course-project-guide/01_literature/`、`src/musicgen/events.py`、`tokenizer.py`、`baselines.py`、`configs/tsd_small.yaml`、`deploy/listening-results/`、`scripts/collect_submissions.py`、`make_listening_test.py`、`make_pair_test.py`、`tests/test_tokenizer.py`、`test_collect_submissions.py` |
| **成员 B**（数据工程与音频 I/O） | S5–S7（4.5 min） | `02_data` + MIDI/音频 I/O 层 | `course-project-guide/02_data/`、`src/musicgen/midi_io.py`、`dataset.py`、`audio.py`、`piano_audio.py`、`scripts/prepare_data.py`、`prepare_maestro.py`、`make_demo_midis.py`、`render_demo_wav.py`、`tests/test_midi_io.py`、`test_alignment.py`、`test_audio.py`、`test_piano_audio.py` |
| **成员 C**（模型构建与训练实验） | S8–S11（5.0 min） | `03_model` + `05_tuning` 训练期实验 | `course-project-guide/03_model/`、`src/musicgen/model.py`、`train.py`、`config.py`、`checkpoint.py`、`plots.py`、`configs/remi_small.yaml`、`remi_maestro_pretrain.yaml`、`scripts/train.py`、`plot_curves.py`、`compare_runs.py`、`restore_checkpoints.py`、`deploy/`（除 `listening-results/`）、`05_tuning/evidence/runs/`、`fig1` & `fig2` |
| **成员 D**（受控解码与效果评估） | S12–S17（6.0 min） | `04_implementation` + `05_tuning` 解码与评估 | `course-project-guide/04_implementation/`、`05_tuning/`（`frozen_v4` / `recheck_20261207` / `pilot`）、`src/musicgen/sampling.py`、`plan.py`、`generate.py`、`metrics/`、`phrase.py`、`motif.py`、`melody.py`、`configs/course_smoke.yaml`、`motif_guidance.json`、`phrase_*.json`、`scripts/generate*.py`、`evaluate.py`、`verify_groups.py`、`summarize_groups.py`、`measure_seam.py`、`inspect_melody_candidates.py`、`render_phrase_pilot.py`、`make_presentation_figures.py`、`tests/test_model_sampling.py`、`test_rhythm_plan.py`、`test_phrase.py`、`test_motif_guidance.py`、`test_melody_candidate.py`、`test_dataset_metrics.py`、`fig3`–`fig5` |

## 一次工作记录

- 组员和日期：
- 要回答的问题：
- 我亲自完成的工作：
- 代码、配置或实验版本：
- 同一对照中固定的设置：
- 复现命令或文件链接：
- 初步结果、失效条件和下一步：
- 在课程展示的第几分钟讲：

## 提交前联排

- [ ] 四位组员各讲自己做的工作，技术讲解合计约 20 分钟，另留 2–3 分钟讨论。
- [ ] 每篇报告不少于 3000 字，引用、图表、实验发现与本人讲解一致。
- [ ] 现场用统一音源、等长窗口、明确标过接缝的音频。准备离线备份并提前试播。
- [ ] 指标表标出数据划分、随机种子、实验版本。临时试听、技术验收和多人听评分别标注。
- [ ] 打开准备提交的压缩包做最后一次运行和音频检查。按老师公布的日期交代码、幻灯片和报告。
