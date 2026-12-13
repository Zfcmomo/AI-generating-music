# 第 18 组组员交付记录与仓库权属总表（v5-pop909）

由实际负责人填写。把文件链接或复现命令写到最后一列；个人技术报告（≥3,000 字）需清晰记录本人提出的假设、代码审核、亲自复跑命令与独立数据分析。

| 环节 | 需验收的材料 | 负责人 | 文件／验证记录 |
|---|---|---|---|
| 01 论文阅读 | 文献对照表（REMI / Music Transformer / POP909 / NotaGen / 评估综述）、MIDI→REMI 示例 | 熊煊鹏 | [01_literature/README.md](01_literature/README.md) |
| 02 数据工程 | POP909 对齐数据卡、VGM-92 双切分与延续性审计、0 泄露与 `FF4` 同主题核查 | 余嘉梁 | [02_data/README.md](02_data/README.md) |
| 03 模型与训练 | 2.70M 架构图、全事件监督预训练与 `lr=1e-4` 密验证训练曲线、云端流水线记录 | 贺正高 | [03_model/README.md](03_model/README.md) |
| 04 实现与交付 | 独立环境 `124 passed, 1 skipped` 验收、v5 权重还原、离线 A/B 试听件 | 周付超 | [04_implementation/README.md](04_implementation/README.md) |
| 05 调优与评估 | `64/10/18` 主线 5 种子结果、`74/9/9` 2×2 移调双刃剑、26 维验证、16 人盲听与 `FF3` 惩罚窗治理 | 贺正高（训练曲线）/ 周付超（解码评测与盲听） | [05_tuning/README.md](05_tuning/README.md) |

## 17 页主讲 + 5 页附录 / 20 分钟四人汇报与全仓代码 100% 归属表（零重叠、零遗漏）

下表将仓库现存的全部 **`src/musicgen/`（20 文件）**、**`configs/`（10 文件）**、**`scripts/`（26 个 Python 脚本 + `README.md`）**、**`tests/`（14 文件）** 与 **`deploy/`** 100% 无重叠、无遗漏地分配给第 18 组四位成员，与 17 页主讲 + 5 页附录 / 20 分钟 PPT 严格一一对应：

| 组员 | 汇报页码与时长 | 对应课程环节 | `src/musicgen/`（20） | `configs/`（10） | `scripts/`（26 `.py` + `README.md`） | `tests/`（14） | `deploy/` 与课程证据归属 |
|---|---|---|---|---|---|---|---|
| **熊煊鹏**<br>文献、符号表征与盲听收集 | **S1–S4**<br>（4.5 min） | `01_literature` + 词表/基线与盲听后端 | `events.py`、`tokenizer.py`、`baselines.py`（3） | `tsd_small.yaml`（1） | `make_listening_test.py`、`collect_submissions.py`、`build_v5_bws_site.py`、`collect_bws_submissions.py`、`ops/fetch_submissions.py`、`ops/github_pages_admin.py`、`ops/pack_share.py`、`ops/probe_anonymous.py`、`ops/setup_obs.py`、`ops/verify_pages_live.py`（10） | `test_tokenizer.py`、`test_collect_submissions.py`、`test_bws_listening.py`（3） | `deploy/listening-results/`、`course-project-guide/01_literature/` |
| **余嘉梁**<br>数据工程、POP909 对齐与音频 I/O | **S5–S7**<br>（4.5 min） | `02_data` + MIDI/POP909 对齐与音频渲染 | `midi_io.py`、`pop909.py`、`dataset.py`、`audio.py`、`piano_audio.py`（5） | `remi_small_test18.yaml`（1） | `prepare_data.py`、`prepare_pop909.py`、`normalize_key_dataset.py`、`make_demo_midis.py`、`render_demo_wav.py`（5） | `test_midi_io.py`、`test_pop909.py`、`test_alignment.py`、`test_audio.py`、`test_piano_audio.py`、`test_key_normalization.py`（6） | `course-project-guide/02_data/`（含 `evidence/target/`、`v5_pop909_audit/`） |
| **贺正高**<br>模型构建、全事件监督预训练与云端训练 | **S8–S11**<br>（5.0 min） | `03_model` + `05_tuning` 训练曲线与云端流水线 | `__init__.py`、`config.py`、`model.py`、`train.py`、`checkpoint.py`、`plots.py`（6） | `remi_small.yaml`、`remi_scratch_t18_aug0.yaml`、`remi_pop909_pretrain.yaml`、`remi_pop909_pretrain_keynorm.yaml`、`remi_ft_pop909.yaml`、`remi_ft_pop909_t18.yaml`、`remi_ft_pop909_t18_keynorm.yaml`（7） | `train.py`、`plot_curves.py`、`compare_runs.py`、`restore_checkpoints.py`（4） | `conftest.py`、`test_v5_configs.py`（2） | `deploy/make_bundle.py`、`deploy/run_pop909.sh`、`deploy/run_t4_extra.sh`、`deploy/README.md`、`course-project-guide/03_model/`、`05_tuning/evidence/runs/` |
| **周付超**<br>受控解码、多随机种子评估、盲听分析与交付 | **S12–S17**<br>（6.0 min） | `04_implementation` + `05_tuning` 评测、治理与试听 | `sampling.py`、`prompt_cut.py`、`generate.py`、`metrics/__init__.py`、`metrics/core.py`、`metrics/report.py`（6） | `course_smoke.yaml`（1） | `generate.py`、`evaluate.py`、`eval_multiseed.py`、`eval_keynorm_multiseed.py`、`run_v5_decoding_sweep.py`、`make_presentation_figures.py`、`audition_piece.py`、`scripts/README.md`（7 `.py` + 索引） | `test_model_sampling.py`、`test_eval_multiseed.py`、`test_dataset_metrics.py`（3） | `course-project-guide/04_implementation/`（含 `demo/v5_samples/`）、`05_tuning/figures/`、`05_tuning/evidence/v5_multiseed_test18/`、`v5_multiseed_74/`、`v5_temp_sweep/`、`reports/bws_archive_20261213_1439/` |

> 核对统计：`src/musicgen/` 3+5+6+6=**20**；`configs/` 1+1+7+1=**10**；`scripts/` 10+5+4+7=**26 `.py`**（加 `scripts/README.md`）；`tests/` 3+6+2+3=**14**；`deploy/` 全部子目录与脚本 100% 归属明确，零重叠、零遗漏。

## 一次工作记录模板

- 组员和日期：
- 要回答的问题：
- 我亲自完成的工作：
- 代码、配置或实验版本（分支 `v5-pop909`）：
- 同一对照中固定的设置：
- 复现命令或文件链接：
- 实测结果、失效边界和下一步：
- 在课程展示的第几页、第几分钟讲：

## 提交前联排检查

- [ ] 四位组员按 17 页主讲 + 5 页附录 / 20 分钟分工讲解（熊煊鹏 4.5m / 余嘉梁 4.5m / 贺正高 5.0m / 周付超 6.0m），另留 2–3 分钟课堂讨论。
- [ ] 每篇个人技术报告不少于 3,000 字，引用的实验数字与 [docs/RESULTS.md](../docs/RESULTS.md) 及对应证据文件完全一致。
- [ ] 现场播放的 A/B 音频采用统一音源、等长窗口、共享增益且明确标注接缝时刻（离线备份见 [04_implementation/demo/v5_samples/](04_implementation/demo/README.md)）。
- [ ] 所有指标表均明确标注数据切分（`64/10/18` 或 `74/9/9`）、5 解码种子、采样超参与双敏感性复核口径。
- [ ] 在干净环境中确认 `python -m pytest -q` 通过（**124 passed, 1 skipped**）且全部 Markdown 链接零断链。
