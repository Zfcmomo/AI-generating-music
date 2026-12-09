# 05 调优与实验证据索引（`evidence/`）

本目录按实验阶段与权威层级归档所有已入库的定量证据，便于审阅者快速区分**对外冻结基线**、**代码修复后复验**与**历史/探索记录**。

| 目录 / 文件 | 权威层级 | 词表 / 版本 | 内容与引用口径 |
|---|---|---|---|
| [frozen_v4/](frozen_v4/) | **对外冻结主基线**（2026-11-17） | 206 词表（v4） | 课程汇报与文档引用的冻结基准：四组汇总（`summary.json`）、逐曲同起音不协和（`harsh_pairs.json`：`0.012 vs 0.057`，6 胜 0 负 3 平，`p = 0.03125`）、接缝表（`seam.md`）、[验收报告](frozen_v4/V4_ACCEPTANCE.md) 及图 5 的 4 首案例 MIDI（`case_study/`）。 |
| [recheck_20261207/](recheck_20261207/) | **修复后独立复验**（2026-12-07） | 206 词表（v4） | 修复 `sampling.py`/`plan.py`/`model.py` 缺陷后在本机 MX450、seed 1337 上重跑的轻量验收产物：四组 `9/9` 通过、骨架密度仍精确 `10.603`，不协和方向一致但差距收窄为 `0.038 vs 0.049`（4 胜 1 负 4 平，`p = 0.375`）。汇报时**与 `frozen_v4/` 并列披露**，避免过度外推。 |
| [v4_temp_sweep_summary.json](v4_temp_sweep_summary.json) | **v4 温度扫描证据**（2026-12-07） | 206 词表（v4） | `ft_maestro` 自由条件 5 点温度扫描（`T = 0.8..1.2`），支撑 [图 3](../figures/fig3_temperature_decoupling.png)（验证 NLL 恒为 `1.1820`，而解码分布随温度显著偏移）。 |
| [runs/](runs/) | **全量训练日志与曲线** | 206 & 238 词表 | 9 个完整训练 run 的 `config.json`、`metrics.jsonl`、`run_summary.json`、`train.log` 及统一 220 DPI 双轴 `curves.png`（含 `maestro_pretrain`、`ft_maestro`、`scratch_92`、`course_aug0`、`course_aug6` 与 4 个历史 238 词表/TSD 归档）。 |
| [pilot/](pilot/) | **探索性原型记录**（2026-11-30） | 206 词表（v4） | 3 首开发曲上的四小节分段原型、1.5 倍密度上限与旋律候选诊断 manifest/audit；属开发探索，不等同于正式盲听结论。 |
| [history/](history/) | **历史归档**（v2/v3） | 238 词表 / TSD | 早期 REMI/TSD 对比与旧版温度扫描（`T = 0.9/1.0/1.1`）评估报告；引用时须标注旧词表与旧评估协议，不与 v4 直接混排。 |

> 以上全部数据均被 [scripts/make_presentation_figures.py](../../../scripts/make_presentation_figures.py) 直接读取，可零额外下载一键复现 [../figures/](../figures/README.md) 中的 5 张 300 DPI 汇报图。
