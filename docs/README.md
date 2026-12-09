# 技术文档索引（`docs/`）

本目录是项目技术文档的**单一事实来源（Single Source of Truth）**，`course-project-guide/` 中涉及架构、选型、评估与实验结果的正文均直接链接至此，不再维护副本。

## 主文档（对外阅读与引用入口）

| 文档 | 内容与用途 |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | 工程模块、数据流、REMI/TSD 词表、模型结构与约束采样器设计 |
| [EVALUATION.md](EVALUATION.md) | 26 项客观指标定义、告警阈值、基线对照与盲听协议（含每项指标的边界） |
| [RESULTS.md](RESULTS.md) | 从 v1 基线到 v4 冻结对照的完整定量结果与局限分析 |
| [REFACTOR_PLAN.md](REFACTOR_PLAN.md) | 从早期 Notebook 到模块化工程的诊断、技术选型依据与取舍记录 |
| [PROGRESS.md](PROGRESS.md) | 项目里程碑、当前测试与复验状态汇总 |

## 历史过程与阶段交接归档（`archive/`）

以下 5 份带日期后缀的文档记录了 `2026-11-30` 阶段的开发交接、探索性试点听评与原型诊断；保留用于溯源，对外核心结论请以主文档及 [course-project-guide/05_tuning/README.md](../course-project-guide/05_tuning/README.md) 为准。

| 归档文档 | 内容 |
|---|---|
| [archive/DECISION_HANDOFF_2026-11-30.md](archive/DECISION_HANDOFF_2026-11-30.md) | v4 冻结阶段的完整交接背景、模块清单与复现状态 |
| [archive/NEXT_STEPS_2026-11-30.md](archive/NEXT_STEPS_2026-11-30.md) | 四小节乐句原型与音色渲染方案设计 |
| [archive/PILOT_FEEDBACK_2026-11-30.md](archive/PILOT_FEEDBACK_2026-11-30.md) | 3 首开发曲四小节试点与 1.5 倍密度上限的听评反馈 |
| [archive/MELODY_NEXT_DECISION_2026-11-30.md](archive/MELODY_NEXT_DECISION_2026-11-30.md) | 启发式旋律候选声部诊断与人工核对记录 |
| [archive/MOTIF_GUIDANCE_2026-11-30.md](archive/MOTIF_GUIDANCE_2026-11-30.md) | 人工确认动机上的固定强度软提示原型记录 |
