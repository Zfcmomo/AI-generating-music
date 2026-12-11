# 技术文档索引（`docs/`）

本目录是项目技术文档的**单一事实来源（Single Source of Truth）**，`course-project-guide/` 中涉及架构、选型、评估与实验结果的正文均直接链接至此，不再维护副本。

## 主文档（对外阅读与引用入口）

| 文档 | 内容与用途 |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | 工程模块分层、POP909 节拍对齐与 VGM-92 数据流、206 词表 REMI、Transformer 模型与约束采样器设计 |
| [EVALUATION.md](EVALUATION.md) | 多随机种子纯自由解码配对评测（逐曲均值防伪重复、符号/置换/Bootstrap CI、双敏感性复核）与 26 维客观指标边界 |
| [RESULTS.md](RESULTS.md) | `v5-pop909` 完整实验结果：POP909 数据对齐审计、`64/10/18` 主线 18 曲 × 5 种子、`74/9/9` 2×2 移调双刃剑、26 维验证与惩罚窗治理 |
| [REFACTOR_PLAN.md](REFACTOR_PLAN.md) | 从早期 Notebook 到模块化工程的诊断、技术选型依据与取舍记录 |
| [PROGRESS.md](PROGRESS.md) | 项目演进与 `v5-pop909` 里程碑、当前测试与复验状态汇总 |
