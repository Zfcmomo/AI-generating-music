# 项目里程碑与状态

> 更新：2026-12-12 · 分支 `v5-pop909` · 单元测试 **118 passed, 1 skipped**（跳过项为可选 `tinysoundfont` 音频测试）。

## v5-pop909 核心里程碑

1. **源域升级为真实节拍对齐的 POP909**：
   - 新增 `src/musicgen/pop909.py` 与 `scripts/prepare_pop909.py`，对 909 首 POP909 钢琴编配实施 `beat_midi.txt` 强拍锚定 + CC64 延音踏板展开 + 空小节压缩，0 失败产出 5,252,677 token（206 词表与目标域 VGM-92 逐 token 同构）。
   - 1/16 网格命中率中位数由 **2.08% 跃升至 97.65%**，截断极短音压至 **2.29%**；预训练全面升级为**全事件联合监督**（`mask_token_types: []`），彻底移除时值屏蔽补丁。
2. **数据实证确立纯自由解码范式**：
   - 新增 `src/musicgen/prompt_cut.py` 与 `scripts/eval_multiseed.py`，彻底清理历史上强依赖固定节奏模板的实验代码与旧归档。
   - 对全部 92 首 VGM 原曲运行延续性审计（[vgm92_continuity_audit.md](../course-project-guide/02_data/v5_pop909_audit/vgm92_continuity_audit.md)）：真实接缝 `|log2|` 中位 0.258（p90=0.860），硬复制末 2 小节模板的逐格一致率均值仅 0.444，稀疏前奏占比 7.6%——从数据层面论证必须以纯自由解码衡量真实生成能力。
3. **ModelArts T4 全矩阵训练与双切分评测闭环（11 个 run + 810 次解码扫描）**：
   - 完成 POP909 4,000 步全事件监督预训练（`pop909_pretrain` best **1.1956**；C/Am 调性归一化 `pop909_pretrain_keynorm` best **1.1520**）。
   - 在扩大测试集主切分 **`64/10/18`** 上完成完整 6 模型阶梯对照（`scratch_t18_aug0/aug6`、`pop909_zeroshot`、`ft_pop909_t18_aug6/aug0`、`ft_pop909_t18_keynorm`）：`ft_t18_aug6 vs scratch_t18_aug6` 调内 **0.866 vs 0.771**（17/18 胜，`p_perm = 0.0001`）；纯预训练 `ft_t18_aug0 vs scratch_t18_aug0` 调内 **16/18 胜（`p_perm = 0.0003`）**、撞音 **17/18 胜（`p_perm = 0.0013`）**；`keynorm` 将客观指标刷新至 `in_key 0.906` / `clash 0.036` / `pc_js 0.236` 并经人工 18 曲试听诚实揭示“白键化偏单调”权衡。
   - 完成 **5 种子 × 9 组解码配置 = 810 次自由解码扫描**（[multiseed_decoding_sweep.md](../course-project-guide/05_tuning/evidence/v5_temp_sweep/multiseed_decoding_sweep.md)）：全局温度 `T ∈ [0.8, 1.2]` 100% 严格单调（`T=0.9` 达 90/90 全覆盖甜点），小节边界优雅收尾实现 **6/90 → 90/90（100%）** 完整小节收尾且指标零损，并如实纠偏单种子分类型控温假象。
   - 在复核切分 **`74/9/9`** 上完成完整 2×2（初始化 × 移调增广）消融，与 `64/10/18` 一致复现小语料从零训练移调增广的「降似然、损调性」双刃剑效应。
4. **工程验收与交付治理**：
   - 26 维标准评测确认 `ft_pop909_t18_aug6` 零告警、零机械复读（`repetition_rate = 0.023`，`novelty = 0.977`）。
   - 重复惩罚窗诊断（[rep_window_diagnostic.json](../course-project-guide/05_tuning/evidence/v5_temp_sweep/rep_window_diagnostic.json)）确立推荐安全窗 `rep_window=192, rep_penalty=1.05`（`FF3` 尾段同音连击 7 → 4，`in_key` 0.8125 → 0.8893）。
   - 新增一键四轨等响真钢琴试听脚本 `scripts/audition_piece.py`（支持 18 首独立测试曲任意点听 `origin / scratch / ft_pop909 / ft_keynorm`），并上线方案 A 三轨 Best–Worst + 图灵判断盲听站点。
   - 4 份 v5 checkpoint 元数据与 SHA-256 写入 [assets/checkpoint_parts/manifest.json](../assets/checkpoint_parts/manifest.json)；4 首真实 A/B 速听 WAV 归档于 [course-project-guide/04_implementation/demo/v5_samples/](../course-project-guide/04_implementation/demo/README.md)。
   - 测试套件精简重构并全部通过：**118 passed, 1 skipped**。

## 当前交付物状态

| 类别 | 位置 | 状态 |
|---|---|---|
| 核心代码与测试 | `src/musicgen/`、`scripts/`、`configs/`、`tests/` | 118 passed, 1 skipped |
| 数据审计证据 | [course-project-guide/02_data/v5_pop909_audit/](../course-project-guide/02_data/README.md) | 已入库（POP909 清单 + VGM-92 延续性审计） |
| 训练与评测证据 | [course-project-guide/05_tuning/evidence/](../course-project-guide/05_tuning/evidence/README.md) | 11 个训练 run 日志/曲线 + 双切分完整 2×2 + Zero-shot + Keynorm + 810 次解码扫描 + 26 维报告 |
| 离线试听 Demo | [course-project-guide/04_implementation/demo/](../course-project-guide/04_implementation/demo/README.md) | 合成冒烟 WAV + 4 首真实 v5 A/B 速听 WAV + `scripts/audition_piece.py` |
| 云端实验包 | [deploy/README.md](../deploy/README.md) | `make_bundle.py --pop909` + `run_pop909.sh` + `run_t4_extra.sh` |
| 盲听收集后端 | [deploy/listening-results/README.md](../deploy/listening-results/README.md) · `scripts/ops/` | 方案 A 三轨 BWS 站点上线 + 华为云 OBS 匿名直传连通 |
