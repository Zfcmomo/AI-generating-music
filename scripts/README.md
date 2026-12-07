# scripts 目录指南

本目录收录数据准备、训练、生成、评估、验收与运维脚本。执行时请在**仓库根目录**运行（例如 `python scripts/train.py --config configs/remi_small.yaml`），脚本内部按仓库根目录解析 `src/`、`configs/` 与 `runs/`。

## 1. 核心主流程（Core Pipeline）

从原始 MIDI 到训练、生成、评估与曲线的最小闭环。

| 脚本 | 作用 |
|---|---|
| `prepare_data.py` | 92 首 MIDI → 规范化 Piece → REMI/TSD token，落盘 `data/processed/` 并生成审计表。 |
| `prepare_maestro.py` | 把 MAESTRO v3.0.0 转成与本项目一致的 REMI 预训练数据，沿用官方 split。 |
| `train.py` | 训练入口，读取 YAML 配置，支持 `--override` 与 `--resume`。 |
| `generate.py` | 从 checkpoint 采样并写出 MIDI，支持 prompt / 无提示 / 解码参数对比。 |
| `evaluate.py` | 生成 → 25 个客观指标 → 与参考集和基线对比 → 报告。 |
| `plot_curves.py` | 把 `metrics.jsonl` 画成 train loss / val NLL / 学习率曲线；当 run 目录同时有 `config.json` 与 `run_summary.json` 时自动叠加顶部 **Epoch 双轴**（按 `train_windows / (batch_size × grad_accum)` 换算），缺失时回退纯 Step 轴。 |
| `make_presentation_figures.py` | 一键生成 5 张 300 DPI 汇报图（图 1–5，默认写入 `course-project-guide/05_tuning/figures/`）。默认读取已跟踪的 `evidence/v4_temp_sweep_summary.json` 复现图 3 右 panel；`--aug-clean-dir runs` 用 206 词表干净增广对照升级图 2 右 panel，`--v4-temp-json` 可指向本地完整扫描产物。 |
| `restore_checkpoints.py` | 校验并拼接 `assets/checkpoint_parts/` 的分片；可选从 Release URL 下载并按 `manifest.json` 校验。 |

## 2. v4 冻结对照与验收（Frozen v4 & Verification）

用于复现 v4 四组对照、检查产物正确性，并做接缝与运行间对比。

| 脚本 | 作用 |
|---|---|
| `generate_groups.py` | 按「条件 × 模型」生成整曲对照片段，并落盘可复现的 manifest。 |
| `verify_groups.py` | 对照片段的自动验收：先证明产物正确（prompt、接缝、长度等），再谈听感。 |
| `summarize_groups.py` | 把各生成组在同一试听窗口上的指标并排汇总，含真曲后续参照。 |
| `measure_seam.py` | 只度量接缝后两小节与接缝前两小节的衔接指标。 |
| `compare_runs.py` | 对比两份评估报告（带参考集），生成带 \|Δ\| 的对照表。 |
| `make_demo_midis.py` | 写出十段确定性的原创 MIDI fixture，供离线冒烟测试使用。 |
| `render_demo_wav.py` | 用项目内置 NumPy 渲染器把单个 MIDI 离线渲染为 WAV。 |

## 3. 乐句/动机原型与盲听工具（Prototypes & Listening Tests）

开发原型与人工听评工具；结果用于探索，不等同于冻结的 v4 结论。

| 脚本 | 作用 |
|---|---|
| `generate_phrase_pilot.py` | 生成独立的 4 小节乐句试点（分段解码 + 密度上限），不触碰 v4 与线上测验。 |
| `render_phrase_pilot.py` | 用加法合成与采样钢琴渲染同一批试点 MIDI，生成 A/B 页面。 |
| `inspect_melody_candidates.py` | 对三首已用 prompt 做离线诊断（启发式旋律候选），不加载模型。 |
| `make_listening_test.py` | 生成「真曲 vs 模型」「从零训练 vs 预训练」两组盲听 A/B 页面。 |
| `make_pair_test.py` | 生成成对偏好题：同一段完整前奏 + 同一时间轴上的两段续写。 |
| `collect_submissions.py` | 合并同学提交的 JSON 结果并做校验，输出汇总表。 |

## 4. 云端部署与运维辅助（Ops）

OBS 桶配置、提交收集、Pages 发布验收与分享打包，统一放在 `scripts/ops/`。

| 脚本 | 作用 |
|---|---|
| `ops/setup_obs.py` | 一次配好 OBS：建桶 → CORS → 只允许匿名写 `ab/` → 真实匿名 PUT 验收。 |
| `ops/fetch_submissions.py` | 批量抓取桶内提交文件；支持签名列桶或手工 key 清单。 |
| `ops/probe_anonymous.py` | 不带凭据探测 OBS 权限边界（越界写、删除、读、列桶、CORS）。 |
| `ops/github_pages_admin.py` | 仅用已有 Git 凭据管理音乐 AB 测试 Pages 站点。 |
| `ops/verify_pages_live.py` | 对照本地已发布文件，校验线上 Pages 的 HTML、映射与音频。 |
| `ops/pack_share.py` | 把一个试听页打包成可直接发给同学的 zip 或单文件 HTML。 |

## configs/ 说明

- `configs/*.yaml`：**训练与数据配方**（模型结构、优化器、数据路径、tokenizer 等），例如 `remi_small.yaml`、`tsd_small.yaml`、`remi_maestro_pretrain.yaml`，以及课程冒烟用的 `course_smoke.yaml`。`prepare_data.py`、`prepare_maestro.py`、`train.py` 读取这一类文件。
- `configs/*.json`：**解码与试点协议**（采样参数、动机提示、密度上限、试点清单等），例如 `phrase_pilot.json`、`motif_guidance.json`、`phrase_density_cap.json`。`generate_phrase_pilot.py` 等原型脚本读取这一类文件。

简言之：YAML 决定「怎么准备数据、怎么训练」，JSON 决定「怎么解码、怎么跑试点」。
