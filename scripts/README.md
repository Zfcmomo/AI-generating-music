# scripts 目录速查表（v5-pop909）

本目录收录 `v5-pop909` 全部数据准备、训练、纯自由解码、多随机种子评测、可视化、盲听收集与运维脚本。所有命令均须在**仓库根目录**执行（例如 `python scripts/train.py --config configs/remi_ft_pop909_t18.yaml`）。

> **主线 vs 拓展消融 vs 历史留档说明**：
> - **主线交付（推荐）**：以 `ft_pop909_t18_aug6` 为对外主交付模型（推荐推理：`T=0.9` + 优雅小节收尾），评测走 `eval_multiseed.py`，盲听走方案 A 三轨 BWS（`build_v5_bws_site.py` + `collect_bws_submissions.py`）。
> - **拓展消融**：`normalize_key_dataset.py`、`eval_keynorm_multiseed.py`、`run_v5_decoding_sweep.py` 用于 Stage 1–3 深度诊断与机理验证，非主交付必跑步骤。
> - **历史留档**：`make_listening_test.py`、`collect_submissions.py`、`compare_runs.py` 保留用于兼容早期的成对 A/B 流程与单报告对比，当前新盲听请直接走方案 A BWS 管线。

## 1. 数据准备与核心训练（Data & Training）

| 脚本 | 定位 | 作用 |
|---|---|---|
| `prepare_pop909.py` | **主线** | 读取 POP909 原始 `{id}.mid` + `beat_midi.txt`，执行 CC64 延音展开、强拍对齐至 480 PPQ 与空小节压缩，输出 206 词表 `data/processed_pop909/` 与 `manifest.json`/`audit.csv`。 |
| `prepare_data.py` | **主线** | 将 VGM-92 目标 MIDI 规范化并编码为 REMI/TSD 语料（`remi_small_test18.yaml` 输出 `64/10/18`，`remi_small.yaml` 输出 `74/9/9`）。 |
| `train.py` | **主线** | 统一训练入口，支持 `--config`、`--init-from`（预训练迁移微调）、`--resume`（断点续训）与 `--override a.b=c` 点号覆盖。 |
| `plot_curves.py` | **主线** | 从 `metrics.jsonl` 绘制 220 DPI train loss / val NLL / 学习率曲线；存在 `config.json` 与 `run_summary.json` 时自动叠加顶部 **Epoch 双轴**。 |
| `restore_checkpoints.py` | **主线** | 依据 [assets/checkpoint_parts/manifest.json](../assets/checkpoint_parts/manifest.json) 校验本地权重、拼装分片或从 `--release-url` 下载校验 4 份核心主线 v5 checkpoint。 |
| `normalize_key_dataset.py` | 拓展消融 | 词元空间无损 C 大调 / A 小调调性归一化（Krumhansl-Schmuckler 调性估计 + 88 键安全移调，保持 206 词表与原切分完全不变）。 |
| `compare_runs.py` | 历史留档 | 对比两份 `evaluate.py` 的 `report.json` 与参考集的逐项 `|Δ|` 贴近度，自动生成 Markdown 对照表。 |

## 2. 纯自由解码、多随机种子评测与演示（Decoding, Evaluation & Demo）

| 脚本 | 定位 | 作用 |
|---|---|---|
| `generate.py` | **主线** | 从指定 checkpoint 执行语法约束下的纯自由解码续写或无条件生成，支持 `temperature`、`struct_temperature`、`stop_at_bar_after`、`top_k`、`top_p`、`repetition_penalty`、`repetition_window`。 |
| `eval_multiseed.py` | **主线** | **v5 核心评测入口**：执行多随机种子纯自由解码配对评测（完整小节切前奏、固定整数小节窗、逐曲均值防伪重复、精确符号/置换/Bootstrap 95% CI），并通过 `--audit-continuity` 输出 92 首原曲延续性诊断。 |
| `evaluate.py` | **主线** | 单模型 26 维标准评测：含 `random` / `unigram` / `order-1 Markov` 三基线、集合级 JS 散度、Bootstrap CI 与 7 项失效告警检查。 |
| `make_presentation_figures.py` | **主线** | 从已归档训练日志、评测产物与案例 MIDI 自动绘制汇报级 300 DPI 配图（`fig1`–`fig5`）。 |
| `audition_piece.py` | **主线** | 一键四轨等响试听工具：针对 18 首独立测试曲任意曲目截取 8s 原曲前奏 + 12s 续写，输出 `origin / scratch / ft_pop909 / ft_keynorm` 真钢琴 WAV 与逐轨指标。 |
| `eval_keynorm_multiseed.py` | 拓展消融 | 零泄露调性归一化 5 种子自由解码评测：严格仅用 8s 前奏估计移调量、在 C/Am 空间续写后再逆移回原曲调性，与原始 `human_ref` 公平配对。 |
| `run_v5_decoding_sweep.py` | 拓展消融 | 5 种子冻结权重解码扫描：在 18 首独立测试曲 × 5 种子上成批评测全局温度 `T ∈ [0.8, 1.2]`、分类型控温（`struct_temperature`）与小节边界优雅收尾。 |
| `make_demo_midis.py` | 冒烟辅助 | 生成 10 首确定性程序合成 MIDI fixture，供纯 CPU 8 步冒烟测试使用。 |
| `render_demo_wav.py` | 冒烟辅助 | 调用内置纯 NumPy 五谐波加法合成器，将单个 MIDI 离线渲染为 WAV。 |

## 3. 盲听测试与提交收集（Listening Tests & Ops）

| 脚本 | 定位 | 作用 |
|---|---|---|
| `build_v5_bws_site.py` | **主线（方案 A）** | **当前盲听主入口**：从 4 首等响真钢琴三轨音频生成零答案泄露的 Best–Worst + 图灵判断静态站点（密码学随机打乱 + 静音盐防哈希碰撞，接入 OBS 匿名直传，私钥仅落盘至 gitignored `secret/`）。 |
| `collect_bws_submissions.py` | **主线（方案 A）** | 结合本地私钥汇总三轨盲听提交，自动执行双射校验并计算 Best–Worst 得分、听者级独立符号检验 `p` 值、隐含两两胜率与图灵迷惑率。 |
| `ops/fetch_submissions.py` | **主线运维** | 从华为云 OBS 批量拉取盲听提交 JSON（如 `--prefix ab/v5-bws-63e9eb0b/`）。 |
| `ops/setup_obs.py` | 运维辅助 | 配置华为云 OBS 匿名直传桶（建桶、CORS、仅允许匿名 `PUT ab/*` 并端到端验收）。 |
| `ops/probe_anonymous.py` | 运维辅助 | 无凭据探测 OBS 桶权限边界（越界写、删除、读、列桶均应 403）。 |
| `ops/github_pages_admin.py` | 运维辅助 | 使用现有 Git 凭据发布与管理盲听测试静态站点。 |
| `ops/verify_pages_live.py` | 运维辅助 | 核对线上 GitHub Pages 与本地发布的 HTML、映射和音频一致性。 |
| `ops/pack_share.py` | 运维辅助 | 将盲听页面打包为便于分享的 zip 或单文件 HTML。 |
| `make_listening_test.py` | 历史留档 | 旧版成对 A/B 离线盲听页生成器（现由方案 A 三轨 BWS 替代，仅留档兼容）。 |
| `collect_submissions.py` | 历史留档 | 旧版成对 A/B 提交汇总脚本（现由 `collect_bws_submissions.py` 替代）。 |

## 4. `configs/` 配置配方速查（共 10 份 YAML）

| 配置文件 | 定位 | 对应 run 与用途 |
|---|---|---|
| `configs/remi_pop909_pretrain.yaml` | **主线** | `runs/pop909_pretrain`：POP909 909 首全事件监督预训练（206 词表，`mask_token_types: []`，`lr=3e-4`，4,000 步）。 |
| `configs/remi_ft_pop909_t18.yaml` | **主线交付** | `runs/ft_pop909_t18_aug6`：主线 `64/10/18` + `aug=±6` 专用微调配方（1 config = 1 主实验，对外默认交付模型）。 |
| `configs/remi_small_test18.yaml` | **主线** | `runs/scratch_t18_aug6`（加 `transpose_aug=6`）：VGM-92 主切分 `64/10/18`（`data/processed_v5_test18`）从零训练基线配置。 |
| `configs/remi_ft_pop909.yaml` | 复核切分 | `runs/ft_pop909_lr1e4_aug0`：复核切分 `74/9/9` 微调配方（`lr=1e-4`，`eval_every=25`，`patience=10`）。 |
| `configs/remi_small.yaml` | 复核切分 | `runs/scratch_92_v5_aug0`：VGM-92 复核切分 `74/9/9`（`data/processed`）从零训练基线配置。 |
| `configs/remi_scratch_t18_aug0.yaml` | 拓展消融（Stage 1） | `runs/scratch_t18_aug0`：`64/10/18` 无移调（`aug=0`）从零训练独立配方，补齐主切分完整 2×2。 |
| `configs/remi_pop909_pretrain_keynorm.yaml` | 拓展消融（Stage 2） | `runs/pop909_pretrain_keynorm`：POP909 C/Am 无损调性归一化全事件监督预训练（4,000 步）。 |
| `configs/remi_ft_pop909_t18_keynorm.yaml` | 拓展消融（Stage 2） | `runs/ft_pop909_t18_keynorm`：POP909 Key-Norm → VGM-92 `64/10/18` Key-Norm 微调（`aug=0`）。 |
| `configs/tsd_small.yaml` | 分词消融 | TSD 事件流分词对照配置。 |
| `configs/course_smoke.yaml` | 冒烟测试 | 10 首合成 MIDI、纯 CPU 8 步端到端冒烟验证配置。 |
