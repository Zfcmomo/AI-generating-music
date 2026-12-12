# scripts 目录速查表（v5-pop909）

本目录收录 `v5-pop909` 全部数据准备、训练、纯自由解码、多随机种子评测、可视化、盲听收集与运维脚本。所有命令均须在**仓库根目录**执行（例如 `python scripts/train.py --config configs/remi_ft_pop909.yaml`）。

## 1. 数据准备与核心训练（Data & Training）

| 脚本 | 作用 |
|---|---|
| `prepare_pop909.py` | 读取 POP909 原始 `{id}.mid` + `beat_midi.txt`，执行 CC64 延音展开、强拍对齐至 480 PPQ 与空小节压缩，输出 206 词表 `data/processed_pop909/` 与 `manifest.json`/`audit.csv`。 |
| `prepare_data.py` | 将 VGM-92 目标 MIDI 规范化并编码为 REMI/TSD 语料（`remi_small_test18.yaml` 输出 `64/10/18`，`remi_small.yaml` 输出 `74/9/9`）。 |
| `normalize_key_dataset.py` | 词元空间无损 C 大调 / A 小调调性归一化（Krumhansl-Schmuckler 调性估计 + 88 键安全移调，保持 206 词表与原切分完全不变）。 |
| `train.py` | 统一训练入口，支持 `--config`、`--init-from`（预训练迁移微调）、`--resume`（断点续训）与 `--override a.b=c` 点号覆盖。 |
| `plot_curves.py` | 从 `metrics.jsonl` 绘制 220 DPI train loss / val NLL / 学习率曲线；存在 `config.json` 与 `run_summary.json` 时自动叠加顶部 **Epoch 双轴**。 |
| `compare_runs.py` | 对比两份 `evaluate.py` 报告与参考集的逐项 `|Δ|` 贴近度，自动生成 Markdown 对照表。 |
| `restore_checkpoints.py` | 依据 [assets/checkpoint_parts/manifest.json](../assets/checkpoint_parts/manifest.json) 校验本地权重、拼装分片或从 `--release-url` 下载校验 4 份 v5 checkpoint。 |

## 2. 纯自由解码、多随机种子评测与演示（Decoding, Evaluation & Demo）

| 脚本 | 作用 |
|---|---|
| `generate.py` | 从指定 checkpoint 执行语法约束下的纯自由解码续写或无条件生成，支持自定义 `temperature`、`top_k`、`top_p`、`repetition_penalty`、`repetition_window`。 |
| `eval_multiseed.py` | **v5 核心评测入口**：执行多随机种子纯自由解码配对评测（完整小节切前奏、固定整数小节窗、逐曲均值防伪重复、精确符号/置换/Bootstrap 95% CI），并通过 `--audit-continuity` 输出 92 首原曲延续性诊断。 |
| `eval_keynorm_multiseed.py` | 零泄露调性归一化 5 种子自由解码评测：严格仅用 8s 前奏估计移调量、在 C/Am 空间续写后再逆移回原曲调性，与原始 `human_ref` 公平配对。 |
| `run_v5_decoding_sweep.py` | 5 种子冻结权重解码扫描：在 18 首独立测试曲 × 5 种子上成批评测全局温度 `T ∈ [0.8, 1.2]`、分类型控温（`struct_temperature`）与小节边界优雅收尾。 |
| `evaluate.py` | 单模型 26 维标准评测：含 `random` / `unigram` / `order-1 Markov` 三基线、集合级 JS 散度、Bootstrap CI 与 7 项失效告警检查。 |
| `make_presentation_figures.py` | 从已归档训练日志、评测产物与案例 MIDI 自动绘制汇报级配图。 |
| `audition_piece.py` | 一键四轨等响试听工具：针对 18 首独立测试曲任意曲目截取 8s 原曲前奏 + 12s 续写，输出 `origin / scratch / ft_pop909 / ft_keynorm` 真钢琴 WAV 与逐轨指标。 |
| `make_demo_midis.py` | 生成 10 首确定性程序合成 MIDI fixture，供纯 CPU 8 步冒烟测试使用。 |
| `render_demo_wav.py` | 调用内置纯 NumPy 五谐波加法合成器，将单个 MIDI 离线渲染为 WAV。 |

## 3. 盲听测试与提交收集（Listening Tests & Ops）

| 脚本 | 作用 |
|---|---|
| `make_listening_test.py` | 生成离线匿名 A/B 盲听页面（严格等长、同时间轴、共享增益、答完揭晓）。 |
| `collect_submissions.py` | 校验并汇总 A/B 盲听 JSON 记录，输出统计报告。 |
| `build_v5_bws_site.py` | **方案 A 三轨盲听构建器**：从 4 首等响真钢琴三轨音频生成零答案泄露的 Best–Worst + 图灵判断静态站点（接入 OBS 匿名直传，私钥仅落盘至 gitignored `secret/`）。 |
| `collect_bws_submissions.py` | 结合本地私钥汇总三轨盲听提交，自动计算 Best–Worst 得分、隐含两两胜率、精确符号检验 `p` 值与图灵迷惑率。 |
| `ops/setup_obs.py` | 配置华为云 OBS 匿名直传桶（建桶、CORS、仅允许匿名 `PUT ab/*` 并端到端验收）。 |
| `ops/probe_anonymous.py` | 无凭据探测 OBS 桶权限边界（越界写、删除、读、列桶均应 403）。 |
| `ops/fetch_submissions.py` | 从 OBS 批量拉取盲听提交 JSON。 |
| `ops/github_pages_admin.py` | 使用现有 Git 凭据发布与管理盲听测试静态站点。 |
| `ops/verify_pages_live.py` | 核对线上 GitHub Pages 与本地发布的 HTML、映射和音频一致性。 |
| `ops/pack_share.py` | 将盲听页面打包为便于分享的 zip 或单文件 HTML。 |

## 4. `configs/` 配置配方速查（共 7 份 YAML）

| 配置文件 | 定位与用途 |
|---|---|
| `configs/remi_pop909_pretrain.yaml` | POP909 909 首全事件监督预训练（206 词表，`mask_token_types: []`，`lr=3e-4`，4,000 步）。 |
| `configs/remi_ft_pop909.yaml` | POP909 → VGM-92 微调配方（`lr=1e-4`，`eval_every=25` 密验证，`patience=10`；可通过 `--override` 切换 `64/10/18` 与 `transpose_aug`）。 |
| `configs/remi_ft_pop909_t18.yaml` | 主线 `64/10/18` + `aug=±6` 专用微调配方（固定 `data/processed_v5_test18`、`out_dir=runs/ft_pop909_t18_aug6`），1 config = 1 主实验，无需 `--override`。 |
| `configs/remi_small_test18.yaml` | VGM-92 主切分 `64/10/18`（`data/processed_v5_test18`）从零训练基线配置。 |
| `configs/remi_small.yaml` | VGM-92 复核切分 `74/9/9`（`data/processed`）从零训练基线配置。 |
| `configs/tsd_small.yaml` | TSD 分词消融对照配置。 |
| `configs/course_smoke.yaml` | 10 首合成 MIDI、纯 CPU 8 步端到端冒烟验证配置。 |
