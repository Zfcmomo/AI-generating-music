# 项目状态

> 更新：2026-12-09 · v4-clean 交付整理完成，**110 passed, 1 skipped**（含音频依赖补跑 `3 passed`）；
> 已归档 5 张 300 DPI 汇报图、206 词表干净移调增广对照、v4 5 点温度扫描与 2026-12-07 修复复验轻量证据。

## 提交后端（2026-11-17）

Cloudflare Worker 在境内提交不了，已换成**华为云 OBS 直传**，控制台配置完成并实测：

| 检查 | 结果 |
|---|---|
| 匿名 `PUT https://<your-obs-bucket>.obs.cn-north-4.myhuaweicloud.com/ab/...` | 200 |
| 越界写（桶根 / 相邻前缀）与匿名删除 | 403 |
| 匿名读账号上传的对象、匿名列桶 | 403 |
| CORS 预检 + `Access-Control-Allow-Origin` | 200 / 回显 |
| 从 `https://zfcmomo.github.io` 页面真实 `fetch PUT` | 200（端到端） |

计费按量，10 人 × 30KB 合计 < ¥0.001（单价与券以控制台为准）。
细节、权限矩阵与两个踩坑见本地笔记 `reports/share/OBS_SETUP_STATUS.md`（未入库）。

## 现在是什么状态

- **代码**：`src/musicgen/` + `scripts/` + `configs/` + `tests/`（**110 passed, 1 skipped**，跳过项为可选音频/SoundFont 模块，Python 3.12 音频环境补跑 `3 passed`）。
- **数据**：`data/processed/`（REMI，92 首，293,166 token，词表 206），`data/processed_maestro/`（1,276 首，24.7M token）。
- **实验**：从零训练 / MAESTRO 预训练+微调，见 [RESULTS.md](RESULTS.md) §2、§7。
- **当前主线**：**节奏骨架条件下的可控续写** —— 把时间轴从模型手里拿走，只让它采样音高与力度。
- **权重**：`ft_maestro` / `scratch_92` 已从云端取回本地（各 31 MB），**以后所有推理都在本地跑，不再需要开实例**。
- **云端**：可以停掉实例了；之后的实验不再依赖它。

## 这一轮改了什么（审计后）

上一轮「骨架」的产物经逐文件核查后**结论不成立**，已撤回并重做：

| 撤回 | 原因 |
|---|---|
| 「接缝只跳变 1.06 倍」 | 那是整段均值之比，逐曲看有 2× 和反向的例子 |
| 「骨架严格按计划」 | 18 段里 0 段符合计划：音高槽能采到 Bar、强制 token 不过语法检查、计划缺起始 Bar |
| 「25 分钟 / ¥6」 | 无法用本地文件时间证明实例开机时长，成本看云账单 |
| 「自由 vs 骨架是同一解码器」 | 自由组用了旧产物，未随状态机更新重跑 |

代码侧修复 11 项（见 RESULTS §9.2），新增 12 个测试；新增四个脚本：

- `scripts/generate_groups.py` —— 按「模型 × 条件」生成，并把采样参数、checkpoint 哈希、
  代码哈希、prompt 切分、计划、耗时全部写进 `manifest.json`；
- `scripts/verify_groups.py` —— 自动验收：节奏逐事件等于计划、无重复事件、覆盖窗口、
  两个模型节奏完全一致；
- `scripts/measure_seam.py` —— 逐曲接缝指标（附「自然比」参照）；
- `scripts/make_pair_test.py` —— 中性偏好页，同一时间轴渲染、等长、答完才揭晓。

## 与最初计划的差异（都已记录在文档里）

| 计划 | 实际 |
|---|---|
| 1500 步训练 | **400 步就到 best**，之后过拟合；早停生效（RESULTS §2.1） |
| 只做 REMI | 额外做了 TSD 消融，并发现/修复了「状态机误用」的 bug（RESULTS §2.3） |
| 原始计划里没有增广 | 加了移调增广（`data.transpose_aug`），val NLL 1.525 → 1.404（RESULTS §2.2） |
| 计划用 2 小时 / ¥29 | 实际约 40 分钟 / ¥10（T4 实测 200k token/s，比预估快 20 倍） |
| 「让模型学会节奏」 | 改成**解码期控制节奏**：那是确定性的、可验证的，比让 2.7M 参数学更靠谱 |

## 下一步建议

1. **听** `reports/ab_v2/`：先听 2–3 个接缝（自由 vs 骨架），确认没有技术性缺陷；
   再做另外两组（固定节奏下的两模型、自由条件下的两模型），得到方向性偏好。
2. **然后才考虑**改方法：骨架的重复感（给节奏型加轻微扰动）、密度只跟随不发展
   （让骨架逐段加密/放宽）、旋律层约束（音域/调性/动机回现）。
3. 长期：扩语料（ASAP / 更多游戏钢琴）、n=9 太小、需要多 seed。

## 已有结论（v4，见 RESULTS §11）

- 节奏与音高/力度可以分开控制：骨架把接缝比钉在 1.000，代价是密度只能跟随前奏
  （10.6 vs 参考 12.1 音/小节）。
- 预训练的收益在**音高**：同一节奏下小二度/大七度同击 0.012（预训练）vs 0.057（从零），
  逐曲 6 胜 0 负 3 平，双侧 p=0.031（n=6，描述性）。
- **本次预训练与微调设置未消除自由续写的接缝问题**：修好时间轴后，两个模型都超调
  1.5–1.6 倍（真曲自然波动 1.2 倍）。上一版「预训练接缝更稳」是时间轴 bug 造成的假象。
  可检验的解释：MAESTRO 的 `Bar` 是「2 秒一块」（RESULTS §7.1），与目标语料的小节语义不同；
  换语义正确的语料预训练能否改善，本项目未做该对照。
- 已知失败案例（保留）：`ff8-lfp` 骨架近乎空白，自由续写跳到 8 倍密度。

## 206 词表单因素移调增广对照（2026-12-07，ModelArts T4）

- **目的**：把图 2(b) 从历史 238 词表探索对照升级为同一份 206 词表 REMI 数据、只改 `data.transpose_aug` 的干净单因素对照。
- **设置**：`configs/remi_small.yaml`，seed=1337，max_steps=800，eval_every=100，patience=20，batch=16；唯一变量 `transpose_aug` = 0 / 6。
- **结果**：无增广 best_val_nll **1.5165** @ step 400（15.3 ep）；±6 半音增广 **1.4009** @ step 700（26.8 ep，同第 400 步 1.4981 vs 1.5165）。
- **校验**：两个 `config.json` 逐字段比对，68 个字段中仅 `data.transpose_aug` 与 `run.out_dir` 不同 → 对照干净。
- **产物**：轻量日志与曲线已归档至 `course-project-guide/05_tuning/evidence/runs/course_aug0` 与 `course_aug6`；本地原始包 `deploy/aug_ablation_results_20261207_200520.tar.gz`（未入库）。
- **复现**：`bash deploy/run_aug_ablation.sh`；重画全部 5 张汇报图只需 `python scripts/make_presentation_figures.py`（自动读取已归档日志）。

## 2026-12-07 修复后复验与交付整理（v4-clean）

- **修复后四组复验（seed 1337，MX450）**：`verify_groups.py` 四组 **9/9 全通过**且双骨架计划/实际节奏 **9/9 一致**（起音密度仍精确为 **10.603 音/小节**）；同起音不协和率方向不变但差距收窄为 **0.038（`ft/skeleton`）vs 0.049（`scratch/skeleton`）**，逐曲 **4 胜 1 负 4 平**，精确双侧符号检验 **`p = 0.375`**（不再统计显著）。轻量证据已归档至 `course-project-guide/05_tuning/evidence/recheck_20261207/`。
- **v4 5 点温度扫描与 5 张汇报图**：已归档至 `course-project-guide/05_tuning/evidence/v4_temp_sweep_summary.json` 与 `course-project-guide/05_tuning/figures/`，支持新克隆零依赖一键重绘。