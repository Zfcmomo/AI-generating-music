# 交付包验证记录

- 2026-11-30，在独立的 GitHub 检出目录使用 Windows 和 Python 3.9 的 PyTorch 2.0.1 环境完成一次合成 MIDI → 预处理 → CPU 8 步训练 → MIDI → WAV。10 首输入，训练／验证／测试 8/1/1，生成一段 9.12 秒 WAV，成品见 [演示目录](demo/)。
- 模块测试结果为 70 通过、1 个可选采样音源模块跳过。随后用 Python 3.12 运行可选音源测试，3 项通过。
- 使用仓库原始 MIDI 重建目标数据。92 首、0 个处理失败、293,166 token、206 词表，划分 74/9/9；词表、分词配置和曲目划分与冻结证据相符。
- 使用随包两个 v4 权重，在 CPU 上各生成一份 `0fithos` 骨架续写。两侧各 1/1 产物检查通过，计划与实际节奏均一致 1/1。完整 36 个结果的既往验收见 [冻结验证记录](../05_tuning/evidence/frozen_v4/V4_ACCEPTANCE.md)。
- 本次短训练用于检查可运行性。正式课程训练结果来自 [归档运行记录](../05_tuning/evidence/runs/)。

## 2026-12-07（v4-clean 根目录合入后复核）

- 在仓库根目录执行 `pip install -e .` 可编辑安装成功，包版本为 `musicgen 0.4.0`；环境为 Python 3.9.13 / 3.12 + PyTorch 2.0.1+cu118。
- 完整测试套件结果为 **110 passed, 1 skipped**（跳过项为可选音频／SoundFont 模块）；安装音频依赖后用 Python 3.12 补跑 `test_piano_audio.py`，结果为 **3 passed**。
- `python scripts/restore_checkpoints.py --verify-only` 对 `ft_maestro` 与 `scratch_92` 两份权重均通过 SHA-256 校验。
- `python scripts/verify_groups.py` 对冻结 v4 四组结果通过 **9/9**，骨架配对的节奏一致性亦通过 **9/9**。
- `course-project-guide/05_tuning/evidence/runs/` 已纳入 Git 跟踪，归档运行配置与日志可直接访问。
