# 交付包验证记录

## 2026-12-11（`v5-pop909` 全量验证）

- **测试套件**：在仓库根目录执行 `python -m pytest -q`，全部 14 个测试模块实测 **118 passed, 1 skipped**（跳过项为可选 `tinysoundfont` 音频渲染测试 `test_piano_audio.py`）。
- **源域 POP909 预处理**：`scripts/prepare_pop909.py` 处理 909 首原始曲目，**0 失败**，5,252,677 token，206 词表与目标域逐 token 一致；1/16 网格命中率中位由 **2.08% 提升至 97.65%**，CC64 展开后截断极短音仅 **2.29%**。证据见 [pop909_manifest.json](../02_data/v5_pop909_audit/pop909_manifest.json)。
- **目标域 VGM-92 双切分**：`scripts/prepare_data.py` 无损生成 `data/processed_v5_test18`（`64/10/18`，293,166 token，206 词表，0 失败）与 `data/processed`（`74/9/9`，293,166 token，206 词表，0 失败）。
- **权重校验清单**：4 份 v5 checkpoint（`pop909_pretrain`、`ft_pop909_t18_aug6`、`ft_pop909_t18_aug0`、`scratch_t18_aug6`）字节数与完整 SHA-256 已登记于 [assets/checkpoint_parts/manifest.json](../../assets/checkpoint_parts/manifest.json)，支持 `python scripts/restore_checkpoints.py --verify-only` 逐份校验。
- **主线与复核证据归档**：8 个训练 run 的配置/日志/曲线与 `64/10/18`、`74/9/9` 双切分 5 种子自由解码评测报告、26 维标准报告及 4 首案例 MIDI 均已归档至 [05_tuning/evidence/](../05_tuning/evidence/README.md)；2 首共享增益 A/B 速听 WAV 已归档至 [demo/v5_samples/](demo/README.md)。

## 早期冒烟基准记录（合成数据链路）

- 在独立检出目录使用 Windows + Python 3.9 + PyTorch 2.0.1 环境完成一次纯 CPU 合成 MIDI（10 首，8/1/1）→ 预处理 → 8 步训练 → 生成 MIDI → 加法合成 WAV（9.12 秒），成品归档于 [demo/](demo/README.md)。
