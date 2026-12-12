# 离线演示与 v5 纯自由解码 A/B 速听（`demo/`）

本目录同时提供两类可直接离线播放的材料：**8 步合成冒烟演示**（验证代码与音频渲染链路）以及 **`v5_samples/` 真实 v5-pop909 模型纯自由解码 A/B 速听对比**。

## 1. 合成数据端到端冒烟演示

以下文件由仅训练 8 步的小模型基于 10 首程序合成 MIDI 生成，使用项目内置纯 NumPy 五谐波加法合成器渲染，长度约 9.1 秒，用于核对「数据 → 训练 → 推理 → 渲染」链路。**根目录的 `preview.mid` / `preview.wav` 是 [course_smoke.yaml](../../../configs/course_smoke.yaml) 的 8 步 CPU 冒烟测试输出，并非 v5-pop909 模型产物**；v5 真实模型音频见下一节 `v5_samples/`。

- [离线 WAV](preview.wav)
- [MIDI](preview.mid)
- [生成设置](generation.json)
- [八步训练记录](run_summary.json)

复现命令见 [04 实现指南](../README.md#2-干净环境最小端到端冒烟流程纯-cpu)（使用 [make_demo_midis.py](../../../scripts/make_demo_midis.py) 与 [course_smoke.yaml](../../../configs/course_smoke.yaml)）。

## 2. 真实 v5-pop909 纯自由解码 A/B 速听对比（`v5_samples/`）

`v5_samples/` 收录 **全部 4 首真实 `64/10/18` 测试集案例曲目**（2 首固定展演 + 2 首固定随机种子抽样）的纯自由解码 A/B 速听 WAV，以及完整 4 曲审计清单 [listening_manifest.json](v5_samples/listening_manifest.json)，供审阅者在不训练、不还原权重的情况下直接对比：

- **A 段**：`scratch_t18_aug6`（从零训练，VGM-92 `64/10/18`，`aug=±6`）
- **B 段**：`ft_pop909_t18_aug6`（POP909 全事件监督预训练 → VGM-92 `64/10/18` 微调，`lr=1e-4`，`aug=±6`）
- **声学公平性**：每条 A/B 对比音轨总长 **22.8 秒**，A 与 B 使用完全相同的完整小节前奏、同一解码种子 `1337`、同一采样超参（`T=1.0, top_k=40, top_p=0.95, rep_pen=1.05, win=64, constrained=True`）及**共享响度归一化峰值（`shared_peak`）**。

| 曲目 | 音频文件（均 1,005,524 B） | SHA-256 前 12 位 | 接缝时刻 | A（从零）`in_key` / `clash` | B（POP909 微调）`in_key` / `clash` | 听辨要点 |
|---|---|---|---:|---:|---:|---|
| `ff4-fight1`（战斗主题） | [01_ff4-fight1_AB速听对比_A从零_B微调.wav](v5_samples/01_ff4-fight1_AB速听对比_A从零_B微调.wav) | `ab5333aa66b6` | 7.06 s | 0.8225 / 0.0820 | **0.8444 / 0.0000** | 高密度战斗织体下，微调版同起音撞音降为 **0.0000**，和声显著更干净 |
| `ff8-lfp`（稀疏前奏突进） | [02_ff8-lfp_AB速听对比_A从零_B微调.wav](v5_samples/02_ff8-lfp_AB速听对比_A从零_B微调.wav) | `d3ccdc1e0417` | 8.00 s | 0.7183 / 0.0769 | **0.9085 / 0.0625** | 极稀疏前奏（1 音/小节）后纯自由解码自然展开，微调版调内率高达 **0.9085**（+0.190） |
| `FF3_Third_Phase_Final_(Piano)`（随机抽样） | [03_FF3_Third_Phase_Final_(Piano)_AB速听对比_A从零_B微调.wav](v5_samples/03_FF3_Third_Phase_Final_%28Piano%29_AB速听对比_A从零_B微调.wav) | `d7e83a4b77c2` | 9.68 s | 0.6860 / 0.1176 | **0.8390 / 0.0357** | 高密度曲目上微调版调内率 +0.153、撞音降至 0.0357；该曲也触发了尾部重复惩罚窗 `64 → 192` 治理 |
| `waltz_de_choco`（3/4 拍随机抽样） | [04_waltz_de_choco_AB速听对比_A从零_B微调.wav](v5_samples/04_waltz_de_choco_AB速听对比_A从零_B微调.wav) | `78bd614829d3` | 8.47 s | 0.8584 / 0.1000 | 0.7454 / **0.0000** | 微调版撞音归零；单种子调内率低于从零，提示需以跨 5 种子均值解读 |

完整 SHA-256（`Get-FileHash -Algorithm SHA256` 小写）：

```text
ab5333aa66b60e1f8b47f830d8c36151f440ea69f7d770188f2ef19230147c48  01_ff4-fight1_AB速听对比_A从零_B微调.wav
d3ccdc1e0417d99305d24f67e11dc818f6a2c7d7b146688dedee1ea672ffa9f8  02_ff8-lfp_AB速听对比_A从零_B微调.wav
d7e83a4b77c24b0c1acad9ce933ce240ce417c7b7d7d82bc23527a0710e9c5b7  03_FF3_Third_Phase_Final_(Piano)_AB速听对比_A从零_B微调.wav
78bd614829d3fc8100fd706e05278250d154f70f980e91f4ed1dddbc88c7fcb3  04_waltz_de_choco_AB速听对比_A从零_B微调.wav
```

### 4 首完整抽听审计清单（含 2 首随机抽样曲）

[listening_manifest.json](v5_samples/listening_manifest.json) 记录了全部 4 首曲目，其中 2 首按固定随机种子 `20261211` 抽取（对应 4 首曲目的 `scratch_t18_aug6` 与 `ft_pop909_t18_aug6` 完整 MIDI 均归档于 [05_tuning/evidence/v5_multiseed_test18/case_study/](../../05_tuning/evidence/v5_multiseed_test18/case_study/)）：

- `FF3_Third_Phase_Final_(Piano)`（接缝 9.68 s）：A `in_key=0.6860, clash=0.1176` vs B **`in_key=0.8390, clash=0.0357`**（该曲也触发了后续重复惩罚窗 `64 → 192` 的尾部滞留治理，见 [05 调优指南](../../05_tuning/README.md#52-尾部重复治理诊断ff3-惩罚窗-64--192)）。
- `waltz_de_choco`（接缝 8.47 s，3/4 拍对照）：A `in_key=0.8584, clash=0.1000` vs B `in_key=0.7454, clash=0.0000`（微调版撞音归零，而单个种子 1337 上调内率低于从零；跨 5 种子均值上微调版为 0.8554 vs 0.8307，直接印证了为何必须用多随机种子评测而非单种子结论）。

### 试听解释边界

- 以上音频为**纯自由解码**输出，未施加任何外部节奏模板；
- 4 段 WAV 仅作直观展演与单种子案例参考，完整 18 首 × 5 种子非参数配对检验结论请以 [05 调优指南](../../05_tuning/README.md) 与 [docs/RESULTS.md](../../../docs/RESULTS.md) 为准；
- 若需自行更换公开采样钢琴 SoundFont 渲染，请参考 [assets/soundfonts/README.md](../../../assets/soundfonts/README.md)。
