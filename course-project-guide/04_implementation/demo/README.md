# 合成数据端到端演示

这里的 MIDI 由只训练八步的小模型基于合成钢琴前奏生成，WAV 为项目默认加法音源，用于核对处理、训练、推理和渲染路径。长度约 9.1 秒。

- [离线 WAV](preview.wav)
- [MIDI](preview.mid)
- [生成设置](generation.json)
- [八步训练记录](run_summary.json)

使用 [合成 MIDI 生成脚本](../project/scripts/make_demo_midis.py) 和 [短训练配置](../project/configs/course_smoke.yaml)，从 [复现与验收](../README.md) 第二节重新生成。课堂讨论真实课程模型与音色请另看 [实验记录](../../05_tuning/README.md)。
