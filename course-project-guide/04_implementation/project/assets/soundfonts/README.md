# 原型用采样钢琴

- 文件：`florestan-subset.sf2`，531,786 bytes。
- 来源：https://raw.githubusercontent.com/schellingb/TinySoundFont/master/examples/florestan-subset.sf2
- 文件内 RIFF INFO 的 `ICOP` 为 `Public Domain`；`ICMT` 标注 Florestan 来源。
- 2026-11-30 下载。精确 SHA-256 见每轮 `listening/audit.json`，请随实验包保留该文件。
- 实测钢琴预置为 **bank 0 / preset 2, Piano**，不是 preset 0；其他预置未用于对照。
- 这是轻量采样钢琴，是否优于旧音源需同 MIDI 听评；不称为高保真音乐会钢琴。
- 渲染器为 `tinysoundfont==0.3.7`（MIT），调用离线合成，不打开声卡。
- 当前训练环境 Python 3.9 不兼容该包的 Python 包装层；渲染用已安装的 Python 3.12，模型推理仍用 Python 3.9。

```powershell
py -3.12 -m pip install tinysoundfont==0.3.7 numpy
py -3.12 scripts/render_phrase_pilot.py
```
