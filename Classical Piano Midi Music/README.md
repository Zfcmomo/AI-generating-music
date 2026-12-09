# 目标域钢琴 MIDI 语料（92 首 VGM Piano）

> **目录命名说明**：本目录沿用上游公开数据集 [Skuldur/Classical-Piano-Composer](https://github.com/Skuldur/Classical-Piano-Composer/tree/15724e2600ff0a1d53afcdfb0565a095c74cf369/midi_songs) 的历史名称 `Classical Piano Midi Music/midi_songs/`，以保证 [configs/remi_small.yaml](../configs/remi_small.yaml)、冻结清单与复现脚本开箱即用。
>
> **实际内容并非古典钢琴录音**，而是 **92 首 JRPG / 视频游戏钢琴改编（VGM Piano）**，包含《最终幻想》《王国之心》《塞尔达》《宝可梦》等作品。配合古典钢琴演奏数据集 MAESTRO v3.0.0，本项目实际检验的是 **古典钢琴 → VGM 钢琴的跨域迁移（classical-to-VGM cross-domain transfer）**。

- **处理入口**：在仓库根目录运行 `python scripts/prepare_data.py --config configs/remi_small.yaml`
- **完整数据卡、切分哈希与边界说明**：见 [course-project-guide/02_data/README.md](../course-project-guide/02_data/README.md)
- **许可声明**：`midi_songs/` 内 92 首 MIDI 仅用于学术课程与非商业研究，底层音乐作品版权归各自权利人，不随仓库 MIT 协议授权。
