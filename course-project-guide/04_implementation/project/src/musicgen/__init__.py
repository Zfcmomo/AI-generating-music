"""musicgen —— 符号音乐（MIDI）生成的研究型工具箱。

模块分层（依赖方向自上而下，禁止反向 import）：

    config      ← 全局配置（dataclass + YAML）
    midi_io     ← 零依赖 SMF 读写
    events      ← 事件规范化（量化、踏板、去重、音符合并）
    tokenizer   ← 事件 ↔ token 序列（REMI / TSD）
    dataset     ← 按曲目切分、滑窗切片、collate
    model       ← decoder-only Transformer（可替换为 SSM）
    sampling    ← 采样策略与约束解码
    metrics     ← 客观指标（分布 / 结构 / 节奏 / 复调 / 重复）
    evaluate    ← 指标聚合、基线对比、bootstrap 置信区间
"""

__version__ = "2.0.0"
