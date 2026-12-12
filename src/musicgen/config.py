"""配置：dataclass + YAML，支持命令行点号覆盖（``train.lr=1e-4``）。

配置分五块，边界清晰：
    data       语料路径、量化参数、按曲目划分比例、切片长度
    tokenizer  词表方案（remi / tsd）与各项开关
    model      结构超参（层数、宽度、dropout、位置编码）
    train      优化器、调度、AMP、早停
    sampling   生成策略；eval 评估规模
所有默认值都针对「92 首 MIDI + 2GB 显存」这一现实约束调过，见 docs/REFACTOR_PLAN.md。
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:  # PyYAML 在用户环境里已装；缺失时不阻塞，用 JSON 配置文件即可
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None  # type: ignore

__all__ = [
    "DataConfig",
    "TokenizerConfig",
    "ModelConfig",
    "TrainConfig",
    "SamplingConfig",
    "EvalConfig",
    "RunConfig",
    "Config",
    "load_config",
]


@dataclass
class DataConfig:
    midi_dir: str = "Classical Piano Midi Music/midi_songs"
    processed_dir: str = "data/processed"
    steps_per_beat: int = 4
    ppq: int = 480
    pitch_lo: int = 21
    pitch_hi: int = 108
    max_polyphony: int = 10
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    seq_len: int = 1024
    stride: int = 512
    min_piece_tokens: int = 64
    transpose_aug: int = 0  # >0 时训练集随机移调 ±N 半音（92 首语料防过拟合的主要手段）


@dataclass
class TokenizerConfig:
    name: str = "remi"
    use_velocity: bool = True
    use_tempo: bool = True
    use_timesig: bool = True
    max_positions: int = 32
    max_duration: int = 64
    max_shift: int = 64


@dataclass
class ModelConfig:
    arch: str = "transformer"
    n_layers: int = 6
    n_heads: int = 6
    d_model: int = 192
    d_ff: Optional[int] = None
    dropout: float = 0.1
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    bias: bool = False
    grad_checkpoint: bool = False
    # 仅 arch="ssm"（Mamba 消融）使用
    d_state: int = 16
    d_conv: int = 4


@dataclass
class TrainConfig:
    batch_size: int = 32
    grad_accum: int = 1
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 100
    max_steps: int = 3000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    eval_every: int = 200
    eval_batches: int = 40
    save_every: int = 500
    patience: int = 6
    num_workers: int = 0
    amp: bool = True
    compile: bool = False
    # 预训练时可屏蔽某些 token 类型的损失（例如 MAESTRO 的 Duration 是琴键时长，不是乐谱时值）
    mask_token_types: List[str] = field(default_factory=list)


@dataclass
class SamplingConfig:
    temperature: float = 1.0
    struct_temperature: Optional[float] = None
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.05
    repetition_window: int = 64
    max_new_tokens: int = 768
    constrained: bool = True
    seed: Optional[int] = None


@dataclass
class EvalConfig:
    n_samples: int = 24
    bootstrap: int = 1000
    n_gram: int = 4
    reference_split: str = "test"
    baselines: List[str] = field(default_factory=lambda: ["random", "unigram", "markov"])


@dataclass
class RunConfig:
    seed: int = 1337
    out_dir: str = "runs/remi_small"
    device: str = "auto"
    deterministic: bool = False
    notes: str = ""


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        sections = {}
        for key, klass in _SECTIONS.items():
            raw = data.get(key) or {}
            if not isinstance(raw, dict):
                raise TypeError(f"配置段 {key} 必须是映射")
            known = {f.name for f in dataclasses.fields(klass)}
            unknown = set(raw) - known
            if unknown:
                raise KeyError(f"配置段 {key} 有未知字段: {sorted(unknown)}")
            sections[key] = klass(**raw)
        unknown_top = set(data) - set(_SECTIONS)
        if unknown_top:
            raise KeyError(f"未知配置段: {sorted(unknown_top)}")
        return cls(**sections)


_SECTIONS = {
    "data": DataConfig,
    "tokenizer": TokenizerConfig,
    "model": ModelConfig,
    "train": TrainConfig,
    "sampling": SamplingConfig,
    "eval": EvalConfig,
    "run": RunConfig,
}


def _apply_override(cfg: Config, dotted: str, value: str) -> None:
    section, _, key = dotted.partition(".")
    if not key or section not in _SECTIONS:
        raise KeyError(f"非法覆盖项: {dotted}（应形如 train.lr=1e-4）")
    target = getattr(cfg, section)
    if not hasattr(target, key):
        raise KeyError(f"{section} 没有字段 {key}")
    current = getattr(target, key)
    if isinstance(current, bool):
        parsed: Any = value.lower() in {"1", "true", "yes", "on"}
    elif isinstance(current, int) and not isinstance(current, bool):
        parsed = int(value)
    elif isinstance(current, float):
        parsed = float(value)
    elif isinstance(current, list):
        parsed = [item for item in value.replace(" ", "").split(",") if item]
    elif current is None:
        if value.lower() in {"none", "null", ""}:
            parsed = None
        else:
            field_type = next(
                (str(f.type) for f in dataclasses.fields(target) if f.name == key), ""
            )
            if "float" in field_type:
                parsed = float(value)
            elif "int" in field_type:
                parsed = int(value)
            else:
                parsed = value
    else:
        parsed = value
    setattr(target, key, parsed)


def load_config(path: str | Path | None = None, overrides: Optional[List[str]] = None) -> Config:
    """读取 YAML/JSON 配置并应用 ``key.subkey=value`` 形式的覆盖。"""
    data: Dict[str, Any] = {}
    if path:
        text = Path(path).read_text(encoding="utf-8")
        if str(path).endswith((".yaml", ".yml")):
            if yaml is None:
                raise RuntimeError("需要 PyYAML 才能读取 YAML 配置")
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
    cfg = Config.from_dict(data)
    for item in overrides or []:
        if "=" not in item:
            raise KeyError(f"覆盖项缺少 '=': {item}")
        key, _, value = item.partition("=")
        _apply_override(cfg, key.strip(), value.strip())
    return cfg
