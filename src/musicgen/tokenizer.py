"""事件 ↔ token 序列。两种方案，共用词表与解码器的语法约束信息。

``remi`` —— 参考 REMI (Huang & Yang, 2020) 的思路：显式建模小节与小节内位置，
            一个 onset 位置只出现一次 ``Position``，其后的 ``Pitch/Velocity/Duration``
            描述该位置上的所有音（和弦 = 同位置多个 Pitch）。
            结构性最强，适合小数据：小节线让模型容易学到「乐句 = 若干小节」。

``tsd``  —— 退化成纯事件流：``Shift, Pitch, Duration, Velocity``，没有小节与拍位。
            保留它作为消融对照，用来验证「REMI 的节拍结构是否真的带来了收益」。

两者都只依赖 ``Piece``，不依赖第三方库；tokens 是字符串，词表可离线保存、可人工检查。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .events import (
    CANONICAL_PPQ,
    DEFAULT_STEPS_PER_BEAT,
    MAX_DURATION_STEPS,
    grid_ticks,
    steps_per_bar,
)
from .midi_io import Note, Piece, TempoChange, TimeSignature

__all__ = [
    "PAD",
    "BOS",
    "EOS",
    "UNK",
    "SPECIALS",
    "Vocab",
    "REMITokenizer",
    "TSDTokenizer",
    "build_tokenizer",
    "TOKENIZER_REGISTRY",
]

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = (PAD, BOS, EOS, UNK)

VELOCITY_BINS = 8
TEMPO_LO, TEMPO_HI, TEMPO_BINS = 40.0, 240.0, 32
MAX_POSITIONS = 32
MAX_SHIFT = 64
DEFAULT_SIGNATURES = [(4, 4), (3, 4), (2, 4), (6, 8), (12, 8), (5, 4), (2, 2), (7, 8), (9, 8)]
MAX_DECODE_BARS = 512


# ---------------------------------------------------------------------------
# 词表
# ---------------------------------------------------------------------------
@dataclass
class Vocab:
    """token 字符串 ↔ 整数 id，附带每个 token 的语义类型。

    ``token_types`` 让采样器可以做语法约束（例如 ``Pitch`` 之后必须接 ``Duration``），
    也让指标代码能直接从 token 流里读出音高/时值分布，不必先解码成 MIDI。
    """

    tokens: List[str] = field(default_factory=list)
    token_types: List[str] = field(default_factory=list)
    meta: Dict[str, object] = field(default_factory=dict)
    _index: Dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.tokens:
            self.tokens = list(SPECIALS)
            self.token_types = ["special"] * len(SPECIALS)
        if len(self.tokens) != len(self.token_types):
            raise ValueError("tokens 与 token_types 长度不一致")
        self.rebuild_index()

    def rebuild_index(self) -> None:
        self._index = {token: i for i, token in enumerate(self.tokens)}

    # -- 查询 ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def size(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return self._index[PAD]

    @property
    def bos_id(self) -> int:
        return self._index[BOS]

    @property
    def eos_id(self) -> int:
        return self._index[EOS]

    def id(self, token: str) -> int:
        return self._index.get(token, self._index[UNK])

    def token(self, idx: int) -> str:
        if 0 <= idx < len(self.tokens):
            return self.tokens[idx]
        return UNK

    def ids_of_type(self, token_type: str) -> List[int]:
        return [i for i, t in enumerate(self.token_types) if t == token_type]

    def add(self, token: str, token_type: str) -> int:
        if token in self._index:
            return self._index[token]
        self.tokens.append(token)
        self.token_types.append(token_type)
        self._index[token] = len(self.tokens) - 1
        return self._index[token]

    # -- 持久化 -------------------------------------------------------
    def to_dict(self) -> Dict:
        return {"tokens": self.tokens, "token_types": self.token_types, "meta": self.meta}

    @classmethod
    def from_dict(cls, data: Dict) -> "Vocab":
        return cls(
            tokens=list(data["tokens"]),
            token_types=list(data["token_types"]),
            meta=dict(data.get("meta", {})),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _velocity_to_bin(velocity: int, bins: int = VELOCITY_BINS) -> int:
    v = min(127, max(1, int(velocity)))
    idx = int((v - 1) * bins / 127)
    return min(bins - 1, idx)


def _bin_to_velocity(idx: int, bins: int = VELOCITY_BINS) -> int:
    lo = 1 + 127 * idx / bins
    hi = 1 + 127 * (idx + 1) / bins
    return int(round((lo + hi) / 2))


def _bpm_to_bin(bpm: float, bins: int = TEMPO_BINS) -> int:
    import math

    bpm = min(TEMPO_HI, max(TEMPO_LO, float(bpm)))
    frac = (math.log(bpm) - math.log(TEMPO_LO)) / (math.log(TEMPO_HI) - math.log(TEMPO_LO))
    return min(bins - 1, max(0, int(frac * bins)))


def _bin_to_bpm(idx: int, bins: int = TEMPO_BINS) -> float:
    import math

    frac = (idx + 0.5) / bins
    return round(math.exp(math.log(TEMPO_LO) + frac * (math.log(TEMPO_HI) - math.log(TEMPO_LO))), 1)


def _group_by_onset(notes: Sequence[Note]) -> List[Tuple[int, List[Note]]]:
    grouped: Dict[int, List[Note]] = {}
    for note in notes:
        grouped.setdefault(note.start, []).append(note)
    return [(onset, sorted(grouped[onset], key=lambda n: n.pitch)) for onset in sorted(grouped)]


# ---------------------------------------------------------------------------
# REMI
# ---------------------------------------------------------------------------
class REMITokenizer:
    """小节/拍位显式建模的 tokenizer。"""

    name = "remi"

    def __init__(
        self,
        *,
        steps_per_beat: int = DEFAULT_STEPS_PER_BEAT,
        ppq: int = CANONICAL_PPQ,
        use_velocity: bool = True,
        use_tempo: bool = True,
        use_timesig: bool = True,
        max_positions: int = MAX_POSITIONS,
        max_duration: int = MAX_DURATION_STEPS,
        velocity_bins: int = VELOCITY_BINS,
        signatures: Optional[Sequence[Tuple[int, int]]] = None,
        pitch_lo: int = 21,
        pitch_hi: int = 108,
        vocab: Optional[Vocab] = None,
    ) -> None:
        self.steps_per_beat = steps_per_beat
        self.ppq = ppq
        self.use_velocity = use_velocity
        self.use_tempo = use_tempo
        self.use_timesig = use_timesig
        self.max_positions = max_positions
        self.max_duration = max_duration
        self.velocity_bins = velocity_bins
        self.pitch_lo, self.pitch_hi = pitch_lo, pitch_hi
        self.signatures = [tuple(s) for s in (signatures or DEFAULT_SIGNATURES)]
        self.meta = {
            "steps_per_beat": steps_per_beat,
            "ppq": ppq,
            "use_velocity": use_velocity,
            "use_tempo": use_tempo,
            "use_timesig": use_timesig,
            "max_positions": max_positions,
            "max_duration": max_duration,
            "velocity_bins": velocity_bins,
            "pitch_lo": pitch_lo,
            "pitch_hi": pitch_hi,
            "signatures": [list(s) for s in self.signatures],
        }
        self.vocab = vocab or self.build_vocab()

    # -- 词表 ---------------------------------------------------------
    def build_vocab(self) -> Vocab:
        vocab = Vocab()
        vocab.add("Bar", "bar")
        for pos in range(self.max_positions):
            vocab.add(f"Pos_{pos}", "position")
        for pitch in range(self.pitch_lo, self.pitch_hi + 1):
            vocab.add(f"Pitch_{pitch}", "pitch")
        for dur in range(1, self.max_duration + 1):
            vocab.add(f"Dur_{dur}", "duration")
        if self.use_velocity:
            for idx in range(self.velocity_bins):
                vocab.add(f"Vel_{idx}", "velocity")
        if self.use_tempo:
            for idx in range(TEMPO_BINS):
                vocab.add(f"Tempo_{idx}", "tempo")
        if self.use_timesig:
            for num, den in self.signatures:
                vocab.add(f"TimeSig_{num}_{den}", "timesig")
        vocab.meta = dict(self.meta)
        return vocab

    # -- 编码 ---------------------------------------------------------
    def encode(self, piece: Piece, *, add_special: bool = True) -> List[int]:
        if piece.ppq != self.ppq:
            raise ValueError(f"piece.ppq={piece.ppq} 与 tokenizer.ppq={self.ppq} 不一致，请先 normalize")
        v = self.vocab
        step = grid_ticks(self.ppq, self.steps_per_beat)
        sig = piece.time_signatures[0]
        bar_steps = steps_per_bar(sig, self.steps_per_beat)

        tokens: List[int] = []
        if add_special:
            tokens.append(v.bos_id)
        if self.use_tempo:
            bpm = 60_000_000.0 / piece.tempos[0].us_per_quarter
            tokens.append(v.id(f"Tempo_{_bpm_to_bin(bpm)}"))
        if self.use_timesig:
            key = f"TimeSig_{sig.numerator}_{sig.denominator}"
            if key in v._index:
                tokens.append(v.id(key))

        current_bar = 0
        for onset, group in _group_by_onset(piece.notes):
            onset_steps = onset // step
            bar = onset_steps // bar_steps
            pos = onset_steps % bar_steps
            if pos >= self.max_positions:  # 极少数小节过长：压到最后一格，避免溢出词表
                pos = self.max_positions - 1
            if bar > current_bar:
                emitted = 0
                while current_bar < bar and emitted < MAX_DECODE_BARS:
                    tokens.append(v.id("Bar"))
                    current_bar += 1
                    emitted += 1
            tokens.append(v.id(f"Pos_{pos}"))
            for note in group:
                tokens.append(v.id(f"Pitch_{min(self.pitch_hi, max(self.pitch_lo, note.pitch))}"))
                if self.use_velocity:
                    tokens.append(v.id(f"Vel_{_velocity_to_bin(note.velocity, self.velocity_bins)}"))
                dur_steps = max(1, min(self.max_duration, note.duration // step))
                tokens.append(v.id(f"Dur_{dur_steps}"))
        if add_special:
            tokens.append(v.eos_id)
        return tokens

    # -- 解码 ---------------------------------------------------------
    def decode(
        self,
        tokens: Iterable[int],
        *,
        name: str = "generated",
        default_bpm: float = 120.0,
        time_signature: Optional[Tuple[int, int]] = None,
        start_bar: int = 0,
    ) -> Piece:
        """解码。

        ``time_signature``/``default_bpm`` 用于**片段解码**：截取的续写片段里没有开头的
        ``TimeSig`` token，如果不显式传进来，2/4、12/8 的曲子会被当成 4/4，
        小节长度（8 格 vs 16 格）和所有按小节统计的指标都会错。

        ``start_bar`` 用于**续写片段对位**：续写的第一个 token 是 ``Bar``，意思是
        「进入 prompt 之后的那一小节」。若 prompt 有 K 个完整小节，传
        ``start_bar=K-1``，解码出来的音就会落在绝对时间轴的第 K 小节上，
        与 prompt 直接拼在同一个时间轴里（不需要再猜偏移量）。
        """
        v = self.vocab
        step = grid_ticks(self.ppq, self.steps_per_beat)
        bar, pos = int(start_bar), 0
        if time_signature is not None:
            sig = TimeSignature(0, int(time_signature[0]), int(time_signature[1]))
        else:
            sig = TimeSignature(0, 4, 4)
        bar_steps = steps_per_bar(sig, self.steps_per_beat)
        bpm = default_bpm
        cur_pitch: Optional[int] = None
        cur_vel = 80
        notes: List[Note] = []

        for token_id in tokens:
            token = v.token(token_id)
            kind = v.token_types[token_id] if 0 <= token_id < v.size else "special"
            if kind == "bar":
                bar += 1
                pos = 0
            elif kind == "position":
                pos = int(token.split("_")[1])
            elif kind == "timesig":
                _, num, den = token.split("_")
                sig = TimeSignature(0, int(num), int(den))
                bar_steps = steps_per_bar(sig, self.steps_per_beat)
                pos = min(pos, bar_steps - 1)
            elif kind == "tempo":
                bpm = _bin_to_bpm(int(token.split("_")[1]))
            elif kind == "pitch":
                cur_pitch = int(token.split("_")[1])
            elif kind == "velocity":
                cur_vel = _bin_to_velocity(int(token.split("_")[1]), self.velocity_bins)
            elif kind == "duration":
                if cur_pitch is None:
                    continue
                dur_steps = int(token.split("_")[1])
                onset = (bar * bar_steps + pos) * step
                notes.append(
                    Note(
                        pitch=cur_pitch,
                        start=onset,
                        duration=dur_steps * step,
                        velocity=cur_vel,
                    )
                )
                cur_pitch = None
            # special / 未知 token 忽略

        return Piece(
            notes=notes,
            ppq=self.ppq,
            tempos=[TempoChange(0, int(round(60_000_000 / max(20.0, bpm))))],
            time_signatures=[sig],
            name=name,
        )

    # -- 快照 ---------------------------------------------------------
    def config(self) -> Dict:
        return {"name": self.name, **self.meta}

    @classmethod
    def from_config(cls, data: Dict, vocab: Optional[Vocab] = None) -> "REMITokenizer":
        kwargs = {k: v for k, v in data.items() if k not in {"name", "signatures"}}
        kwargs["signatures"] = [tuple(s) for s in data.get("signatures", DEFAULT_SIGNATURES)]
        if vocab is not None:
            kwargs["vocab"] = vocab
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# TSD（消融：无小节/拍位）
# ---------------------------------------------------------------------------
class TSDTokenizer:
    """Shift + Pitch + Duration 的扁平事件流对照方案。"""

    name = "tsd"

    def __init__(
        self,
        *,
        steps_per_beat: int = DEFAULT_STEPS_PER_BEAT,
        ppq: int = CANONICAL_PPQ,
        use_velocity: bool = True,
        max_shift: int = MAX_SHIFT,
        max_duration: int = MAX_DURATION_STEPS,
        velocity_bins: int = VELOCITY_BINS,
        pitch_lo: int = 21,
        pitch_hi: int = 108,
        vocab: Optional[Vocab] = None,
    ) -> None:
        self.steps_per_beat = steps_per_beat
        self.ppq = ppq
        self.use_velocity = use_velocity
        self.max_shift = max_shift
        self.max_duration = max_duration
        self.velocity_bins = velocity_bins
        self.pitch_lo, self.pitch_hi = pitch_lo, pitch_hi
        self.meta = {
            "steps_per_beat": steps_per_beat,
            "ppq": ppq,
            "use_velocity": use_velocity,
            "max_shift": max_shift,
            "max_duration": max_duration,
            "velocity_bins": velocity_bins,
            "pitch_lo": pitch_lo,
            "pitch_hi": pitch_hi,
        }
        self.vocab = vocab or self.build_vocab()

    def build_vocab(self) -> Vocab:
        vocab = Vocab()
        for shift in range(1, self.max_shift + 1):
            vocab.add(f"Shift_{shift}", "shift")
        for pitch in range(self.pitch_lo, self.pitch_hi + 1):
            vocab.add(f"Pitch_{pitch}", "pitch")
        for dur in range(1, self.max_duration + 1):
            vocab.add(f"Dur_{dur}", "duration")
        if self.use_velocity:
            for idx in range(self.velocity_bins):
                vocab.add(f"Vel_{idx}", "velocity")
        vocab.meta = dict(self.meta)
        return vocab

    def encode(self, piece: Piece, *, add_special: bool = True) -> List[int]:
        if piece.ppq != self.ppq:
            raise ValueError(f"piece.ppq={piece.ppq} 与 tokenizer.ppq={self.ppq} 不一致，请先 normalize")
        v = self.vocab
        step = grid_ticks(self.ppq, self.steps_per_beat)
        tokens: List[int] = [v.bos_id] if add_special else []
        prev_steps = 0
        for onset, group in _group_by_onset(piece.notes):
            onset_steps = onset // step
            delta = max(0, onset_steps - prev_steps)
            while delta > self.max_shift:
                tokens.append(v.id(f"Shift_{self.max_shift}"))
                delta -= self.max_shift
            if delta > 0:
                tokens.append(v.id(f"Shift_{delta}"))
            prev_steps += onset_steps - prev_steps  # == onset_steps
            for note in group:
                tokens.append(v.id(f"Pitch_{min(self.pitch_hi, max(self.pitch_lo, note.pitch))}"))
                if self.use_velocity:
                    tokens.append(v.id(f"Vel_{_velocity_to_bin(note.velocity, self.velocity_bins)}"))
                dur_steps = max(1, min(self.max_duration, note.duration // step))
                tokens.append(v.id(f"Dur_{dur_steps}"))
        if add_special:
            tokens.append(v.eos_id)
        return tokens

    def decode(
        self,
        tokens: Iterable[int],
        *,
        name: str = "generated",
        default_bpm: float = 120.0,
        time_signature: Optional[Tuple[int, int]] = None,
    ) -> Piece:
        v = self.vocab
        step = grid_ticks(self.ppq, self.steps_per_beat)
        position = 0
        cur_pitch: Optional[int] = None
        cur_vel = 80
        notes: List[Note] = []
        for token_id in tokens:
            token = v.token(token_id)
            kind = v.token_types[token_id] if 0 <= token_id < v.size else "special"
            if kind == "shift":
                position += int(token.split("_")[1])
            elif kind == "pitch":
                cur_pitch = int(token.split("_")[1])
            elif kind == "velocity":
                cur_vel = _bin_to_velocity(int(token.split("_")[1]), self.velocity_bins)
            elif kind == "duration":
                if cur_pitch is None:
                    continue
                dur_steps = int(token.split("_")[1])
                notes.append(
                    Note(
                        pitch=cur_pitch,
                        start=position * step,
                        duration=dur_steps * step,
                        velocity=cur_vel,
                    )
                )
                cur_pitch = None
        sig = (
            TimeSignature(0, int(time_signature[0]), int(time_signature[1]))
            if time_signature is not None
            else TimeSignature(0, 4, 4)
        )
        return Piece(
            notes=notes,
            ppq=self.ppq,
            tempos=[TempoChange(0, int(round(60_000_000 / max(20.0, default_bpm))))],
            time_signatures=[sig],
            name=name,
        )

    def config(self) -> Dict:
        return {"name": self.name, **self.meta}

    @classmethod
    def from_config(cls, data: Dict, vocab: Optional[Vocab] = None) -> "TSDTokenizer":
        kwargs = {k: v for k, v in data.items() if k != "name"}
        if vocab is not None:
            kwargs["vocab"] = vocab
        return cls(**kwargs)


TOKENIZER_REGISTRY = {"remi": REMITokenizer, "tsd": TSDTokenizer}


def build_tokenizer(config: Dict, vocab: Optional[Vocab] = None) -> REMITokenizer | TSDTokenizer:
    """从 ``tokenizer.config()`` 风格的 dict 重建 tokenizer（含词表）。"""
    name = config.get("name", "remi")
    cls = TOKENIZER_REGISTRY[name]
    return cls.from_config(config, vocab=vocab)
