"""数据集：按曲目划分、滑窗切分、可选移调增强。

两个原则，直接对应旧实现的两个 bug：

1. **按曲目切分**（piece-level split）。旧 notebook 用 ``train_test_split`` 在样本级随机划分，
   同一首曲子的相邻片段会同时进 train 和 val，验证 loss 因此被系统性低估。
   这里 split 的键是曲名，92 首按名字做稳定哈希，任何一次运行都得到同一划分。

2. **窗口不跨曲**。每个窗口只来自一首曲子，BOS/EOS 明确标出边界；
   evaluator 需要「整首曲子」时用非重叠窗口拼回去，不会把两首曲子缝在一起。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import Config
from .midi_io import Piece
from .tokenizer import PAD, Vocab, build_tokenizer

__all__ = [
    "ProcessedData",
    "WindowDataset",
    "make_windows",
    "piece_split",
    "build_dataloaders",
    "PitchTransposer",
]


# ---------------------------------------------------------------------------
# 落盘的数据集合
# ---------------------------------------------------------------------------
@dataclass
class ProcessedData:
    pieces: Dict[str, Piece] = field(default_factory=dict)
    tokens: Dict[str, List[int]] = field(default_factory=dict)
    vocab: Optional[Vocab] = None
    tokenizer_config: Dict = field(default_factory=dict)
    splits: Dict[str, List[str]] = field(default_factory=dict)
    manifest: Dict = field(default_factory=dict)

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        names = sorted(self.tokens)
        lengths = {n: len(self.tokens[n]) for n in names}
        flat = np.concatenate([np.asarray(self.tokens[n], dtype=np.int32) for n in names]) if names else np.zeros(0, np.int32)
        offsets = np.cumsum([0] + [lengths[n] for n in names]).astype(np.int64)
        np.savez_compressed(
            directory / "tokens.npz",
            flat=flat,
            offsets=offsets,
            names=np.asarray(names, dtype=object),
        )
        assert self.vocab is not None
        self.vocab.save(directory / "vocab.json")
        (directory / "tokenizer.json").write_text(
            json.dumps(self.tokenizer_config, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (directory / "splits.json").write_text(
            json.dumps(self.splits, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (directory / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (directory / "pieces.json").write_text(
            json.dumps({n: p.to_dict() for n, p in self.pieces.items()}, ensure_ascii=False),
            encoding="utf-8",
        )
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> "ProcessedData":
        directory = Path(directory)
        blob = np.load(directory / "tokens.npz", allow_pickle=True)
        flat, offsets, names = blob["flat"], blob["offsets"], blob["names"]
        # 保留 numpy 视图而不是转成 Python list：MAESTRO 有 2,470 万 token，
        # list[int] 要占 ~700MB 且切片很慢，numpy int32 只要 ~100MB。
        tokens = {
            str(names[i]): flat[offsets[i] : offsets[i + 1]].astype(np.int32)
            for i in range(len(names))
        }
        pieces_path = directory / "pieces.json"
        # pieces.json 只在需要导出参考 MIDI 时才用；预训练语料可以不带它（MAESTRO 有 174MB）
        pieces_raw = (
            json.loads(pieces_path.read_text(encoding="utf-8")) if pieces_path.exists() else {}
        )
        return cls(
            pieces={n: Piece.from_dict(d) for n, d in pieces_raw.items()},
            tokens=tokens,
            vocab=Vocab.load(directory / "vocab.json"),
            tokenizer_config=json.loads((directory / "tokenizer.json").read_text(encoding="utf-8")),
            splits=json.loads((directory / "splits.json").read_text(encoding="utf-8")),
            manifest=json.loads((directory / "manifest.json").read_text(encoding="utf-8")),
        )

    def tokenizer(self):
        assert self.vocab is not None
        return build_tokenizer(self.tokenizer_config, vocab=self.vocab)


# ---------------------------------------------------------------------------
# 划分
# ---------------------------------------------------------------------------
def piece_split(
    names: Sequence[str], val_ratio: float = 0.1, test_ratio: float = 0.1, seed: int = 1337
) -> Dict[str, List[str]]:
    """按曲名稳定哈希划分，保证换机器、换时间重跑得到完全相同的 split。"""

    def rank(name: str) -> str:
        return hashlib.sha1(f"{seed}:{name}".encode("utf-8")).hexdigest()

    ordered = sorted(sorted(names), key=rank)
    n = len(ordered)
    n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    test = ordered[:n_test]
    val = ordered[n_test : n_test + n_val]
    train = ordered[n_test + n_val :]
    if not train:  # 极小语料的兜底
        train, val, test = ordered[:-1], ordered[-1:], []
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


# ---------------------------------------------------------------------------
# 滑窗
# ---------------------------------------------------------------------------
def make_windows(
    length: int,
    seq_len: int,
    stride: int,
    *,
    drop_tail: bool = True,
    allow_short: bool = False,
) -> List[Tuple[int, int]]:
    """返回 [(start, end)]，每个窗口含 ``seq_len + 1`` 个 token（输入 + 目标）。

    当 ``allow_short=True`` 且 ``2 <= length < seq_len + 1`` 时，返回 ``[(0, length)]``，
    由调用方右填充 PAD 到 ``seq_len + 1``，避免短曲目被静默丢弃。
    """
    if length < 2:
        return []
    need = seq_len + 1
    windows: List[Tuple[int, int]] = []
    start = 0
    while start + need <= length:
        windows.append((start, start + need))
        start += stride
    if not windows:
        return [(0, length)] if allow_short else []
    tail_start = length - need
    if not drop_tail and tail_start > windows[-1][0]:
        windows.append((tail_start, length))
    return windows


class PitchTransposer:
    """移调增强：在 token id 空间直接做 pitch 映射，不经过 MIDI 解码。

    移调是最便宜、最符合音乐先验的增强：同一段旋律 +3 个半音仍然是音乐。
    对 92 首的数据量，这相当于把有效样本量放大数倍。
    """

    def __init__(self, vocab: Vocab, pitch_lo: int = 21, pitch_hi: int = 108) -> None:
        self.vocab = vocab
        self.pitch_lo = pitch_lo
        self.pitch_hi = pitch_hi
        self.pitch_ids = vocab.ids_of_type("pitch")
        self.pitch_values = [int(vocab.token(i).split("_")[1]) for i in self.pitch_ids]
        self.id_to_value = dict(zip(self.pitch_ids, self.pitch_values))
        self.value_to_id = dict(zip(self.pitch_values, self.pitch_ids))
        self._id_to_pitch_arr = np.full(len(vocab), -1, dtype=np.int64)
        for token_id, value in self.id_to_value.items():
            self._id_to_pitch_arr[token_id] = value
        self._tables: Dict[int, np.ndarray] = {}

    def safe_shift_bounds(self, window: np.ndarray, max_shift: int) -> Tuple[int, int]:
        """计算不触发边缘截断/音高碰撞的安全移调区间 ``[lo, hi]``。"""
        if max_shift <= 0 or window.size == 0:
            return (0, 0)
        clipped = np.clip(window, 0, len(self._id_to_pitch_arr) - 1)
        pitches = self._id_to_pitch_arr[clipped]
        valid = pitches[pitches >= 0]
        if valid.size == 0:
            return (0, 0)
        min_p = int(valid.min())
        max_p = int(valid.max())
        lo = max(-max_shift, self.pitch_lo - min_p)
        hi = min(max_shift, self.pitch_hi - max_p)
        if lo > hi:
            return (0, 0)
        return (lo, hi)

    def table(self, semitones: int) -> np.ndarray:
        """返回长度 = vocab.size 的查表数组；非 pitch token 原样映射。"""
        if semitones in self._tables:
            return self._tables[semitones]
        table = np.arange(len(self.vocab), dtype=np.int64)
        for token_id in self.pitch_ids:
            value = self.id_to_value[token_id]
            shifted = min(self.pitch_hi, max(self.pitch_lo, value + semitones))
            table[token_id] = self.value_to_id[shifted]
        self._tables[semitones] = table
        return table


class WindowDataset(Dataset):
    def __init__(
        self,
        data: ProcessedData,
        split: str,
        seq_len: int,
        stride: int,
        *,
        drop_tail: bool = True,
        transpose_aug: int = 0,
        seed: int = 1337,
    ) -> None:
        self.seq_len = seq_len
        self.pad_id = data.vocab.pad_id if data.vocab is not None else 0
        self.windows: List[Tuple[str, int, int]] = []
        names = data.splits.get(split, [])
        if not names:
            raise ValueError(f"split={split} 为空")
        for name in names:
            tokens = data.tokens[name]
            for start, end in make_windows(
                len(tokens), seq_len, stride, drop_tail=drop_tail, allow_short=True
            ):
                self.windows.append((name, start, end))
        self.tokens = data.tokens
        self.transpose_aug = transpose_aug
        pitch_lo = int(data.tokenizer_config.get("pitch_lo", 21))
        pitch_hi = int(data.tokenizer_config.get("pitch_hi", 108))
        self.transposer = (
            PitchTransposer(data.vocab, pitch_lo, pitch_hi)
            if transpose_aug > 0 and data.vocab is not None
            else None
        )
        self._seed = seed
        self._rng: Optional[np.random.Generator] = None
        self._rng_worker_id: Optional[int] = None

    def _get_rng(self) -> np.random.Generator:
        info = torch.utils.data.get_worker_info()
        worker_id = info.id if info is not None else -1
        if self._rng is None or self._rng_worker_id != worker_id:
            worker_seed = info.seed if info is not None else self._seed
            self._rng = np.random.default_rng(worker_seed)
            self._rng_worker_id = worker_id
        return self._rng

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int):
        name, start, end = self.windows[index]
        window = np.asarray(self.tokens[name][start:end], dtype=np.int64)
        if self.transposer is not None:
            lo, hi = self.transposer.safe_shift_bounds(window, self.transpose_aug)
            if lo < hi:
                semitones = int(self._get_rng().integers(lo, hi + 1))
            else:
                semitones = lo
            if semitones:
                table = self.transposer.table(semitones)
                window = table[np.clip(window, 0, len(table) - 1)]
        need = self.seq_len + 1
        if len(window) < need:
            padded = np.full(need, self.pad_id, dtype=np.int64)
            padded[: len(window)] = window
            window = padded
        x = torch.from_numpy(window[:-1].copy())
        y = torch.from_numpy(window[1:].copy())
        return x, y


def build_dataloaders(
    cfg: Config,
    data: ProcessedData,
    *,
    transpose_aug: int = 0,
) -> Dict[str, DataLoader]:
    loaders: Dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        if split not in data.splits or not data.splits[split]:
            continue
        is_train = split == "train"
        ds = WindowDataset(
            data,
            split,
            cfg.data.seq_len,
            cfg.data.stride if is_train else cfg.data.seq_len,
            drop_tail=not is_train,
            transpose_aug=transpose_aug if is_train else 0,
            seed=cfg.run.seed,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg.train.batch_size if is_train else max(1, cfg.train.batch_size // 2),
            shuffle=is_train,
            drop_last=is_train and len(ds) >= (cfg.train.batch_size * cfg.train.grad_accum),
            num_workers=cfg.train.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=cfg.train.num_workers > 0,
        )
    return loaders


def cycle(loader: DataLoader) -> Iterator:
    while True:
        for batch in loader:
            yield batch
