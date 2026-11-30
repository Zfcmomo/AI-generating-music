"""checkpoint 读取的版本兼容层。

PyTorch 2.6 起 ``torch.load`` 默认 ``weights_only=True``，而我们保存的 checkpoint 里
含 config/vocab 这类普通 dict，会让新版本直接报错。这里统一做一次兼容：
优先显式 ``weights_only=False``（2.6+），参数不存在时退回旧签名（2.0-2.5）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch

__all__ = ["load_checkpoint_dict"]


def load_checkpoint_dict(path: str | Path, map_location: Any = "cpu") -> Dict[str, Any]:
    try:
        return torch.load(Path(path), map_location=map_location, weights_only=False)
    except TypeError:  # torch < 2.6 没有这个参数
        return torch.load(Path(path), map_location=map_location)
