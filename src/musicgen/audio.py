"""把 Piece 渲染成 WAV（纯 numpy 加法合成，无第三方音频库）。

用途：做「盲听 A/B」测试与人耳评估。音色当然不如真实钢琴，但足以听清：
    - 有没有突然的小二度撞音
    - 节奏是否稳定
    - 乐句有没有走到一个「结束」上

为什么不用 fluidsynth/soundfont：
    环境里没有 soundfont，且 fluidsynth 在 Windows 上装起来麻烦；
    这里只需要「能判断音高与节奏」的清晰度，正弦叠加足够，而且零依赖、结果可复现。
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import List, Sequence

import numpy as np

from .midi_io import Note, Piece

__all__ = ["render_piece", "write_wav", "cut", "apply_gain", "shared_peak"]


def _decay_rate(freq: float) -> float:
    """按音高给出衰减速率（1/秒）：高音快、低音慢。

    以 A0=27.5Hz 为基准做对数缩放，得到接近真实钢琴的听感：
    A0 ≈ 1.2、C4 ≈ 2.0、C8 ≈ 3.0。频率低于 A0 时不再更慢（钳到 1.2）。
    """
    octaves = float(np.log2(max(float(freq), 27.5) / 27.5))
    return 1.2 + 1.8 * max(0.0, octaves) / 7.0


def _note_wave(freq: float, duration: float, sr: int, velocity: int) -> np.ndarray:
    """一个音的波形：5 个谐波 + 指数衰减包络；力度同时影响响度与亮度。"""
    n = max(1, int(duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    amp = (max(1, velocity) / 127.0) ** 1.5
    # 高音衰减快、低音衰减慢
    decay = _decay_rate(freq)
    bright = 0.5 + 0.5 * (velocity / 127.0)
    wave_sum = np.zeros(n, dtype=np.float32)
    for k, weight in ((1, 1.0), (2, 0.45), (3, 0.28), (4, 0.16), (5, 0.10)):
        partial = np.sin(2 * np.pi * freq * k * t, dtype=np.float32)
        decay_k = decay * (1.0 + 0.6 * (k - 1))
        env = np.exp(-decay_k * t).astype(np.float32)
        wave_sum += (weight * (bright ** (k - 1))) * partial * env
    attack = np.minimum(1.0, t * 400.0).astype(np.float32)
    return amp * 0.22 * wave_sum * attack


def render_piece(
    piece: Piece,
    *,
    seconds: float | None = None,
    sample_rate: int = 22050,
    max_notes: int = 4000,
    normalize: bool = True,
) -> np.ndarray:
    """把 Piece 混音成单声道 float32 波形。

    ``normalize=False`` 时返回**未归一化**的原始混音（可能超过 ±1）。
    做 A/B 对照时必须走这条路：两段音频各自按自己的 99.5 分位缩放，
    即使前奏完全相同也会出现几 dB 的响度差（实测最大 8.77 dB），
    听众的选择会被响度带走。正确做法是先各自取原始波形，再用**同一个增益**
    （见 :func:`shared_peak` 与 :func:`apply_gain`）统一缩放。
    """
    if not piece.notes:
        return np.zeros(1, dtype=np.float32)
    ppq = piece.ppq
    bpm = 60_000_000.0 / piece.tempos[0].us_per_quarter
    seconds_per_tick = 60.0 / (bpm * ppq)
    total_ticks = piece.duration_ticks
    total_seconds = total_ticks * seconds_per_tick
    if seconds is not None:
        total_seconds = min(total_seconds, seconds)
    buffer = np.zeros(int(total_seconds * sample_rate) + sample_rate // 2, dtype=np.float32)

    for note in piece.notes[:max_notes]:
        start = int(note.start * seconds_per_tick * sample_rate)
        if start >= len(buffer):
            break
        freq = 440.0 * 2.0 ** ((note.pitch - 69) / 12.0)
        duration = max(0.05, note.duration * seconds_per_tick)
        duration = min(duration, 6.0)
        wave_data = _note_wave(freq, duration, sample_rate, note.velocity)
        end = min(len(buffer), start + len(wave_data))
        if end > start:
            buffer[start:end] += wave_data[: end - start]

    if not normalize:
        return buffer
    return apply_gain(buffer, shared_peak([buffer]), sample_rate=sample_rate)


def shared_peak(buffers: Sequence[np.ndarray]) -> float:
    """一组波形共用的响度基准：取各段 99.5 分位的最大值。

    单段自己的分位数会随「续写内容」变化 —— 这正是共同前奏被缩放得不一样的原因。
    """
    peaks = [float(np.percentile(np.abs(buf), 99.5)) for buf in buffers if buf.size]
    peak = max(peaks) if peaks else 1.0
    return peak if peak > 1e-8 else 1.0


def apply_gain(
    samples: np.ndarray,
    peak: float,
    *,
    sample_rate: int = 22050,
    fade: bool = True,
) -> np.ndarray:
    """用给定基准做统一的软限幅（tanh），可选首尾淡入淡出。

    对同一段 PCM、同一个 ``peak``，结果逐采样相同 —— 这是「共同前奏相等」的前提。
    """
    peak = float(peak) or 1.0
    out = (np.tanh(samples / (peak * 1.2)) * 0.9).astype(np.float32)
    if fade:
        ramp = int(0.03 * sample_rate)
        if len(out) > 2 * ramp:
            out[:ramp] *= np.linspace(0, 1, ramp, dtype=np.float32)
            out[-ramp:] *= np.linspace(1, 0, ramp, dtype=np.float32)
    return out


def write_wav(samples: np.ndarray, path: str | Path, sample_rate: int = 22050) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(pcm.tobytes())
    return path


def cut(piece: Piece, max_bars: int = 8, beats_per_bar: int = 4) -> Piece:
    """截取前 ``max_bars`` 小节，用于生成短试听片段。"""
    limit = max_bars * beats_per_bar * piece.ppq
    notes: List[Note] = [
        Note(n.pitch, n.start, min(n.duration, limit - n.start), n.velocity)
        for n in piece.notes
        if n.start < limit
    ]
    return Piece(
        notes=notes,
        ppq=piece.ppq,
        tempos=piece.tempos,
        time_signatures=piece.time_signatures,
        name=piece.name,
    )
