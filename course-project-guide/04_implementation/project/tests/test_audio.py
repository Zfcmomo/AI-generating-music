"""音频渲染测试：保证盲听页里的 WAV 与 MIDI 时长/内容一致。"""

from __future__ import annotations

import wave

import numpy as np

from musicgen.audio import cut, render_piece, write_wav


def test_render_produces_expected_duration(simple_piece):
    clip = cut(simple_piece, max_bars=2)
    samples = render_piece(clip, sample_rate=22050)
    assert samples.ndim == 1
    assert 0.5 < float(np.abs(samples).max()) <= 1.0
    # 期望时长 = 片段 tick 数换算成秒 + 0.5s 尾部余量
    bpm = 60_000_000.0 / clip.tempos[0].us_per_quarter
    expected = clip.duration_ticks * 60.0 / (bpm * clip.ppq) + 0.5
    assert abs(len(samples) / 22050 - expected) < 0.2


def test_render_handles_empty_piece(simple_piece):
    empty = cut(simple_piece, max_bars=1)
    empty.notes = []
    samples = render_piece(empty)
    assert len(samples) >= 1


def test_write_wav_roundtrip(tmp_path, simple_piece):
    path = write_wav(render_piece(cut(simple_piece, max_bars=1)), tmp_path / "clip.wav")
    with wave.open(str(path), "rb") as fh:
        assert fh.getnchannels() == 1
        assert fh.getsampwidth() == 2
        assert fh.getframerate() == 22050
        assert fh.getnframes() > 0
