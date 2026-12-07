"""音频渲染测试：保证盲听页里的 WAV 与 MIDI 时长/内容一致。"""

from __future__ import annotations

import wave

import numpy as np
import pytest

from musicgen.audio import _decay_rate, _note_wave, cut, render_piece, write_wav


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


def test_decay_rate_matches_piano_reference():
    """衰减速率随音高单调增加：A0≈1.2、C4≈2.0、C8≈3.0。"""
    assert _decay_rate(27.5) == pytest.approx(1.2, abs=1e-6)
    assert _decay_rate(261.63) == pytest.approx(2.0, abs=0.1)
    assert _decay_rate(4186.0) == pytest.approx(3.0, abs=0.15)
    assert _decay_rate(4186.0) > _decay_rate(261.63) > _decay_rate(27.5)


def test_high_pitch_decays_faster_than_low_pitch():
    """回归：旧公式对所有 >= A2 的音都钳到 1.2，高音并不会更快衰减。"""
    sample_rate = 22050
    low = _note_wave(110.0, 1.0, sample_rate, 100)
    high = _note_wave(1760.0, 1.0, sample_rate, 100)

    def tail_ratio(wave_data: np.ndarray) -> float:
        quarter = len(wave_data) // 4
        early = float(np.sqrt(np.mean(wave_data[:quarter] ** 2)))
        late = float(np.sqrt(np.mean(wave_data[-quarter:] ** 2)))
        return late / early

    assert tail_ratio(high) < tail_ratio(low)
