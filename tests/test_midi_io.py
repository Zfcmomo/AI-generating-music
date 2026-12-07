"""SMF 读写层的回归测试：语料全部可解析、写出后可无损读回。"""

from __future__ import annotations

import pytest

from musicgen.midi_io import Note, Piece, TempoChange, TimeSignature, read_smf, write_smf


def test_corpus_all_parse(corpus_files):
    for path in corpus_files:
        piece = read_smf(path)
        assert piece.ppq > 0
        assert piece.notes, f"{path.name} 解析出 0 个音符"
        assert piece.tempos and piece.time_signatures
        for note in piece.notes:
            assert 0 <= note.pitch <= 127
            assert note.duration > 0
            assert 1 <= note.velocity <= 127


def test_write_read_roundtrip(tmp_path, simple_piece):
    path = write_smf(simple_piece, tmp_path / "roundtrip.mid")
    loaded = read_smf(path)
    assert loaded.ppq == simple_piece.ppq
    original = sorted((n.pitch, n.start, n.duration, n.velocity) for n in simple_piece.notes)
    restored = sorted((n.pitch, n.start, n.duration, n.velocity) for n in loaded.notes)
    assert original == restored


def test_tempo_and_timesig_preserved(tmp_path):
    piece = Piece(
        notes=[Note(60, 0, 480, 90)],
        ppq=480,
        tempos=[TempoChange(0, 500_000), TempoChange(960, 400_000)],
        time_signatures=[TimeSignature(0, 3, 4)],
        name="tempo-test",
    )
    loaded = read_smf(write_smf(piece, tmp_path / "tempo.mid"))
    assert [t.us_per_quarter for t in loaded.tempos] == [500_000, 400_000]
    assert (loaded.time_signatures[0].numerator, loaded.time_signatures[0].denominator) == (3, 4)


def test_note_on_velocity_zero_is_note_off(tmp_path):
    """大量 MIDI 用 note-on + velocity 0 表示 note-off，必须正确配对。"""
    body = bytearray()
    body += bytes([0x00, 0x90, 60, 100])  # note on
    body += bytes([0x83, 0x60, 0x90, 60, 0])  # +480 ticks，velocity 0 -> note off
    body += bytes([0x00, 0xFF, 0x2F, 0x00])
    track = b"MTrk" + len(body).to_bytes(4, "big") + bytes(body)
    header = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") + (1).to_bytes(2, "big") + (480).to_bytes(2, "big")
    path = tmp_path / "vel0.mid"
    path.write_bytes(header + track)

    piece = read_smf(path)
    assert len(piece.notes) == 1
    assert piece.notes[0].duration == 480


def test_rejects_non_midi(tmp_path):
    path = tmp_path / "bad.mid"
    path.write_bytes(b"not a midi file")
    with pytest.raises(ValueError):
        read_smf(path)


def _wrap_smf(tracks: list[bytes], ppq: int = 480, fmt: int = 1) -> bytes:
    header = (
        b"MThd"
        + (6).to_bytes(4, "big")
        + fmt.to_bytes(2, "big")
        + len(tracks).to_bytes(2, "big")
        + ppq.to_bytes(2, "big")
    )
    chunks = b"".join(b"MTrk" + len(t).to_bytes(4, "big") + t for t in tracks)
    return header + chunks


def test_sustain_pedal_cc64(tmp_path):
    """CC64 延音踏板：默认 False 保持原始 note-off；True 时延后到抬踏板/同音重击/轨末。"""
    body = bytearray()
    body += bytes([0x00, 0xB0, 64, 127])  # t=0: sustain down
    body += bytes([0x00, 0x90, 60, 100])  # t=0: C4 on
    body += bytes([0x60, 0x80, 60, 0])  # t=96: C4 off (deferred)
    body += bytes([0x60, 0x90, 60, 90])  # t=192: C4 re-trigger -> closes first C4 at 192
    body += bytes([0x60, 0x80, 60, 0])  # t=288: second C4 off (deferred)
    body += bytes([0x60, 0xB0, 64, 0])  # t=384: sustain up -> closes second C4 at 384
    body += bytes([0x00, 0xFF, 0x2F, 0x00])
    path = tmp_path / "pedal.mid"
    path.write_bytes(_wrap_smf([bytes(body)], fmt=0))

    raw = read_smf(path, apply_sustain_pedal=False)
    assert [(n.start, n.duration) for n in raw.notes] == [(0, 96), (192, 96)]

    sustained = read_smf(path, apply_sustain_pedal=True)
    assert [(n.start, n.duration) for n in sustained.notes] == [(0, 192), (192, 192)]


def test_truncated_meta_and_sysex_raise_value_error(tmp_path):
    # 截断的 meta 事件（缺少 meta_type）
    p1 = tmp_path / "trunc_meta.mid"
    p1.write_bytes(_wrap_smf([bytes([0x00, 0xFF])], fmt=0))
    with pytest.raises(ValueError):
        read_smf(p1)

    # 截断的 SysEx 事件（声明长度 10 但只有 2 字节）
    p2 = tmp_path / "trunc_sysex.mid"
    p2.write_bytes(_wrap_smf([bytes([0x00, 0xF0, 10, 0x01, 0x02])], fmt=0))
    with pytest.raises(ValueError):
        read_smf(p2)


def test_meta_preserves_running_status_and_first_utf8_track_name(tmp_path):
    """meta 事件不破坏 running status，且保留第一个非空 UTF-8 轨名。"""
    title = "月光奏鸣曲".encode("utf-8")
    t0 = bytearray()
    t0 += bytes([0x00, 0xFF, 0x03, len(title)]) + title
    t0 += bytes([0x00, 0x90, 60, 100])  # establish running status 0x90
    t0 += bytes([0x00, 0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])  # tempo meta must not clobber 0x90
    t0 += bytes([0x60, 60, 0])  # running status 0x90, vel=0 -> note off at 96
    t0 += bytes([0x00, 0xFF, 0x2F, 0x00])

    t1 = bytearray()
    second_name = b"Left Hand"
    t1 += bytes([0x00, 0xFF, 0x03, len(second_name)]) + second_name
    t1 += bytes([0x00, 0xFF, 0x2F, 0x00])

    path = tmp_path / "running.mid"
    path.write_bytes(_wrap_smf([bytes(t0), bytes(t1)], fmt=1))

    piece = read_smf(path)
    assert piece.name == "月光奏鸣曲"
    assert len(piece.notes) == 1
    assert piece.notes[0].duration == 96
