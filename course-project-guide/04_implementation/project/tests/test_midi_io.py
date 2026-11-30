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
