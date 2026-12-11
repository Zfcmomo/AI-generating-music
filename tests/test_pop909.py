"""POP909 节拍对齐、CC64 延音展开、空小节压缩与 206 词表往返测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from musicgen.config import load_config
from musicgen.events import normalize_piece
from musicgen.midi_io import Note, Piece, TempoChange, TimeSignature, write_smf
from musicgen.pop909 import (
    _TempoMap,
    align_piece_to_beats,
    assign_beat_indices,
    compress_empty_bars,
    load_pop909_piece,
    parse_beat_midi,
    ticks_to_seconds,
)
from musicgen.tokenizer import REMITokenizer

ROOT = Path(__file__).resolve().parents[1]
POP909_ROOT = ROOT / "data" / "raw" / "pop909" / "POP909"


def _build_206_tokenizer() -> REMITokenizer:
    cfg = load_config(ROOT / "configs" / "remi_pop909_pretrain.yaml")
    tok = REMITokenizer(
        steps_per_beat=cfg.data.steps_per_beat,
        ppq=cfg.data.ppq,
        use_velocity=cfg.tokenizer.use_velocity,
        use_tempo=cfg.tokenizer.use_tempo,
        use_timesig=cfg.tokenizer.use_timesig,
        max_positions=cfg.tokenizer.max_positions,
        max_duration=cfg.tokenizer.max_duration,
        pitch_lo=cfg.data.pitch_lo,
        pitch_hi=cfg.data.pitch_hi,
    )
    assert tok.vocab.size == 206
    return tok


def _wrap_smf(tracks: list[bytes], ppq: int = 480, fmt: int = 0) -> bytes:
    header = (
        b"MThd"
        + (6).to_bytes(4, "big")
        + fmt.to_bytes(2, "big")
        + len(tracks).to_bytes(2, "big")
        + ppq.to_bytes(2, "big")
    )
    chunks = b"".join(b"MTrk" + len(t).to_bytes(4, "big") + t for t in tracks)
    return header + chunks


# ---------------------------------------------------------------------------
# 1. 多段 tempo map 积分测试
# ---------------------------------------------------------------------------
def test_ticks_to_seconds_multi_tempo():
    ppq = 480
    # 0..960 ticks (2 beats) @ 120 BPM (0.5s/beat) -> 1.0s
    # 960..1920 ticks (2 beats) @ 60 BPM (1.0s/beat) -> +2.0s = 3.0s
    # 1920..2400 ticks (1 beat) @ 150 BPM (0.4s/beat) -> +0.4s = 3.4s
    tempos = [
        TempoChange(960, 1_000_000),
        TempoChange(0, 500_000),
        TempoChange(1920, 400_000),
    ]
    assert ticks_to_seconds(0, ppq, tempos) == pytest.approx(0.0, abs=1e-9)
    assert ticks_to_seconds(480, ppq, tempos) == pytest.approx(0.5, abs=1e-9)
    assert ticks_to_seconds(960, ppq, tempos) == pytest.approx(1.0, abs=1e-9)
    assert ticks_to_seconds(1440, ppq, tempos) == pytest.approx(2.0, abs=1e-9)
    assert ticks_to_seconds(1920, ppq, tempos) == pytest.approx(3.0, abs=1e-9)
    assert ticks_to_seconds(2400, ppq, tempos) == pytest.approx(3.4, abs=1e-9)

    tmap = _TempoMap(ppq, tempos)
    for tk in (0, 120, 480, 960, 1440, 1920, 2160, 2400, 3000):
        assert tmap.to_seconds(tk) == pytest.approx(ticks_to_seconds(tk, ppq, tempos), abs=1e-12)


def test_ticks_to_seconds_implicit_initial_tempo_and_duplicates():
    # 第一条 tempo 在 tick=480 处，tick 0..480 应按 SMF 默认 120 BPM (0.5s/beat) 积分
    # 同 tick 重复 tempo 取后者
    tempos = [
        TempoChange(480, 600_000),
        TempoChange(480, 1_000_000),
    ]
    assert ticks_to_seconds(480, 480, tempos) == pytest.approx(0.5, abs=1e-9)
    assert ticks_to_seconds(960, 480, tempos) == pytest.approx(1.5, abs=1e-9)


# ---------------------------------------------------------------------------
# 2. beat_midi.txt 解析（4/4、3/4、2/4 与异常输入）
# ---------------------------------------------------------------------------
def test_parse_beat_midi_meters(tmp_path):
    # 4/4 (POP909 风格：col2 每 2 拍 1.0，col3 每 4 拍 1.0)
    p44 = tmp_path / "beat_44.txt"
    lines44 = [
        f"{0.1 + i * 0.5:.6f} {1.0 if i % 2 == 0 else 0.0} {1.0 if i % 4 == 0 else 0.0}"
        for i in range(12)
    ]
    p44.write_text("\n".join(lines44), encoding="utf-8")
    times, dbs, bpb = parse_beat_midi(p44)
    assert bpb == 4
    assert len(times) == 12
    assert [i for i, f in enumerate(dbs) if f] == [0, 4, 8]

    # 3/4 (POP909 风格：col2 每 3 拍 1.0，col3 每 6 拍 1.0)
    p34 = tmp_path / "beat_34.txt"
    lines34 = [
        f"{0.2 + i * 0.4:.6f} {1.0 if i % 3 == 0 else 0.0} {1.0 if i % 6 == 0 else 0.0}"
        for i in range(12)
    ]
    p34.write_text("\n".join(lines34), encoding="utf-8")
    _, dbs34, bpb34 = parse_beat_midi(p34)
    assert bpb34 == 3
    assert [i for i, f in enumerate(dbs34) if f] == [0, 3, 6, 9]

    # 2/4 (col2 每 2 拍 1.0，col3 全 0)
    p24 = tmp_path / "beat_24.txt"
    lines24 = [f"{i * 0.5:.6f} {1.0 if i % 2 == 0 else 0.0} 0.0" for i in range(8)]
    p24.write_text("\n".join(lines24), encoding="utf-8")
    _, dbs24, bpb24 = parse_beat_midi(p24)
    assert bpb24 == 2
    assert [i for i, f in enumerate(dbs24) if f] == [0, 2, 4, 6]

    # 非单调时间应报错
    bad = tmp_path / "bad.txt"
    bad.write_text("0.5 1.0 1.0\n0.4 0.0 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_beat_midi(bad)


# ---------------------------------------------------------------------------
# 3. 合成 MIDI + 合成 beat_midi.txt：前导偏移 + 变速 + 弱起拍对齐
# ---------------------------------------------------------------------------
def test_synthetic_offset_variable_tempo_and_anacrusis_alignment(tmp_path):
    """构造含前导 40-tick 偏移、两段变速、2 拍弱起拍的 4/4 合成曲，验证对齐精度=100%。"""
    song_dir = tmp_path / "syn001"
    song_dir.mkdir()
    ppq = 480
    offset_ticks = 40  # 类似 POP909 001 的前导偏移（1/3 个 1/16 格）

    # 前 6 拍 @ 120 BPM (500_000 us)，后 8 拍 @ 96 BPM (625_000 us)
    tempo_change_tick = offset_ticks + 6 * ppq
    tempos = [TempoChange(0, 500_000), TempoChange(tempo_change_tick, 625_000)]

    # 构造 10 个真实拍点：前 2 拍是弱起拍（beat 0, 1），第 2 拍（index=2）是首个强拍，
    # 第 6 拍（index=6）是第二个强拍
    n_beats = 10
    beat_ticks = [offset_ticks + k * ppq for k in range(n_beats)]
    beat_secs = [ticks_to_seconds(tk, ppq, tempos) for tk in beat_ticks]
    beat_lines = []
    for k, sec in enumerate(beat_secs):
        # 首个强拍在 k=2，随后 k=6；col2 每 2 拍为 1.0
        c2 = 1.0 if (k - 2) % 2 == 0 else 0.0
        c3 = 1.0 if k in (2, 6) else 0.0
        beat_lines.append(f"{sec:.9f} {c2} {c3}")
    (song_dir / "beat_midi.txt").write_text("\n".join(beat_lines), encoding="utf-8")

    # 音符：
    # - 弱起拍 0（beat 0, 距首个强拍 2 拍）: C4 四分音符 -> 应落到 Bar 0, Beat 2 (tick 960)
    # - 弱起拍 1.5（beat 1.5）: D4 八分音符 -> 应落到 Bar 0, Beat 3.5 (tick 1680)
    # - 首个强拍（beat 2）: E4 二分音符 -> 应严格落到 Bar 1, Beat 0 (tick 1920)
    # - 变速后第 6 拍（第二个强拍）: G4 四分音符 -> 应严格落到 Bar 2, Beat 0 (tick 3840)
    # - 变速后第 7.25 拍: A4 十六分音符 -> 应严格落到 Bar 2, Beat 1.25 (tick 4440)
    raw_notes = [
        Note(60, offset_ticks + 0 * ppq, ppq, 80),
        Note(62, offset_ticks + int(1.5 * ppq), ppq // 2, 85),
        Note(64, offset_ticks + 2 * ppq, 2 * ppq, 90),
        Note(67, offset_ticks + 6 * ppq, ppq, 95),
        Note(69, offset_ticks + int(7.25 * ppq), ppq // 4, 100),
    ]
    raw_piece = Piece(
        notes=raw_notes,
        ppq=ppq,
        tempos=tempos,
        time_signatures=[TimeSignature(0, 1, 4)],  # 模拟 POP909 错误的 1/4 拍号头
        name="syn001",
    )
    write_smf(raw_piece, song_dir / "syn001.mid")

    aligned, stats = load_pop909_piece(song_dir, max_consecutive_empty=2, target_ppq=480)

    # 验证对齐前 0% 贴合 1/16 网格（全部偏了 40 ticks = 0.333 格），对齐后 100% 贴合
    assert stats.grid_fit_before == pytest.approx(0.0, abs=1e-9)
    assert stats.grid_fit_after == pytest.approx(1.0, abs=1e-9)
    assert stats.beats_per_bar == 4
    assert stats.anacrusis_beats == 2
    assert (aligned.time_signatures[0].numerator, aligned.time_signatures[0].denominator) == (4, 4)

    expected = [
        (60, 960, 480),
        (62, 1680, 240),
        (64, 1920, 960),   # 第 1 个强拍严格落于 1 * 4 * 480
        (67, 3840, 480),   # 第 2 个强拍严格落于 2 * 4 * 480
        (69, 4440, 120),   # 变速区 1/16 拍位精确落于网格
    ]
    got = [(n.pitch, n.start, n.duration) for n in aligned.notes]
    assert got == expected


def test_irregular_short_bar_preserves_downbeat_and_local_rhythm():
    """4/4 曲中插一个 2/4 过渡小节时，下一个强拍仍严格落于整小节起点，且过渡拍不被拉伸。"""
    # 拍点：0,1,2,3 (4/4 bar 0), 4,5 (2/4 bar 1), 6,7,8,9 (4/4 bar 2)
    beat_times = [k * 0.5 for k in range(10)]
    is_db = [k in (0, 4, 6) for k in range(10)]
    indices = assign_beat_indices(is_db, 4)
    assert indices == [0, 1, 2, 3, 4, 5, 8, 9, 10, 11]
    for k, flag in enumerate(is_db):
        if flag:
            assert indices[k] % 4 == 0

    # 过渡小节第 2 拍（t=2.5..3.0）上放两个八分音符，下一强拍（t=3.0）放一个四分音符
    piece = Piece(
        notes=[
            Note(60, 5 * 480, 240, 80),          # t=2.5s -> beat 5.0
            Note(62, 5 * 480 + 240, 240, 80),    # t=2.75s -> beat 5.5 (不能被拉伸成 6.5!)
            Note(64, 6 * 480, 480, 90),          # t=3.0s -> 下一个强拍 beat 8.0 (bar 2 start!)
        ],
        ppq=480,
        tempos=[TempoChange(0, 500_000)],
    )
    aligned, stats = align_piece_to_beats(
        piece, beat_times, is_db, 4, target_ppq=480, max_consecutive_empty=2
    )
    assert stats.grid_fit_after == pytest.approx(1.0, abs=1e-9)
    # 曲首 bar 0 为空，compress_empty_bars 把 bar 1（含 beat 5 = bar1+480）平移到 bar 0，bar 2 平移到 bar 1
    assert stats.removed_leading_bars == 1
    got = [(n.pitch, n.start, n.duration) for n in aligned.notes]
    assert got == [
        (60, 480, 240),
        (62, 720, 240),
        (64, 1920, 480),
    ]


def test_load_pop909_piece_cc64_sustain_toggle(tmp_path):
    """验证 load_pop909_piece 默认展开 CC64 延音踏板，关闭时保留原始短音。"""
    song_dir = tmp_path / "ped01"
    song_dir.mkdir()
    body = bytearray()
    body += bytes([0x00, 0xB0, 64, 127])  # t=0: 踩下延音踏板
    body += bytes([0x00, 0x90, 60, 100])  # t=0: C4 on
    body += bytes([0x78, 0x80, 60, 0])    # t=120: C4 off（被踏板延音）
    body += bytes([0x82, 0x68, 0xB0, 64, 0])  # +360 -> t=480: 抬踏板
    body += bytes([0x00, 0xFF, 0x2F, 0x00])
    (song_dir / "ped01.mid").write_bytes(_wrap_smf([bytes(body)], ppq=480, fmt=0))

    beat_lines = [f"{i * 0.5:.6f} {1.0 if i % 2 == 0 else 0.0} {1.0 if i % 4 == 0 else 0.0}" for i in range(8)]
    (song_dir / "beat_midi.txt").write_text("\n".join(beat_lines), encoding="utf-8")

    with_sus, st_on = load_pop909_piece(song_dir, apply_sustain_pedal=True)
    no_sus, st_off = load_pop909_piece(song_dir, apply_sustain_pedal=False)
    assert st_on.sustain_applied is True
    assert st_off.sustain_applied is False
    assert with_sus.notes[0].duration == 480
    assert no_sus.notes[0].duration == 120


# ---------------------------------------------------------------------------
# 4. compress_empty_bars 测试
# ---------------------------------------------------------------------------
def test_compress_empty_bars_leading_and_middle():
    bar = 1920  # 4/4 @ 480 PPQ
    piece = Piece(
        notes=[
            # 曲首 3 个纯空小节（bar 0, 1, 2），首个有音在 bar 3 的第 2 拍（+480）
            Note(60, 3 * bar + 480, 240, 80),
            # bar 4, 5 连续 2 个空小节（<= 2，应完整保留）
            Note(62, 6 * bar + 120, 240, 85),
            # bar 7, 8, 9, 10, 11 连续 5 个空小节（> 2，应压缩为 2 个，删除 3 个）
            Note(64, 12 * bar + 960, 480, 90),
        ],
        ppq=480,
        time_signatures=[TimeSignature(0, 4, 4)],
        name="empty-test",
    )
    comp = compress_empty_bars(piece, max_consecutive_empty=2)
    # bar 3 -> bar 0；bar 6 -> bar 3（保留 2 空小节）；bar 12 -> bar 6（压缩 5 空小节为 2 空小节）
    got = [(n.pitch, n.start, n.duration) for n in comp.notes]
    assert got == [
        (60, 0 * bar + 480, 240),
        (62, 3 * bar + 120, 240),
        (64, 6 * bar + 960, 480),
    ]
    # 小节内拍位余数 100% 不变
    for orig, new in zip(piece.notes, comp.notes):
        assert orig.start % bar == new.start % bar


def test_compress_empty_bars_3_4_and_empty_piece():
    bar34 = 1440  # 3/4 @ 480 PPQ
    piece = Piece(
        notes=[
            Note(60, 2 * bar34 + 240, 480, 80),
            Note(65, 7 * bar34 + 480, 480, 85),  # 中间 4 个空小节 -> 压缩为 1 个
        ],
        ppq=480,
        time_signatures=[TimeSignature(0, 3, 4)],
    )
    comp = compress_empty_bars(piece, max_consecutive_empty=1)
    assert [(n.start, n.duration) for n in comp.notes] == [
        (0 * bar34 + 240, 480),
        (2 * bar34 + 480, 480),
    ]

    empty = Piece(notes=[], ppq=480, time_signatures=[TimeSignature(0, 4, 4)])
    assert compress_empty_bars(empty, max_consecutive_empty=2).notes == []


# ---------------------------------------------------------------------------
# 5. 206 词表 REMITokenizer 无损往返测试
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("beats_per_bar", [4, 3, 2])
def test_remi_206_vocab_roundtrip(beats_per_bar):
    tok = _build_206_tokenizer()
    ppq = 480
    bar_ticks = beats_per_bar * ppq
    piece = Piece(
        notes=[
            Note(60, 0, 480, 80),
            Note(64, 0, 480, 80),
            Note(67, 480, 240, 96),
            Note(72, bar_ticks + 120, 360, 110),
        ],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, beats_per_bar, 4)],
        name=f"rt-{beats_per_bar}-4",
    )
    norm, _ = normalize_piece(piece, target_ppq=ppq, steps_per_beat=4)
    ids1 = tok.encode(norm)
    decoded = tok.decode(ids1, name=norm.name)
    ids2 = tok.encode(decoded)

    assert ids1 == ids2
    assert (decoded.time_signatures[0].numerator, decoded.time_signatures[0].denominator) == (
        beats_per_bar,
        4,
    )
    assert [(n.pitch, n.start, n.duration) for n in decoded.notes] == [
        (n.pitch, n.start, n.duration) for n in norm.notes
    ]


# ---------------------------------------------------------------------------
# 6. 真实 POP909 集成测试（目录存在时自动执行）
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (POP909_ROOT / "001").is_dir(), reason="未检测到本地 POP909 数据集")
def test_real_pop909_001_integration():
    tok = _build_206_tokenizer()
    aligned, stats = load_pop909_piece(POP909_ROOT / "001", apply_sustain_pedal=True)

    # 001 有 0.0553s (40 ticks) 前导偏移，对齐前几乎为 0，对齐后 > 95%
    assert stats.beats_per_bar == 4
    assert stats.grid_fit_before < 0.05
    assert stats.grid_fit_after > 0.95
    assert 85.0 <= stats.inferred_bpm <= 95.0
    assert (aligned.time_signatures[0].numerator, aligned.time_signatures[0].denominator) == (4, 4)

    # 延音踏板展开应显著提升平均音符时值
    no_sus, _ = load_pop909_piece(POP909_ROOT / "001", apply_sustain_pedal=False)
    mean_on = sum(n.duration for n in aligned.notes) / len(aligned.notes)
    mean_off = sum(n.duration for n in no_sus.notes) / len(no_sus.notes)
    assert mean_on > mean_off * 1.2

    # 206 词表无损往返
    norm, _ = normalize_piece(aligned, target_ppq=480, steps_per_beat=4)
    ids1 = tok.encode(norm)
    ids2 = tok.encode(tok.decode(ids1))
    assert ids1 == ids2


@pytest.mark.skipif(not (POP909_ROOT / "010").is_dir(), reason="未检测到本地 POP909 数据集")
def test_real_pop909_010_and_034_integration():
    tok = _build_206_tokenizer()

    # 010: 多段 tempo map + 1 拍弱起拍 + 4/4
    p10, st10 = load_pop909_piece(POP909_ROOT / "010")
    assert st10.beats_per_bar == 4
    assert st10.anacrusis_beats == 1
    assert st10.grid_fit_before < 0.05
    assert st10.grid_fit_after > 0.90
    assert p10.notes[0].start >= 0

    # 034: 真实 3/4 三拍子曲目
    p34, st34 = load_pop909_piece(POP909_ROOT / "034")
    assert st34.beats_per_bar == 3
    assert st34.grid_fit_after > 0.95
    norm34, _ = normalize_piece(p34, target_ppq=480, steps_per_beat=4)
    ids = tok.encode(norm34)
    assert tok.vocab.id("TimeSig_3_4") in ids
    assert tok.encode(tok.decode(ids)) == ids
