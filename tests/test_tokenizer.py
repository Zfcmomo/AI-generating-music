"""tokenizer 与量化层：往返无损、词表自洽、边界情况。"""

from __future__ import annotations

import pytest

from musicgen.events import normalize_piece
from musicgen.midi_io import Note, Piece, TempoChange, TimeSignature
from musicgen.tokenizer import REMITokenizer, TSDTokenizer, Vocab


@pytest.mark.parametrize("factory", [REMITokenizer, TSDTokenizer])
def test_roundtrip_is_lossless(factory, normalized_pieces):
    tokenizer = factory()
    for piece in normalized_pieces:
        tokens = tokenizer.encode(piece)
        restored = tokenizer.decode(tokens)
        original = {(n.pitch, n.start, n.duration) for n in piece.notes}
        rebuilt = {(n.pitch, n.start, n.duration) for n in restored.notes}
        assert original == rebuilt, f"{piece.name} 往返丢失音符"


def test_vocab_is_consistent():
    tokenizer = REMITokenizer()
    vocab = tokenizer.vocab
    assert len(vocab.tokens) == len(set(vocab.tokens))
    assert len(vocab.tokens) == len(vocab.token_types)
    assert vocab.tokens[0] == "<pad>"
    assert vocab.id("<pad>") == vocab.pad_id == 0
    assert len(vocab.ids_of_type("pitch")) == 88
    assert vocab.id("Pitch_60") in vocab.ids_of_type("pitch")
    assert vocab.id("不存在的token") == vocab.id("<unk>")


def test_save_and_load_roundtrip(tmp_path):
    tokenizer = REMITokenizer()
    path = tokenizer.vocab.save(tmp_path / "vocab.json")
    loaded = Vocab.load(path)
    assert loaded.tokens == tokenizer.vocab.tokens
    assert loaded.token_types == tokenizer.vocab.token_types
    rebuilt = REMITokenizer(vocab=loaded)
    assert rebuilt.vocab.size == tokenizer.vocab.size


def test_encoding_requires_normalized_ppq(simple_piece):
    tokenizer = REMITokenizer()
    piece = Piece(notes=simple_piece.notes, ppq=192, tempos=simple_piece.tempos)
    with pytest.raises(ValueError):
        tokenizer.encode(piece)


def test_bar_token_position_invariant():
    """同一小节内的音符必须落在同一小节里：Bar 数量应等于最大小节号。"""
    ppq = 480
    step = ppq // 4
    notes = [
        Note(60, 0, step, 80),
        Note(62, 4 * step, step, 80),
        Note(64, 16 * step, step, 80),  # 第 1 小节（4/4 -> 16 格）
    ]
    piece = Piece(notes, ppq=ppq, tempos=[TempoChange(0, 500_000)], time_signatures=[TimeSignature(0, 4, 4)])
    tokenizer = REMITokenizer()
    tokens = [tokenizer.vocab.token(t) for t in tokenizer.encode(piece)]
    assert tokens.count("Bar") == 1
    # 第 0 格与第 16 格（下一小节起点）都是 Pos_0
    assert tokens.count("Pos_0") == 2
    assert tokens.count("Pos_4") == 1


def test_empty_piece_decodes_to_empty():
    tokenizer = REMITokenizer()
    piece = tokenizer.decode([tokenizer.vocab.bos_id, tokenizer.vocab.eos_id])
    assert piece.notes == []


def test_decode_respects_time_signature():
    """回归测试：截取的片段里没有 TimeSig token，必须由调用方传入，否则 2/4 会被当成 4/4。"""
    ppq = 480
    step = ppq // 4
    notes = [Note(60, i * 8 * step, step, 80) for i in range(4)]  # 每 8 格一个音（2/4 的一小节）
    tokenizer = REMITokenizer(use_tempo=False)
    tokens = tokenizer.encode(
        Piece(notes, ppq=ppq, tempos=[TempoChange(0, 500_000)], time_signatures=[TimeSignature(0, 2, 4)])
    )
    body = tokens[2:-1]  # 去掉 BOS + TimeSig 与 EOS，模拟「截取片段」
    default = tokenizer.decode(body)
    explicit = tokenizer.decode(body, time_signature=(2, 4))
    from musicgen.events import steps_per_bar

    assert steps_per_bar(default.time_signatures[0]) == 16
    assert steps_per_bar(explicit.time_signatures[0]) == 8
    # Bar token 是按小节长度解释的：把 2/4 的片段当成 4/4 解码，所有时间点会被拉长一倍
    assert explicit.duration_ticks == 3000
    assert default.duration_ticks == 5880
    assert explicit.time_signatures[0].numerator == 2


def test_normalize_removes_overlaps_and_duplicates():
    ppq = 480
    step = ppq // 4
    notes = [
        Note(60, 0, 4 * step, 80),
        Note(60, 0, 2 * step, 100),  # 同音重复 -> 合并
        Note(60, 2 * step, 4 * step, 80),  # 与第一个重叠 -> 截断
    ]
    piece = Piece(notes, ppq=ppq, tempos=[TempoChange(0, 500_000)], time_signatures=[TimeSignature(0, 4, 4)])
    normalized, report = normalize_piece(piece)
    assert report.merged_duplicates == 1
    assert report.truncated_overlaps == 1
    assert len(normalized.notes) == 2
    assert normalized.notes[0].start + normalized.notes[0].duration <= normalized.notes[1].start


def test_normalize_quantizes_to_grid():
    ppq = 480
    piece = Piece(
        notes=[Note(60, 37, 211, 80)],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    normalized, _ = normalize_piece(piece)
    step = normalized.ppq // 4
    assert normalized.notes[0].start % step == 0
    assert normalized.notes[0].duration % step == 0


def test_tsd_decode_respects_time_signature():
    ppq = 480
    step = ppq // 4
    piece = Piece(
        notes=[Note(60, 0, 2 * step, 80), Note(64, 4 * step, 2 * step, 80)],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 3, 4)],
    )
    tokenizer = TSDTokenizer()
    tokens = tokenizer.encode(piece)
    default = tokenizer.decode(tokens)
    explicit = tokenizer.decode(tokens, time_signature=(3, 4))
    assert (default.time_signatures[0].numerator, default.time_signatures[0].denominator) == (4, 4)
    assert (explicit.time_signatures[0].numerator, explicit.time_signatures[0].denominator) == (3, 4)


def test_baseline_generate_no_double_bos_and_forwards_steps_per_beat():
    import torch
    from musicgen.baselines import RandomModel
    from musicgen.config import SamplingConfig

    tokenizer = REMITokenizer(steps_per_beat=6)
    vocab = tokenizer.vocab
    model = RandomModel()
    prompt = [vocab.bos_id, vocab.id("Bar"), vocab.id("Pos_0")]
    out = model.generate(
        vocab,
        n_tokens=8,
        sampling=SamplingConfig(constrained=True, temperature=1.0),
        device=torch.device("cpu"),
        prompt=prompt,
        seed=42,
        steps_per_beat=6,
    )
    assert out[:3] == prompt
    assert out.count(vocab.bos_id) == 1
