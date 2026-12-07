"""对齐与公平性：这两类错误不会被「输出等于计划」的测试发现。

对应 2026-11-17 审计的四条：

1. 自由续写若先写旧小节，片段解码会把它整体搬到下一小节（时间轴不一致）；
2. 两侧共同前奏被各自归一化 → 响度差最多 8.77 dB；
3. 试听切窗用了「最后音结束」而不是「小节边界」（最多偏 1.32 秒）；
4. 骨架取源漏掉末尾空小节（``ff8-lfp`` 相位偏一小节）。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from musicgen.audio import apply_gain, render_piece, shared_peak
from musicgen.config import Config, ModelConfig
from musicgen.generate import Generator, cut_prompt
from musicgen.midi_io import Note, Piece, TempoChange, TimeSignature
from musicgen.model import TransformerLM
from musicgen.plan import build_rhythm_plan, extract_pattern
from musicgen.tokenizer import REMITokenizer


def _model_cfg(max_seq_len: int = 256) -> ModelConfig:
    return ModelConfig(
        n_layers=1, n_heads=2, d_model=32, d_ff=64, dropout=0.0, max_seq_len=max_seq_len
    )


def _generator(max_seq_len: int = 256) -> Generator:
    torch.manual_seed(0)
    model_cfg = _model_cfg(max_seq_len)
    cfg = Config()
    cfg.model = model_cfg
    cfg.data.steps_per_beat = 4
    cfg.sampling.constrained = True
    tokenizer = REMITokenizer()
    return Generator(TransformerLM(vocab_size=len(tokenizer.vocab), cfg=model_cfg), cfg, tokenizer)


class _PosLover(TransformerLM):
    """极端偏向 Pos_0 的假模型：用来验证「强制进入下一小节」真的生效。

    继承真模型，这样 ``generate``（带 KV cache 与约束采样）仍然是同一条代码路径，
    只把 logits 改掉。
    """

    def __init__(self, vocab_size: int, pos_id: int, cfg: ModelConfig) -> None:
        super().__init__(vocab_size=vocab_size, cfg=cfg)
        self.pos_id = pos_id

    def forward(self, idx, targets=None, past_kv=None, use_cache=False, **kwargs):
        logits, loss, present = super().forward(idx, targets, past_kv, use_cache)
        logits = logits.clone()
        logits[..., self.pos_id] += 50.0
        return logits, loss, present


def _piece(bars: int = 2, *, last_bar_rest: bool = False, short_tail: bool = False) -> Piece:
    step = 120
    notes = []
    for bar in range(bars - (1 if last_bar_rest else 0)):
        base = bar * 16 * step
        notes.append(Note(60, base, 2 * step, 80))
        notes.append(Note(64, base + 4 * step, 2 * step, 80))
        if not (short_tail and bar == bars - 1):
            notes.append(Note(67, base + 8 * step, 4 * step, 80))
    return Piece(
        notes=notes,
        ppq=480,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )


# ---------------------------------------------------------------------------
# 1. 完整流解码 vs 片段拼接
# ---------------------------------------------------------------------------
def test_continuation_inside_old_bar_is_rejected():
    """续写若还在 prompt 最后一小节里，不允许被悄悄搬到下一小节。"""
    tokenizer = REMITokenizer()
    vocab = tokenizer.vocab
    prompt_piece = _piece(2)
    prompt = tokenizer.encode(prompt_piece)
    inside_old_bar = [vocab.id("Pos_0"), vocab.id("Pitch_70"), vocab.id("Vel_3"), vocab.id("Dur_2")]
    generator = _generator()
    with pytest.raises(ValueError, match="属于 prompt 的最后一小节"):
        generator.continuation_piece(inside_old_bar, prompt_bars=2)

    # 同一个流按完整序列解码时，这个音**确实**落在旧小节（第 1 小节），不是第 2 小节
    full = generator.full_piece(prompt, inside_old_bar, time_signature=(4, 4))
    new_notes = [n for n in full.notes if n.pitch == 70]
    assert new_notes and new_notes[0].start // 120 // 16 == 1


def test_full_decode_equals_prompt_plus_fragment():
    tokenizer = REMITokenizer()
    vocab = tokenizer.vocab
    prompt_piece = _piece(2)
    prompt = tokenizer.encode(prompt_piece)
    generated = [
        vocab.id("Bar"),
        vocab.id("Pos_0"),
        vocab.id("Pitch_72"),
        vocab.id("Vel_4"),
        vocab.id("Dur_4"),
        vocab.id("Pos_4"),
        vocab.id("Pitch_74"),
        vocab.id("Vel_4"),
        vocab.id("Dur_2"),
    ]
    generator = _generator()
    full = generator.full_piece(prompt, generated, time_signature=(4, 4))
    cont = generator.continuation_piece(generated, prompt_bars=2)
    # 比较基准必须用**解码后**的 prompt（力度是按 bin 量化过的，原 Piece 的 80 会被还原成 bin 中心）
    prompt_decoded = tokenizer.decode(prompt, time_signature=(4, 4), default_bpm=120.0)
    merged = sorted(
        (n.start, n.pitch, n.duration, n.velocity) for n in list(prompt_decoded.notes) + list(cont.notes)
    )
    assert sorted((n.start, n.pitch, n.duration, n.velocity) for n in full.notes) == merged
    assert min(n.start for n in cont.notes) >= 2 * 16 * 120


def test_forced_first_token_enters_next_bar():
    """假模型极想写 Pos_0：强制 Bar 之后，新音必须落在下一小节。"""
    tokenizer = REMITokenizer()
    vocab = tokenizer.vocab
    prompt_piece = _piece(2)
    prompt = tokenizer.encode(prompt_piece)
    generator = _generator()
    generator.model = _PosLover(len(vocab), vocab.id("Pos_0"), _model_cfg())
    generated = generator.generate_continuation(
        prompt=prompt, n_tokens=12, seed=0, eos=False, first_token=vocab.id("Bar")
    )
    assert generated[0] == vocab.id("Bar")
    cont = generator.continuation_piece(generated, prompt_bars=2)
    assert cont.notes and min(n.start for n in cont.notes) >= 2 * 16 * 120


@pytest.mark.parametrize(("signature", "bar_steps"), [((2, 4), 8), ((3, 4), 12), ((12, 8), 24)])
def test_trimmed_prompt_preserves_meter_and_generation_budget(signature, bar_steps):
    generator = _generator(max_seq_len=16)
    vocab = generator.vocab
    generator.model = _PosLover(len(vocab), vocab.id(f"Pos_{bar_steps}"), generator.cfg.model)
    tempo = vocab.ids_of_type("tempo")[0]
    meter = vocab.id(f"TimeSig_{signature[0]}_{signature[1]}")
    note = [vocab.id(name) for name in ("Pos_0", "Pitch_60", "Vel_4", "Dur_2")]
    prompt = [vocab.bos_id, tempo, meter] + note * 5 + [vocab.id("Bar")]

    generated = generator.generate(prompt=prompt, n_tokens=4, seed=5, eos=False)

    assert generated[:3] == [vocab.bos_id, meter, tempo]
    assert generated[:12] == [vocab.bos_id, meter, tempo] + prompt[-9:]
    assert len(generated) == 16
    assert generator.last_run["prompt_dropped"] == len(prompt) - 12
    assert all(
        int(vocab.token(token).split("_")[1]) < bar_steps
        for token in generated[12:] if vocab.token_types[token] == "position"
    )


def test_untrimmed_prompt_bos_does_not_count_as_dropped():
    generator = _generator()
    prompt = generator.tokenizer.encode(_piece())
    generator.generate(prompt=prompt, n_tokens=1, seed=5)
    assert generator.last_run["prompt_dropped"] == 0
    assert generator.last_run["prompt_used"] == len(prompt)


# ---------------------------------------------------------------------------
# 2. 共同前奏响度
# ---------------------------------------------------------------------------
def test_shared_gain_keeps_common_prompt_identical():
    prompt_piece = _piece(2)
    quiet = Piece(
        notes=list(prompt_piece.notes) + [Note(72, 2 * 16 * 120, 240, 20)],
        ppq=480,
        tempos=prompt_piece.tempos,
        time_signatures=prompt_piece.time_signatures,
    )
    loud = Piece(
        notes=list(prompt_piece.notes)
        + [Note(72, i * 120, 120, 120) for i in range(2 * 16, 3 * 16)],
        ppq=480,
        tempos=prompt_piece.tempos,
        time_signatures=prompt_piece.time_signatures,
    )
    raw_quiet = render_piece(quiet, normalize=False)
    raw_loud = render_piece(loud, normalize=False)
    # 各自归一化的旧做法：共同前奏会被缩放成不同的幅度
    seam = int(2 * 2.0 * 22050)  # 2 小节 @120 BPM = 4 秒
    assert not np.allclose(render_piece(quiet)[:seam], render_piece(loud)[:seam], atol=1e-4)
    peak = shared_peak([raw_quiet, raw_loud])
    a = apply_gain(raw_quiet, peak, fade=False)
    b = apply_gain(raw_loud, peak, fade=False)
    end = min(len(a), len(b), seam) - 500
    assert end > 0
    assert np.allclose(a[:end], b[:end], atol=1e-6)


# ---------------------------------------------------------------------------
# 3. 切窗用小节边界，而不是最后音结束
# ---------------------------------------------------------------------------
def test_boundary_seconds_differs_from_last_note():
    tokenizer = REMITokenizer()
    piece = _piece(2, short_tail=True)  # 最后一小节没有 pos8 的长音 → 最后音结束早于小节线
    tokens = tokenizer.encode(piece)
    cut = cut_prompt(
        tokens, vocab=tokenizer.vocab, tokenizer=tokenizer, time_signature=(4, 4),
        default_bpm=120.0, max_tokens=320, min_bars=1, prefer_seconds=100.0,
    )
    assert cut.bars == 2
    assert cut.boundary_seconds == pytest.approx(2 * 2.0)  # 120 BPM 4/4：每小节 2 秒
    assert cut.last_note_seconds < cut.boundary_seconds


# ---------------------------------------------------------------------------
# 4. 末尾空小节
# ---------------------------------------------------------------------------
def test_pattern_includes_trailing_rest_bar():
    """窗口必须用「已知小节边界」，否则末尾休止会把模式相位挪一小节（ff8-lfp）。"""
    tokenizer = REMITokenizer()
    vocab = tokenizer.vocab
    step = 120
    notes = []
    for bar in (0, 1):
        base = bar * 16 * step
        notes += [Note(60, base, 2 * step, 80), Note(64, base + 8 * step, 4 * step, 80)]
    base = 3 * 16 * step  # 第 2 小节整小节休止，第 3 小节再进来
    notes += [Note(67, base, 2 * step, 80)]
    piece = Piece(
        notes=notes, ppq=480, tempos=[TempoChange(0, 500_000)], time_signatures=[TimeSignature(0, 4, 4)]
    )
    cut = cut_prompt(
        tokenizer.encode(piece), vocab=vocab, tokenizer=tokenizer, time_signature=(4, 4),
        default_bpm=120.0, max_tokens=320, min_bars=1, prefer_seconds=6.0,
    )
    assert cut.bars == 3, cut.bars  # 第 0/1 小节有音、第 2 小节休止
    pattern, bar_steps, end_bar = extract_pattern(cut.piece, last_bars=2, end_bar=cut.bars - 1)
    assert end_bar == 2 and bar_steps == 16
    assert pattern[0], "倒数第二小节（第 1 小节）有音"
    assert pattern[1] == [], "最后一个小节是休止，必须保留为空小节"

    plan = build_rhythm_plan(cut.piece, vocab, last_bars=2, output_bars=4, end_bar=cut.bars - 1)
    first_bar = [n for n in plan.notes if n.onset_step < 16]
    second_bar = [n for n in plan.notes if 16 <= n.onset_step < 32]
    assert first_bar, "计划第一小节应来自 prompt 倒数第二小节（有音）"
    assert second_bar == [], "计划第二小节应来自 prompt 最后一小节（休止）"

    # 不传 end_bar 的旧行为会把窗口整体前移一小节
    naive, _, _ = extract_pattern(cut.piece, last_bars=2)
    assert naive[1] != []
