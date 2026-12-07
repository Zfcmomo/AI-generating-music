"""节奏骨架解码：计划说什么，输出就必须是什么。

这些测试直接对应 ``reports/audit_20261116`` 里的发现：

- 音高槽里可能采到 ``Bar/Position/EOS`` → 用「极端偏向 Bar 的假模型」证明类型掩码有效；
- 强制 token 绕过语法检查 → 用一个故意非法的计划证明它会抛错；
- 旧实现把「模式重复 N 次」当「输出 N 小节」→ 4 小节模式 + 8 次 = 32 小节；
- 旧实现裁 prompt 来塞上下文 → 现在必须抛错；
- 前 128 token 停在 Pitch/Velocity → ``cut_prompt`` 必须切在完整小节边界上。
"""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from musicgen.config import Config, ModelConfig
from musicgen.generate import Generator
from musicgen.midi_io import Note, Piece, TempoChange, TimeSignature
from musicgen.model import TransformerLM
from musicgen.plan import (
    FORCE,
    PITCH,
    VELOCITY,
    build_rhythm_plan,
    cut_prompt,
    extract_pattern,
)
from musicgen.tokenizer import REMITokenizer


def _tiny_generator(vocab_size: int = 206, max_seq_len: int = 256) -> Generator:
    torch.manual_seed(0)
    model_cfg = ModelConfig(
        n_layers=1, n_heads=2, d_model=32, d_ff=64, dropout=0.0, max_seq_len=max_seq_len
    )
    model = TransformerLM(vocab_size=vocab_size, cfg=model_cfg)
    cfg = Config()
    cfg.model = model_cfg
    cfg.data.steps_per_beat = 4
    cfg.sampling.constrained = True
    return Generator(model, cfg, REMITokenizer())


class _BarLover(torch.nn.Module):
    """所有位置都极端偏向 ``Bar`` 的假模型。

    审计用同样的构造证明「音高槽里能采到 Bar」：如果解码路径只依赖
    ``Sampler.probs`` 的语法掩码，这个模型会把计划改写成一条又一条小节线。
    """

    def __init__(self, vocab_size: int, bar_id: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.bar_id = bar_id
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, idx, targets=None, past_kv=None, use_cache=False):
        batch, length = idx.shape
        logits = torch.zeros(batch, length, self.vocab_size, device=idx.device)
        logits[..., self.bar_id] = 50.0
        return logits, None, None


def _prompt_piece(bars: int = 2, signature=(4, 4)) -> Piece:
    """4/4、每小节 4 个位置：0(1 音)、4(1 音)、8(2 音)、12(1 音)。"""
    step = 120
    bar_steps = 16
    notes = []
    for bar in range(bars):
        base = bar * bar_steps * step
        notes.append(Note(60, base + 0 * step, 2 * step, 80))
        notes.append(Note(64, base + 4 * step, 2 * step, 80))
        notes.append(Note(67, base + 8 * step, 4 * step, 80))
        notes.append(Note(72, base + 8 * step, 4 * step, 80))
        notes.append(Note(65, base + 12 * step, 4 * step, 80))
    return Piece(
        notes=notes,
        ppq=480,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, signature[0], signature[1])],
    )


def _rhythm(piece: Piece, *, bar_steps: int, step_ticks: int, start_step: int = 0) -> Counter:
    """把 piece 的节奏变成可比较的多重集：((起点-起点偏移)/格, 时值/格)。"""
    return Counter(
        (note.start // step_ticks - start_step, note.duration // step_ticks) for note in piece.notes
    )


# ---------------------------------------------------------------------------
# 计划本身
# ---------------------------------------------------------------------------
def test_plan_bars_means_output_bars_not_repeats():
    """4 小节模式 + 「8」= 8 小节输出，而不是 32 小节。"""
    prompt = _prompt_piece(bars=4)
    plan = build_rhythm_plan(prompt, REMITokenizer().vocab, last_bars=4, output_bars=8)
    assert plan.bars == 8 and plan.pattern_bars == 4
    # 每小节 5 个音 → 40 个音；Bar 8 个 + Pos 32 个 + Dur 40 个 + 采样槽 80 个
    assert plan.n_notes == 40
    assert len(plan) == 8 + 32 + 40 + 80
    assert sum(1 for kind, _ in plan.steps if kind == FORCE) == 80
    assert sum(1 for kind, _ in plan.steps if kind == PITCH) == 40
    assert sum(1 for kind, _ in plan.steps if kind == VELOCITY) == 40


def test_plan_starts_every_bar_with_bar_token():
    """第一小节也必须以 Bar 开头，否则起点会退回 prompt 最后一小节。"""
    plan = build_rhythm_plan(_prompt_piece(), REMITokenizer().vocab, last_bars=1, output_bars=2)
    vocab = REMITokenizer().vocab
    assert plan.steps[0] == (FORCE, vocab.id("Bar"))
    bars = [i for i, (kind, value) in enumerate(plan.steps) if kind == FORCE and value == vocab.id("Bar")]
    assert len(bars) == 2


def test_plan_keeps_rest_bars():
    """休止小节保留为空小节（只有 Bar），不能被跳过。"""
    step = 120
    notes = [Note(60, 0, step, 80), Note(62, 4 * 16 * step, step, 80)]  # 第 0、4 小节有音
    prompt = Piece(
        notes=notes, ppq=480, tempos=[TempoChange(0, 500_000)], time_signatures=[TimeSignature(0, 4, 4)]
    )
    pattern, bar_steps, last_bar = extract_pattern(prompt, last_bars=5, steps_per_beat=4)
    assert bar_steps == 16 and last_bar == 4
    assert pattern[1] == [] and pattern[2] == [] and pattern[3] == []
    plan = build_rhythm_plan(prompt, REMITokenizer().vocab, last_bars=5, output_bars=5)
    assert plan.bars == 5 and plan.pattern_bars == 5
    assert plan.n_notes == 2


def test_plan_uses_real_meter():
    """3/4 的小节只有 12 格，位置与时值都要按真实拍号算。"""
    step = 120
    bar_steps = 12
    notes = []
    for bar in range(2):
        base = bar * bar_steps * step
        notes.append(Note(60, base + 0, step, 80))
        notes.append(Note(64, base + 4 * step, 2 * step, 80))
        notes.append(Note(67, base + 8 * step, 3 * step, 80))
    prompt = Piece(
        notes=notes, ppq=480, tempos=[TempoChange(0, 500_000)], time_signatures=[TimeSignature(0, 3, 4)]
    )
    pattern, bar_steps, _ = extract_pattern(prompt, last_bars=1, steps_per_beat=4)
    assert bar_steps == 12
    plan = build_rhythm_plan(prompt, REMITokenizer().vocab, last_bars=1, output_bars=2)
    assert plan.bar_steps == 12
    assert max(note.onset_step for note in plan.notes) < 2 * 12
    assert {note.onset_step % 12 for note in plan.notes} == {0, 4, 8}
    assert len(pattern) == 1


def test_chord_durations_follow_tokenizer_pitch_order():
    tokenizer = REMITokenizer()
    piece = Piece(notes=[Note(60, 0, 480, 80), Note(43, 0, 1440, 80), Note(50, 0, 1440, 80)])
    pattern, _, _ = extract_pattern(piece, last_bars=1)
    assert pattern == [[(0, [12, 12, 4])]]

    vocab = tokenizer.vocab
    encoded_durations = [
        token for token in tokenizer.encode(piece) if vocab.token_types[token] == "duration"
    ]
    plan = build_rhythm_plan(piece, vocab, last_bars=1, output_bars=2)
    assert [value for kind, value in plan.steps if kind == FORCE and
            vocab.token_types[value] == "duration"] == encoded_durations * 2


# ---------------------------------------------------------------------------
# prompt 切分
# ---------------------------------------------------------------------------
def test_cut_prompt_never_ends_mid_note():
    """前 128 token 常常停在 Pitch/Velocity；切分必须回到完整小节边界。"""
    tokenizer = REMITokenizer()
    piece = _prompt_piece(bars=4)
    tokens = tokenizer.encode(piece)
    # 故意找一个停在 Pitch 上的长度
    cut = cut_prompt(
        tokens, vocab=tokenizer.vocab, tokenizer=tokenizer, max_tokens=40, min_bars=1
    )
    last_kind = tokenizer.vocab.token_types[cut.tokens[-1]]
    assert last_kind in ("duration", "bar"), last_kind
    assert len(cut.tokens) <= 40
    assert cut.bars >= 1
    assert cut.end_step == cut.bars * cut.bar_steps


def test_cut_prompt_prefers_more_complete_bars():
    tokenizer = REMITokenizer()
    tokens = tokenizer.encode(_prompt_piece(bars=4))
    cut = cut_prompt(tokens, vocab=tokenizer.vocab, tokenizer=tokenizer, max_tokens=256)
    assert cut.bars == 4  # 4 小节都能放下时，取最多的完整小节


def test_cut_prompt_rejects_prompt_without_bar_boundary():
    tokenizer = REMITokenizer()
    tokens = [tokenizer.vocab.bos_id, tokenizer.vocab.id("Pos_0"), tokenizer.vocab.id("Pitch_60")]
    with pytest.raises(ValueError):
        cut_prompt(tokens, vocab=tokenizer.vocab, tokenizer=tokenizer)


# ---------------------------------------------------------------------------
# 解码：计划 = 输出
# ---------------------------------------------------------------------------
def test_output_matches_plan_exactly():
    tokenizer = REMITokenizer()
    prompt_piece = _prompt_piece(bars=2)
    plan = build_rhythm_plan(prompt_piece, tokenizer.vocab, last_bars=1, output_bars=2)
    generator = _tiny_generator(len(tokenizer.vocab))
    generated = generator.generate_with_plan(prompt=tokenizer.encode(prompt_piece), plan=plan, seed=0)

    piece = tokenizer.decode(generated, time_signature=(4, 4), start_bar=2 - 1)
    step = 480 // 4
    actual = _rhythm(piece, bar_steps=16, step_ticks=step, start_step=2 * 16)
    expected = Counter((note.onset_step, note.duration_steps) for note in plan.notes)
    assert actual == expected


def test_bar_loving_model_cannot_break_the_plan():
    """假模型把 Bar 的 logit 顶到 50，输出节奏仍必须等于计划。"""
    tokenizer = REMITokenizer()
    prompt_piece = _prompt_piece(bars=2)
    plan = build_rhythm_plan(prompt_piece, tokenizer.vocab, last_bars=1, output_bars=2)
    generator = _tiny_generator(len(tokenizer.vocab))
    generator.model = _BarLover(len(tokenizer.vocab), tokenizer.vocab.id("Bar"))

    generated = generator.generate_with_plan(prompt=tokenizer.encode(prompt_piece), plan=plan, seed=3)
    piece = tokenizer.decode(generated, time_signature=(4, 4), start_bar=1)
    step = 480 // 4
    actual = _rhythm(piece, bar_steps=16, step_ticks=step, start_step=2 * 16)
    expected = Counter((note.onset_step, note.duration_steps) for note in plan.notes)
    assert actual == expected, f"计划被采样器改写了：{actual}"


def test_plan_reserves_legal_higher_pitches_for_chord():
    generator = _tiny_generator(len(REMITokenizer().vocab))
    vocab = generator.vocab
    piece = Piece(notes=[Note(pitch, 0, 120, 80) for pitch in (43, 50, 60)])
    plan = build_rhythm_plan(piece, vocab, last_bars=1, output_bars=1)
    generator.model = _BarLover(len(vocab), vocab.id("Pitch_108"))
    generator.cfg.sampling.top_k = 1
    # The middle of the highest three pitches is still sounding at the seam.
    prompt = [vocab.id(name) for name in ("Pos_15", "Pitch_107", "Vel_4", "Dur_2")]

    generated = generator.generate_with_plan(prompt=prompt, plan=plan, seed=3)
    pitches = [vocab.token(token) for token in generated if vocab.token_types[token] == "pitch"]
    assert len(pitches) == 3
    assert pitches[-1] == "Pitch_108"
    assert "Pitch_107" not in pitches
    assert pitches == sorted(set(pitches), key=lambda token: int(token.split("_")[1]))


def test_plan_keeps_meter_without_a_timesig_token():
    tokenizer = REMITokenizer(use_timesig=False)
    piece = Piece(
        notes=[Note(60, 20 * 120, 120, 80)], time_signatures=[TimeSignature(0, 12, 8)]
    )
    vocab = tokenizer.vocab
    generator = _tiny_generator(len(vocab))
    generator.tokenizer = tokenizer
    plan = build_rhythm_plan(piece, vocab, last_bars=1, output_bars=1)

    generated = generator.generate_with_plan(prompt=tokenizer.encode(piece), plan=plan, seed=3)
    assert generated[:2] == [vocab.id("Bar"), vocab.id("Pos_20")]


def test_no_duplicate_onset_pitch():
    tokenizer = REMITokenizer()
    prompt_piece = _prompt_piece(bars=2)
    plan = build_rhythm_plan(prompt_piece, tokenizer.vocab, last_bars=2, output_bars=4)
    generator = _tiny_generator(len(tokenizer.vocab))
    generated = generator.generate_with_plan(prompt=tokenizer.encode(prompt_piece), plan=plan, seed=11)
    piece = tokenizer.decode(generated, time_signature=(4, 4), start_bar=1)
    seen = Counter((note.start, note.pitch) for note in piece.notes)
    duplicates = {k: v for k, v in seen.items() if v > 1}
    assert not duplicates, duplicates


def test_pitch_sample_stays_in_pitch_type():
    """音高槽里抽到的 token 必须全部是 Pitch。"""
    tokenizer = REMITokenizer()
    plan = build_rhythm_plan(_prompt_piece(), tokenizer.vocab, last_bars=1, output_bars=1)
    generator = _tiny_generator(len(tokenizer.vocab))
    generated = generator.generate_with_plan(
        prompt=tokenizer.encode(_prompt_piece()), plan=plan, seed=5
    )
    vocab = tokenizer.vocab
    kinds = [vocab.token_types[t] for t in generated]
    assert kinds.count("pitch") == plan.n_notes
    assert kinds.count("bar") == 1
    assert set(kinds) <= {"bar", "position", "pitch", "velocity", "duration"}


def test_illegal_forced_token_raises():
    """强制 token 也要过语法检查：prompt 停在位置 12，计划却要求 Pos_0。"""
    tokenizer = REMITokenizer()
    prompt_piece = _prompt_piece(bars=2)
    vocab = tokenizer.vocab
    bad_plan = type(build_rhythm_plan(prompt_piece, vocab, last_bars=1, output_bars=1))(
        steps=((FORCE, vocab.id("Pos_0")),),
        notes=(),
        bars=1,
        pattern_bars=1,
        bar_steps=16,
    )
    generator = _tiny_generator(len(vocab))
    with pytest.raises(ValueError, match="不允许"):
        generator.generate_with_plan(prompt=tokenizer.encode(prompt_piece), plan=bad_plan)


def test_budget_overflow_raises_instead_of_trimming_prompt():
    """装不下就报错；绝不允许悄悄把 prompt 裁成 10 个 token。"""
    tokenizer = REMITokenizer()
    generator = _tiny_generator(len(tokenizer.vocab), max_seq_len=64)
    prompt = tokenizer.encode(_prompt_piece(bars=2))
    plan = build_rhythm_plan(_prompt_piece(bars=2), tokenizer.vocab, last_bars=1, output_bars=4)
    with pytest.raises(ValueError, match="上下文装不下"):
        generator.generate_with_plan(prompt=prompt, plan=plan)


def test_same_pitch_not_retriggered_while_sounding():
    """同音高在还响着的时候不能再起音：MIDI 表达不了两个重叠的同音高音符。

    不拦这一条，写盘再读回来会把两个音的时值互换（实测让骨架输出与计划不一致）。
    """
    from musicgen.sampling import REMIStateMachine

    tokenizer = REMITokenizer()
    vocab = tokenizer.vocab
    machine = REMIStateMachine(vocab, steps_per_beat=4)
    for name in ("Bar", "Pos_0", "Pitch_60", "Vel_3", "Dur_8", "Pos_4"):
        machine.observe(vocab.id(name))
    mask = machine.allowed_mask(torch.device("cpu"))
    assert mask is not None
    assert not bool(mask[vocab.id("Pitch_60")])  # 0+8 还没结束
    assert bool(mask[vocab.id("Pitch_61")])

    machine.observe(vocab.id("Pos_8"))  # 恰好到达结束点，可以重新起音
    later = machine.allowed_mask(torch.device("cpu"))
    assert bool(later[vocab.id("Pitch_60")])


def test_two_models_produce_identical_rhythm():
    tokenizer = REMITokenizer()
    prompt_piece = _prompt_piece(bars=2)
    prompt = tokenizer.encode(prompt_piece)
    plan = build_rhythm_plan(prompt_piece, tokenizer.vocab, last_bars=1, output_bars=2)
    rhythms = []
    for seed_model in (0, 1):
        generator = _tiny_generator(len(tokenizer.vocab))
        with torch.no_grad():
            for parameter in generator.model.parameters():
                parameter.add_(0.01 * seed_model)
        generated = generator.generate_with_plan(prompt=prompt, plan=plan, seed=7)
        piece = tokenizer.decode(generated, time_signature=(4, 4), start_bar=1)
        rhythms.append(_rhythm(piece, bar_steps=16, step_ticks=120, start_step=32))
    assert rhythms[0] == rhythms[1]
