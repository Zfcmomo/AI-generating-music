"""模型与采样器：形状、KV cache 一致性、语法约束的有效性。"""

from __future__ import annotations

import math

import pytest
import torch

from musicgen.config import ModelConfig, SamplingConfig
from musicgen.model import TransformerLM, build_model, count_parameters
from musicgen.sampling import REMIStateMachine, Sampler
from musicgen.tokenizer import REMITokenizer


@pytest.fixture(scope="module")
def tiny_model() -> TransformerLM:
    torch.manual_seed(0)
    cfg = ModelConfig(n_layers=2, n_heads=2, d_model=32, d_ff=64, dropout=0.0, max_seq_len=32)
    return TransformerLM(vocab_size=64, cfg=cfg)


def test_forward_shapes_and_loss(tiny_model):
    x = torch.randint(0, 64, (2, 8))
    logits, loss, cache = tiny_model(x, targets=x)
    assert logits.shape == (2, 8, 64)
    assert loss is not None and math.isfinite(float(loss))
    assert cache is None
    logits, _, cache = tiny_model(x, use_cache=True)
    assert len(cache) == 2
    assert cache[0][0].shape == (2, 2, 8, 16)  # head_dim = 32/2


def test_parameter_count_and_weight_tying():
    cfg = ModelConfig(n_layers=1, n_heads=2, d_model=32, d_ff=64, tie_embeddings=True)
    model = build_model(50, cfg)
    assert model.lm_head.weight is model.tok_emb.weight
    assert count_parameters(model) > 0


def test_loss_weight_masks_types(tiny_model):
    """按 token 类型屏蔽损失：全 1 权重应等于普通损失，部分 0 会改变数值。"""
    x = torch.randint(1, 64, (2, 8))
    with torch.no_grad():
        _, base, _ = tiny_model(x, targets=x)
        ones = torch.ones(64)
        _, same, _ = tiny_model(x, targets=x, loss_weight=torch.ones_like(x, dtype=torch.float32))
        partial = torch.ones(64)
        partial[:32] = 0.0
        _, masked, _ = tiny_model(x, targets=x, loss_weight=partial[x])
        zeros = torch.zeros(64)
        _, zeroed, _ = tiny_model(x, targets=x, loss_weight=zeros[x])
    assert torch.allclose(base, same, atol=1e-5)
    assert not torch.allclose(base, masked, atol=1e-4)
    assert float(zeroed) < 1e-4


def test_kv_cache_matches_full_forward(tiny_model):
    """增量解码必须与整段前向数值一致，否则生成质量会莫名其妙地差。"""
    tiny_model.eval()
    x = torch.randint(1, 64, (1, 10))
    with torch.no_grad():
        full, _, _ = tiny_model(x)
        past = None
        for i in range(x.shape[1]):
            out, _, past = tiny_model(x[:, i : i + 1], past_kv=past, use_cache=True)
        last = out[:, -1, :]
    assert torch.allclose(full[:, -1, :], last, atol=2e-4), (full[:, -1, :] - last).abs().max()


def test_seq_len_guard(tiny_model):
    with pytest.raises(ValueError):
        tiny_model(torch.zeros(1, 64, dtype=torch.long))


def test_cached_chunks_are_causal_and_extend_rope():
    cfg = ModelConfig(n_layers=1, n_heads=2, d_model=32, d_ff=64, dropout=0.0, max_seq_len=4)
    short = TransformerLM(64, cfg).eval()
    cfg = ModelConfig(n_layers=1, n_heads=2, d_model=32, d_ff=64, dropout=0.0, max_seq_len=8)
    reference = TransformerLM(64, cfg).eval()
    reference.load_state_dict(short.state_dict())
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    with torch.no_grad():
        full, _, _ = reference(tokens)
        _, _, past = short(tokens[:, :4], use_cache=True)
        chunk, _, present = short(tokens[:, 4:], past_kv=past, use_cache=True)
    torch.testing.assert_close(chunk, full[:, 4:], atol=2e-4, rtol=1e-4)
    assert present[0][0].size(-2) == 7


def test_generate_only_accepts_batches_with_stateless_sampling(tiny_model):
    class StatelessSampler:
        def probs(self, logits, generated):
            return logits.softmax(dim=-1)

    tokens = torch.ones(2, 3, dtype=torch.long)
    stateless = StatelessSampler()
    stateful = Sampler(SamplingConfig(), REMITokenizer().vocab)
    with pytest.raises(ValueError, match="single sequence"):
        tiny_model.generate(tokens, 1, stateful)
    with pytest.raises(ValueError, match="single sequence"):
        tiny_model.generate(tokens, 1, stateless, stop_tokens={1})
    assert tiny_model.generate(tokens, 1, stateless).shape == (2, 4)


def test_state_machine_prevents_time_regression():
    """同一小节内 Position 不能往回走（否则会造出时间倒流的音符）。"""
    vocab = REMITokenizer().vocab
    machine = REMIStateMachine(vocab)
    machine.observe(vocab.id("Pos_5"))
    mask = machine.allowed_mask(torch.device("cpu"))
    allowed_values = {
        machine.position_values[i] for i in mask.nonzero().flatten().tolist()
        if i in machine.position_values
    }
    assert allowed_values, "应当还有合法位置"
    assert min(allowed_values) > 5, allowed_values


def test_state_machine_prevents_duplicate_pitch_at_same_position():
    """同一位置不允许重复发同一个音高，避免出现完全相同的起点+音高事件。"""
    vocab = REMITokenizer().vocab
    machine = REMIStateMachine(vocab)
    machine.observe(vocab.id("Pos_3"))
    machine.observe(vocab.id("Pitch_60"))
    machine.observe(vocab.id("Vel_4"))
    machine.observe(vocab.id("Dur_2"))
    mask = machine.allowed_mask(torch.device("cpu"))
    assert not bool(mask[vocab.id("Pitch_60")]), "同一个音不应在同一位置重复"
    assert bool(mask[vocab.id("Pitch_64")]), "其他音高仍应可选"
    assert not bool(mask[vocab.id("Pitch_59")])


def test_ascending_pitch_falls_back_within_caller_mask():
    vocab = REMITokenizer().vocab
    sampler = Sampler(SamplingConfig(constrained=True), vocab)
    history = [vocab.id(name) for name in ("Pos_0", "Pitch_59", "Vel_4", "Dur_3",
                                          "Pitch_60", "Vel_4", "Dur_2")]
    for token in history:
        sampler.observe(token)
    allow = torch.zeros(len(vocab), dtype=torch.bool)
    allow[[vocab.id(f"Pitch_{pitch}") for pitch in (58, 59, 60)]] = True

    probs = sampler.probs(torch.zeros(1, len(vocab)), torch.tensor([history]), allow=allow)
    assert probs[0, vocab.id("Pitch_58")] == 1.0
    assert probs.count_nonzero() == 1


def test_sampler_reset_restores_configured_meter():
    vocab = REMITokenizer().vocab
    sampler = Sampler(SamplingConfig(constrained=True), vocab, time_signature=(3, 4))
    sampler.observe(vocab.id("TimeSig_4_4"))
    assert sampler.constraint.bar_steps == 16
    sampler.reset()
    sampler.observe(vocab.id("Bar"))
    mask = sampler.constraint.allowed_mask(torch.device("cpu"))
    assert sampler.constraint.bar_steps == 12
    assert mask[vocab.id("Pos_11")]
    assert not mask[vocab.id("Pos_12")]


def test_repetition_penalty_preserves_structure_and_toy_vocab_support():
    from musicgen.tokenizer import Vocab

    vocab = REMITokenizer().vocab
    cfg = SamplingConfig(constrained=False, top_k=0, top_p=1.0, temperature=1.0,
                         repetition_penalty=2.0, repetition_window=20)
    sampler = Sampler(cfg, vocab)
    repeated = [vocab.id("Pitch_60"), vocab.bos_id]
    repeated.extend(vocab.ids_of_type(kind)[0] for kind in
                    ("bar", "position", "velocity", "duration", "timesig", "tempo"))
    logits = torch.full((1, len(vocab)), 2.0)
    before = logits.softmax(dim=-1)
    after = sampler.probs(logits, torch.tensor([repeated]))
    expected_logits = logits.clone()
    expected_logits[0, repeated[0]] = 1.0
    torch.testing.assert_close(after, expected_logits.softmax(dim=-1))
    torch.testing.assert_close(logits.softmax(dim=-1), before)

    toy = Vocab()
    toy.add("A", "toy")
    toy.add("B", "toy")
    toy_logits = torch.full((1, len(toy)), 2.0)
    toy_probs = Sampler(cfg, toy).probs(toy_logits, torch.tensor([[toy.id("A")]]))
    assert toy_probs[0, toy.id("A")] < toy_probs[0, toy.id("B")]


def test_state_machine_forbids_orphan_duration():
    vocab = REMITokenizer().vocab
    machine = REMIStateMachine(vocab)
    start_mask = machine.allowed_mask(torch.device("cpu"))
    start_allowed = {vocab.token(i) for i in start_mask.nonzero().flatten().tolist()}
    assert not any(token.startswith("Dur_") for token in start_allowed)

    machine.observe(vocab.id("Pitch_60"))
    after_pitch = {vocab.token(i) for i in machine.allowed_mask(torch.device("cpu")).nonzero().flatten().tolist()}
    assert after_pitch and all(token.startswith("Vel_") for token in after_pitch)

    machine.observe(vocab.id("Vel_3"))
    after_velocity = {vocab.token(i) for i in machine.allowed_mask(torch.device("cpu")).nonzero().flatten().tolist()}
    assert after_velocity and all(token.startswith("Dur_") for token in after_velocity)
    assert "Dur_2" in after_velocity

    machine.observe(vocab.id("Dur_2"))
    after_duration = {vocab.token(i) for i in machine.allowed_mask(torch.device("cpu")).nonzero().flatten().tolist()}
    assert "Pitch_61" in after_duration and "Bar" in after_duration


def test_sampler_generates_valid_notes():
    """约束采样后解码出的音符必须都是合法的（时长 > 0，音高在钢琴范围内）。"""
    vocab = REMITokenizer().vocab
    cfg = SamplingConfig(temperature=1.0, top_k=20, top_p=1.0, constrained=True, repetition_penalty=1.0)
    sampler = Sampler(cfg, vocab)
    sampler.reset()
    torch.manual_seed(0)
    generated = [vocab.bos_id]
    sampler.observe(vocab.bos_id)
    for _ in range(400):
        logits = torch.randn(1, len(vocab))
        probs = sampler.probs(logits, torch.tensor([generated]))
        assert abs(float(probs.sum()) - 1.0) < 1e-4
        token = int(torch.multinomial(probs, 1).item())
        sampler.observe(token)
        generated.append(token)
    piece = REMITokenizer(vocab=vocab).decode(generated)
    assert piece.notes, "约束采样应当至少产生一些音符"
    for note in piece.notes:
        assert note.duration > 0
        assert 21 <= note.pitch <= 108


def test_top_k_and_top_p_shrink_support():
    vocab = REMITokenizer().vocab
    cfg = SamplingConfig(temperature=1.0, top_k=5, top_p=1.0, constrained=False, repetition_penalty=1.0)
    sampler = Sampler(cfg, vocab, constrained=False)
    logits = torch.randn(1, len(vocab))
    probs = sampler.probs(logits, torch.tensor([[vocab.bos_id]]))
    assert int((probs > 0).sum()) <= 5


def test_tsd_uses_its_own_machine():
    """TSD 词表必须用 TSD 状态机：Shift 要合法，否则所有音符会堆在同一时刻。"""
    from musicgen.sampling import TSDStateMachine
    from musicgen.tokenizer import TSDTokenizer

    vocab = TSDTokenizer().vocab
    sampler = Sampler(SamplingConfig(temperature=1.0), vocab)
    assert isinstance(sampler.constraint, TSDStateMachine)

    mask = sampler.constraint.allowed_mask(torch.device("cpu"))
    allowed = {vocab.token(i) for i in mask.nonzero().flatten().tolist()}
    assert any(t.startswith("Shift_") for t in allowed)
    assert any(t.startswith("Pitch_") for t in allowed)
    assert not any(t.startswith("Dur_") for t in allowed)


def test_tsd_constrained_sampling_advances_time():
    from musicgen.tokenizer import TSDTokenizer

    vocab = TSDTokenizer().vocab
    cfg = SamplingConfig(temperature=1.0, top_k=30, top_p=1.0, constrained=True, repetition_penalty=1.0)
    sampler = Sampler(cfg, vocab)
    sampler.reset()
    generated = [vocab.bos_id]
    sampler.observe(vocab.bos_id)
    torch.manual_seed(0)
    for _ in range(300):
        probs = sampler.probs(torch.randn(1, len(vocab)), torch.tensor([generated]))
        token = int(torch.multinomial(probs, 1).item())
        sampler.observe(token)
        generated.append(token)
    piece = TSDTokenizer(vocab=vocab).decode(generated)
    onsets = {note.start for note in piece.notes}
    assert len(onsets) > 3, "TSD 约束采样必须能推进时间轴"
    per_onset = max(len([n for n in piece.notes if n.start == o]) for o in onsets)
    assert per_onset < 20, f"同一时刻堆了 {per_onset} 个音"


def test_struct_temperature_equal_matches_none():
    """struct_temperature == temperature 在所有 REMI 状态与无约束模式下都应与 None 一致。"""
    vocab = REMITokenizer().vocab
    torch.manual_seed(42)
    logits = torch.randn(1, len(vocab)) * 1.5 + 0.7

    cfg_none = SamplingConfig(
        temperature=1.2, struct_temperature=None, top_k=0, top_p=1.0, repetition_penalty=1.0, constrained=True
    )
    cfg_eq = SamplingConfig(
        temperature=1.2, struct_temperature=1.2, top_k=0, top_p=1.0, repetition_penalty=1.0, constrained=True
    )

    transitions = [
        ("start", []),
        ("bar", [vocab.id("Bar")]),
        ("slot", [vocab.id("Bar"), vocab.id("Pos_0")]),
        ("pitch", [vocab.id("Bar"), vocab.id("Pos_0"), vocab.id("Pitch_60")]),
        ("velocity", [vocab.id("Bar"), vocab.id("Pos_0"), vocab.id("Pitch_60"), vocab.id("Vel_4")]),
    ]
    for expected_state, seq in transitions:
        s_none = Sampler(cfg_none, vocab)
        s_eq = Sampler(cfg_eq, vocab)
        for tok in seq:
            s_none.observe(tok)
            s_eq.observe(tok)
        assert s_none.constraint.state == expected_state
        gen = torch.tensor([[vocab.bos_id, *seq]])
        p_none = s_none.probs(logits, gen)
        p_eq = s_eq.probs(logits, gen)
        torch.testing.assert_close(p_none, p_eq, atol=1e-6, rtol=1e-5)

    # 无约束模式同样一致
    u_none = Sampler(SamplingConfig(temperature=1.2, struct_temperature=None, top_k=0, top_p=1.0, repetition_penalty=1.0, constrained=False), vocab)
    u_eq = Sampler(SamplingConfig(temperature=1.2, struct_temperature=1.2, top_k=0, top_p=1.0, repetition_penalty=1.0, constrained=False), vocab)
    gen0 = torch.tensor([[vocab.bos_id]])
    torch.testing.assert_close(u_none.probs(logits, gen0), u_eq.probs(logits, gen0), atol=1e-6, rtol=1e-5)


def test_struct_temperature_sharpens_structure_independently():
    """struct_temperature < temperature 锐化结构 token（Pos/Bar），同时保持 Pitch/Duration 条件分布不变。"""
    vocab = REMITokenizer().vocab
    torch.manual_seed(7)
    logits = torch.randn(1, len(vocab)) * 1.5

    cfg_base = SamplingConfig(
        temperature=1.2, struct_temperature=None, top_k=0, top_p=1.0, repetition_penalty=1.0, constrained=True
    )
    cfg_sharp = SamplingConfig(
        temperature=1.2, struct_temperature=0.4, top_k=0, top_p=1.0, repetition_penalty=1.0, constrained=True
    )

    s_base = Sampler(cfg_base, vocab)
    s_sharp = Sampler(cfg_sharp, vocab)

    # 校验缓存的结构掩码
    assert s_sharp._type_is_struct.dtype == torch.bool
    assert bool(s_sharp._type_is_struct[vocab.id("Bar")])
    assert bool(s_sharp._type_is_struct[vocab.id("Pos_0")])
    assert not bool(s_sharp._type_is_struct[vocab.id("Pitch_60")])
    assert not bool(s_sharp._type_is_struct[vocab.id("Dur_4")])
    assert not bool(s_sharp._type_is_struct[vocab.id("Vel_4")])

    # 1) BAR 状态：只允许结构 token，struct_temperature 更低应显著锐化峰值
    s_base.observe(vocab.id("Bar"))
    s_sharp.observe(vocab.id("Bar"))
    gen_bar = torch.tensor([[vocab.bos_id, vocab.id("Bar")]])
    p_bar_base = s_base.probs(logits, gen_bar)
    p_bar_sharp = s_sharp.probs(logits, gen_bar)
    assert float(p_bar_sharp.max()) > float(p_bar_base.max())

    # 2) SLOT 状态：结构子集条件分布应被锐化，而 Pitch 子集条件分布与 base 完全一致
    s_base.observe(vocab.id("Pos_0"))
    s_sharp.observe(vocab.id("Pos_0"))
    gen_slot = torch.tensor([[vocab.bos_id, vocab.id("Bar"), vocab.id("Pos_0")]])
    p_slot_base = s_base.probs(logits, gen_slot)[0]
    p_slot_sharp = s_sharp.probs(logits, gen_slot)[0]

    pitch_mask = torch.tensor([t == "pitch" for t in vocab.token_types], dtype=torch.bool)
    struct_mask = s_sharp._type_is_struct
    cond_pitch_base = p_slot_base[pitch_mask] / p_slot_base[pitch_mask].sum()
    cond_pitch_sharp = p_slot_sharp[pitch_mask] / p_slot_sharp[pitch_mask].sum()
    torch.testing.assert_close(cond_pitch_sharp, cond_pitch_base, atol=1e-6, rtol=1e-5)

    cond_struct_base = p_slot_base[struct_mask] / p_slot_base[struct_mask].sum()
    cond_struct_sharp = p_slot_sharp[struct_mask] / p_slot_sharp[struct_mask].sum()
    assert float(cond_struct_sharp.max()) > float(cond_struct_base.max())

    # 3) PITCH / VELOCITY 状态（只合法 Velocity / Duration）：完全由 temperature 控制，与 base 一致
    s_base.observe(vocab.id("Pitch_60"))
    s_sharp.observe(vocab.id("Pitch_60"))
    gen_pitch = torch.tensor([[vocab.bos_id, vocab.id("Bar"), vocab.id("Pos_0"), vocab.id("Pitch_60")]])
    torch.testing.assert_close(s_sharp.probs(logits, gen_pitch), s_base.probs(logits, gen_pitch), atol=1e-6, rtol=1e-5)

    s_base.observe(vocab.id("Vel_4"))
    s_sharp.observe(vocab.id("Vel_4"))
    gen_vel = torch.tensor([[vocab.bos_id, vocab.id("Bar"), vocab.id("Pos_0"), vocab.id("Pitch_60"), vocab.id("Vel_4")]])
    torch.testing.assert_close(s_sharp.probs(logits, gen_vel), s_base.probs(logits, gen_vel), atol=1e-6, rtol=1e-5)


def test_stop_at_bar_after_ends_cleanly_at_bar_boundary():
    """stop_at_bar_after 在达到阈值后的第一个 Bar 处优雅停机，不保留尾部空 Bar 或半截音符。"""
    from musicgen.config import Config
    from musicgen.generate import Generator

    tokenizer = REMITokenizer()
    vocab = tokenizer.vocab
    torch.manual_seed(0)
    model_cfg = ModelConfig(
        n_layers=1, n_heads=2, d_model=32, d_ff=64, dropout=0.0, max_seq_len=256, tie_embeddings=False
    )
    cfg = Config()
    cfg.model = model_cfg
    cfg.data.steps_per_beat = 4
    cfg.sampling = SamplingConfig(temperature=1.0, top_k=20, top_p=0.95, repetition_penalty=1.0, constrained=True)
    model = TransformerLM(len(vocab), model_cfg)
    with torch.no_grad():
        model.tok_emb.weight[:, 0] = 1.0
        model.lm_head.weight[:, 0] = 0.0
        model.lm_head.weight[vocab.id("Bar"), 0] = 3.0
        for pos in (0, 8):
            model.lm_head.weight[vocab.id(f"Pos_{pos}"), 0] = 3.5
        for pitch in (60, 64, 67):
            model.lm_head.weight[vocab.id(f"Pitch_{pitch}"), 0] = 2.5
        model.lm_head.weight[vocab.id("Dur_4"), 0] = 3.0

    generator = Generator(model, cfg, tokenizer)
    prompt = [
        vocab.bos_id,
        vocab.id("TimeSig_4_4"),
        vocab.id("Bar"),
        vocab.id("Pos_0"),
        vocab.id("Pitch_60"),
        vocab.id("Vel_4"),
        vocab.id("Dur_4"),
    ]
    bar_id = vocab.id("Bar")
    unbounded = generator.generate_continuation(
        prompt=prompt, n_tokens=120, seed=11, eos=False, first_token=bar_id
    )
    stopped = generator.generate_continuation(
        prompt=prompt, n_tokens=120, seed=11, eos=False, first_token=bar_id, stop_at_bar_after=20
    )

    assert 20 <= len(stopped) < len(unbounded)
    assert stopped == unbounded[: len(stopped)]
    assert unbounded[len(stopped)] == bar_id, "停机处恰好是模型即将发出的下一个 Bar"
    assert stopped[-1] != bar_id, "不应追加尾部空 Bar"
    assert vocab.token_types[stopped[-1]] not in ("pitch", "velocity"), "不应截断在半截音符上"

    cont_piece = generator.continuation_piece(stopped, prompt_bars=1)
    assert cont_piece.notes, "截断后的续写应包含完整音符"
