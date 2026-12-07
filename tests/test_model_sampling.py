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
