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
