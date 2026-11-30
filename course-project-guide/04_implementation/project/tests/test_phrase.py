"""Boundary, pairing, rest and budget checks for the new experimental decoder."""
import pytest
import torch

from musicgen.phrase import generate_segmented
from musicgen.plan import build_rhythm_plan
from test_rhythm_plan import _tiny_generator, _prompt_piece, _BarLover


def setup_case():
    g = _tiny_generator(max_seq_len=512)
    prompt = g.tokenizer.encode(_prompt_piece())
    plan = build_rhythm_plan(_prompt_piece(), g.vocab, last_bars=2,
                             output_bars=2, end_bar=1)
    return g, prompt, plan


def test_segmented_prefix_is_identical_and_empty_tail_bars_are_kept():
    g, prompt, plan = setup_case()
    g.model = _BarLover(len(g.vocab), g.vocab.id('Bar'))
    prefix = g.generate_with_plan(prompt=prompt, plan=plan, seed=42)
    result = generate_segmented(g, prompt, plan, seed=42)
    assert result[:len(prefix)] == prefix
    assert result[len(prefix):] == [g.vocab.id('Bar'), g.vocab.id('Bar')]
    assert result.count(g.vocab.id('Bar')) == 4
    assert g.vocab.eos_id not in result
    assert g.last_run['end_reason'] == 'next_bar_boundary'


class _NeverEnds(torch.nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.vocab = vocab

    def forward(self, idx, targets=None, past_kv=None, use_cache=False):
        logits = torch.zeros(1, idx.shape[1], len(self.vocab), device=idx.device)
        logits[..., self.vocab.id('Bar')] = -1000
        logits[..., self.vocab.eos_id] = 1000  # must be masked, not early success
        return logits, None, None


def test_context_exhaustion_is_failure_not_shortened_phrase():
    g, prompt, plan = setup_case()
    g.model = _NeverEnds(g.vocab)
    g.cfg.model.max_seq_len = len(prompt) + len(plan) + 12
    with pytest.raises(ValueError, match='Context exhausted'):
        generate_segmented(g, prompt, plan)


def test_rejects_no_free_part_and_disabled_grammar():
    g, prompt, plan = setup_case()
    with pytest.raises(ValueError, match='prefix bars'):
        generate_segmented(g, prompt, plan, output_bars=2)
    g.cfg.sampling.constrained = False
    with pytest.raises(ValueError, match='grammar'):
        generate_segmented(g, prompt, plan)


def test_density_cap_completes_notes_and_stops_unbounded_note_model():
    g, prompt, plan = setup_case()
    g.model = _NeverEnds(g.vocab)
    result = generate_segmented(g, prompt, plan, max_notes_per_free_bar=3)
    prefix = g.generate_with_plan(prompt=prompt, plan=plan, seed=1337)
    assert result[:len(prefix)] == prefix
    free = result[len(prefix):]
    assert free.count(g.vocab.id('Bar')) == 2
    assert sum(g.vocab.token_types[t] == 'pitch' for t in free) == 6
    assert sum(g.vocab.token_types[t] == 'duration' for t in free) == 6
    assert g.vocab.token_types[free[-1]] == 'duration'


def test_zero_cap_keeps_rest_without_inventing_notes():
    g, prompt, plan = setup_case()
    g.model = _NeverEnds(g.vocab)
    result = generate_segmented(g, prompt, plan, max_notes_per_free_bar=0)
    assert result[len(plan):] == [g.vocab.id('Bar'), g.vocab.id('Bar')]


def test_negative_cap_rejected():
    g, prompt, plan = setup_case()
    with pytest.raises(ValueError, match='nonnegative'):
        generate_segmented(g, prompt, plan, max_notes_per_free_bar=-1)
