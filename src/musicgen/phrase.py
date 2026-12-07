"""Experimental four-bar continuation; frozen v4 generation stays unchanged."""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from .generate import Generator, _as_prompt
from .plan import RhythmPlan
from .sampling import Sampler


def generate_segmented(
    generator: Generator,
    prompt: Sequence[int],
    prefix_plan: RhythmPlan,
    *,
    output_bars: int = 4,
    seed: int = 1337,
    max_notes_per_free_bar: Optional[int] = None,
) -> list[int]:
    """Force the prefix plan, then sample rhythm until the next outer bar boundary.

    A boundary, rather than a last note, defines completion. Empty bars are valid.
    EOS is masked in the free phase. Context exhaustion is a recorded failure,
    never permission to truncate a note, discard the prompt, or extend the window.
    The unchanged plan generator ensures an identical prefix to the paired baseline.
    """
    if not 0 < prefix_plan.bars < output_bars:
        raise ValueError("Require 0 < prefix bars < output bars")
    if max_notes_per_free_bar is not None and (
        not isinstance(max_notes_per_free_bar, int) or max_notes_per_free_bar < 0
    ):
        raise ValueError("Density cap must be a nonnegative integer or None")
    if not generator.cfg.sampling.constrained:
        raise ValueError("Segmented generation requires grammar constraints")
    vocab = generator.vocab
    if not vocab.ids_of_type("bar") or vocab.ids_of_type("shift"):
        raise ValueError("Segmented generation requires REMI Bar/Position tokens")
    head = generator.generate_with_plan(prompt=prompt, plan=prefix_plan, seed=seed)
    history = _as_prompt(vocab, prompt) + head
    device = next(generator.model.parameters()).device
    sampler = Sampler(generator.cfg.sampling, vocab,
                      steps_per_beat=generator.cfg.data.steps_per_beat)
    for token in history:
        sampler.constraint.observe(token)
    bar_id = vocab.id("Bar")
    allowed = sampler.constraint.allowed_mask(device)
    if allowed is None or not bool(allowed[bar_id]):
        raise ValueError("Prefix does not end at a complete bar boundary")
    # Explicitly enter the first free bar on the SAME full-sequence time axis.
    generated = head + [bar_id]
    history.append(bar_id)
    sampler.constraint.observe(bar_id)
    tail_bars = output_bars - prefix_plan.bars
    current_bar = 0
    notes_this_bar = 0
    cap_boundaries = 0
    model = generator.model
    model.eval()
    max_len = generator.cfg.model.max_seq_len
    if len(history) >= max_len:
        raise ValueError("Context exhausted before free phase; prompt was not trimmed")
    with torch.no_grad():
        logits, _, past = model(torch.tensor([history], device=device), use_cache=True)
        while True:
            allowed = sampler.constraint.allowed_mask(device)
            if allowed is None:
                raise ValueError("Grammar has no legal next token")
            allowed = allowed.clone()
            # Meter, BOS, EOS, etc. cannot change inside this fixed phrase.
            types = {"bar", "position", "pitch", "velocity", "duration"}
            for tid, kind in enumerate(vocab.token_types):
                if kind not in types:
                    allowed[tid] = False
            # Stop adding notes only after the previous note is complete. Never
            # interrupt Pitch/Velocity/Duration or force a minimum number of notes.
            if (max_notes_per_free_bar is not None
                    and notes_this_bar >= max_notes_per_free_bar
                    and sampler.constraint.state in ('bar', 'slot', 'note')):
                allowed.zero_()
                allowed[bar_id] = True
                cap_boundaries += 1
            if not bool(allowed.any()):
                raise ValueError("No legal next token in free phase")
            probs = sampler.probs(logits[:, -1, :], torch.tensor([history], device=device),
                                  allow=allowed)
            # Fail closed even if the legacy sampler's zero-mass fallback is used.
            probs = probs.masked_fill(~allowed.unsqueeze(0), 0.0)
            if not bool(torch.isfinite(probs).all()) or float(probs.sum()) <= 0:
                raise ValueError("Invalid probability mass in free phase")
            token = int(torch.multinomial(probs / probs.sum(), 1).item())
            if token == bar_id:
                current_bar += 1
                notes_this_bar = 0
                if current_bar == tail_bars:
                    # This candidate would enter bar 5; do not include a phantom bar.
                    break
            elif vocab.token_types[token] == 'pitch':
                notes_this_bar += 1
            if len(history) >= max_len:
                raise ValueError("Context exhausted before four-bar completion; no output accepted")
            generated.append(token)
            history.append(token)
            sampler.constraint.observe(token)
            logits, _, past = model(torch.tensor([[token]], device=device),
                                    past_kv=past, use_cache=True)
    generator.last_run = {
        "prompt_used": len(_as_prompt(vocab, prompt)), "prompt_dropped": 0,
        "prefix_bars": prefix_plan.bars, "output_bars": output_bars,
        "generated_tokens": len(generated), "end_reason": "next_bar_boundary",
        "density_cap": max_notes_per_free_bar,
        "cap_boundaries": cap_boundaries,
    }
    return generated
