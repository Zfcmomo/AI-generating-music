"""Prompt-derived pitch priors on selected rhythm slots."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Sequence

from .generate import Generator
from .melody import upper_voice_candidate
from .plan import PITCH, PromptCut, RhythmPlan


def motif_anchors(cut: PromptCut, plan: RhythmPlan) -> Dict[int, int]:
    """Map each reviewed note's onset and chord slot to its repeated pitch steps."""
    period = plan.pattern_bars * plan.bar_steps
    if not period or cut.bars < plan.pattern_bars:
        raise ValueError("Prompt is too short for motif pattern")
    first = cut.end_step - period
    chords = defaultdict(list)
    for note in cut.piece.notes:
        onset = note.start // cut.step_ticks
        if first <= onset < cut.end_step:
            chords[onset].append(note)

    wanted = {}
    for note in upper_voice_candidate(cut.piece, end_tick=cut.end_tick):
        onset = note.start // cut.step_ticks
        if onset not in chords:
            continue
        chord = chords[onset]
        # The solo review clips overlaps. Recover the original note and its duration.
        slot, source = max(
            (
                (slot, source) for slot, source in enumerate(chord)
                if source.start == note.start and source.pitch == note.pitch
            ),
            key=lambda candidate: (candidate[1].duration, candidate[1].velocity),
        )
        duration = max(1, min(plan.max_duration, source.duration // cut.step_ticks))
        wanted[(onset - first, slot)] = (duration, note.pitch)

    note_steps = [i for i, (kind, _) in enumerate(plan.steps) if kind == PITCH]
    if len(note_steps) != len(plan.notes):
        raise ValueError("Plan note/step mismatch")
    anchors = {}
    slots = defaultdict(int)
    for index, note in zip(note_steps, plan.notes):
        onset = note.onset_step
        key = (onset % period, slots[onset])
        slots[onset] += 1
        if key in wanted:
            duration, pitch = wanted[key]
            if note.duration_steps == duration:
                anchors[index] = pitch
    if not anchors:
        raise ValueError("No reviewed motif notes align with rhythm plan")
    return anchors


def generate_with_motif(
    generator: Generator,
    prompt: Sequence[int],
    plan: RhythmPlan,
    anchors: Dict[int, int],
    *,
    strength: float = 1.0,
    seed: int = 1337,
) -> list[int]:
    """Apply a soft semitone-distance penalty at the selected pitch slots."""
    if strength < 0:
        raise ValueError("strength must be nonnegative")
    vocab = generator.vocab
    for index, pitch in anchors.items():
        if index < 0 or index >= len(plan.steps) or plan.steps[index][0] != PITCH:
            raise ValueError("Anchor must refer to a pitch slot")
        name = f"Pitch_{pitch}"
        if vocab.token(vocab.id(name)) != name:
            raise ValueError("Anchor pitch outside vocabulary")
    if not generator.cfg.sampling.constrained:
        raise ValueError("Grammar constraints required")

    generated = generator._decode_plan(
        prompt=prompt, plan=plan, seed=seed, anchors=anchors, strength=strength
    )
    generator.last_run.update({
        "strength": strength,
        "anchors": [
            {
                "step_index": index,
                "anchor": pitch,
                "pitch": int(vocab.token(generated[index]).split("_")[1]),
            }
            for index, pitch in sorted(anchors.items())
        ],
        "method": "soft semitone-distance prior on reviewed motif slots",
    })
    return generated
