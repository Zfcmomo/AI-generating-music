"""Auditable melody candidate for human inspection, NOT voice separation.

Keep the highest newly starting note unless a higher note is still held. Make
the retained sequence monophonic by shortening overlaps at the next retained
onset. This deliberately simple baseline can mistake bass/ornament for melody;
it must pass human inspection before use as a generative condition.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import List

from .midi_io import Note, Piece


def upper_voice_candidate(piece: Piece, *, end_tick: int) -> List[Note]:
    if end_tick <= 0:
        raise ValueError('end_tick must be positive')
    groups = defaultdict(list)
    for note in piece.notes:
        if 0 <= note.start < end_tick and note.duration > 0:
            groups[note.start].append(note)
    chosen = []
    held = []
    for start, notes in sorted(groups.items()):
        held = [n for n in held if n.end > start]
        top = max(notes, key=lambda n: (n.pitch, n.duration, n.velocity))
        if not any(n.pitch > top.pitch for n in held):
            chosen.append(top)
        held.extend(notes)
    result = []
    for index, note in enumerate(chosen):
        next_start = chosen[index+1].start if index+1 < len(chosen) else end_tick
        stop = min(note.end, next_start, end_tick)
        if stop > note.start:
            result.append(replace(note, duration=stop-note.start))
    return result
