"""Optional offline SoundFont renderer (Python >= 3.10, tinysoundfont 0.3.7).

No audio device is opened. Each render starts a fresh synth, preserves the event
timeline and note-off releases, and uses bank/preset explicitly (not GM guesswork).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .midi_io import Piece


def render_piano(piece: Piece, soundfont: str | Path, *, seconds: float,
                 sample_rate: int = 22050, bank: int = 0, preset: int = 2) -> np.ndarray:
    import tinysoundfont

    if seconds <= 0 or sample_rate <= 0:
        raise ValueError('Positive duration and sample rate required')
    if len(piece.tempos) != 1 or piece.tempos[0].tick != 0:
        raise ValueError('Renderer expects the normalized constant-tempo representation')
    synth = tinysoundfont.Synth(samplerate=sample_rate)
    sfid = synth.sfload(str(soundfont), max_voices=512)
    if synth.sfpreset_name(sfid, bank, preset) is None:
        raise ValueError(f'SoundFont has no bank {bank}, preset {preset}')
    synth.program_select(0, sfid, bank, preset)
    frames = int(round(seconds * sample_rate))
    seconds_per_tick = piece.tempos[0].us_per_quarter / 1_000_000 / piece.ppq
    events = []
    for note in piece.notes:
        start = round(note.start * seconds_per_tick * sample_rate)
        end = max(start + 1, round((note.start + note.duration) * seconds_per_tick * sample_rate))
        if start < frames:
            events.extend([(start, 1, note.pitch, note.velocity), (end, 0, note.pitch, 0)])
    events.sort()  # note-off before note-on when they share the same frame
    out = np.zeros(frames, dtype=np.float32)
    cursor = 0
    for frame, is_on, pitch, velocity in events + [(frames, -1, 0, 0)]:
        frame = min(frames, max(0, frame))
        if frame > cursor:
            stereo = np.frombuffer(synth.generate_simple(frame-cursor), dtype=np.float32)
            out[cursor:frame] = stereo.reshape(-1, 2).mean(axis=1)
            cursor = frame
        if cursor >= frames:
            break
        if is_on:
            synth.noteon(0, pitch, velocity)
        else:
            synth.noteoff(0, pitch)
    synth.sfunload(sfid)
    return out
