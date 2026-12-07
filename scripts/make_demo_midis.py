"""Write ten deterministic, original MIDI fixtures for the offline smoke test."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.midi_io import Note, Piece, TempoChange, TimeSignature, write_smf  # noqa: E402


PPQ = 480
STEP = PPQ // 4
STEPS_PER_BAR = 16
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)
MELODY_STEPS = (0, 2, 4, 6, 8, 12)
MOTIFS = (
    (0, 1, 2, 1, 0, 2),
    (2, 1, 0, 1, 3, 2),
    (4, 2, 3, 2, 1, 0),
    (0, 2, 4, 2, 3, 1),
    (1, 2, 0, 2, 1, 0),
)
PROGRESSIONS = ((0, 3, 4, 0), (0, 5, 3, 4), (0, 2, 3, 4))
BASS_PATTERN = ((0, 0, 3), (3, 4, 3), (8, 2, 3), (11, 4, 3))
TONICS = (60, 62, 64, 65, 67, 57, 59, 61, 63, 66)


def scale_pitch(tonic: int, scale: tuple[int, ...], degree: int) -> int:
    octave, index = divmod(degree, len(scale))
    return tonic + 12 * octave + scale[index]


def make_piece(index: int) -> Piece:
    tonic = TONICS[index]
    scale = MAJOR if index < len(TONICS) // 2 else MINOR
    progression = PROGRESSIONS[index % len(PROGRESSIONS)]
    bars = 28 + index % 3
    notes: list[Note] = []
    for bar in range(bars):
        offset = bar * STEPS_PER_BAR
        final_bar = bar == bars - 1
        chord = 0 if final_bar else progression[bar % len(progression)]
        motif = MOTIFS[(index + bar // 4 + bar % 2) % len(MOTIFS)]

        for step, degree, duration in BASS_PATTERN:
            notes.append(Note(
                pitch=scale_pitch(tonic - 24, scale, chord + degree),
                start=(offset + step) * STEP,
                duration=duration * STEP,
                velocity=57 if step == 0 else 49,
            ))

        melody_ends = MELODY_STEPS[1:] + (STEPS_PER_BAR,)
        for step, end, degree in zip(MELODY_STEPS, melody_ends, motif):
            if final_bar and end == STEPS_PER_BAR:
                degree = 0
            notes.append(Note(
                pitch=scale_pitch(tonic, scale, chord + degree),
                start=(offset + step) * STEP,
                duration=(end - step) * STEP,
                velocity=80 if step in (0, 8) else 72,
            ))

    bpm = 96 + 4 * index
    return Piece(
        notes=notes,
        ppq=PPQ,
        tempos=[TempoChange(0, round(60_000_000 / bpm))],
        time_signatures=[TimeSignature(0, 4, 4)],
        name=f"synthetic_piano_{index + 1:02d}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory for the ten MIDI fixtures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for index in range(len(TONICS)):
        piece = make_piece(index)
        write_smf(piece, args.out / f"{piece.name}.mid")
    print(f"Wrote {len(TONICS)} synthetic MIDI fixtures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
