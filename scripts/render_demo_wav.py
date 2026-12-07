"""Render a single MIDI offline with the project's NumPy renderer."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.audio import render_piece, write_wav
from musicgen.midi_io import read_smf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    piece = read_smf(args.input)
    if not piece.notes:
        parser.error(f"no notes in MIDI: {args.input}")
    write_wav(render_piece(piece), args.out)
    print(args.out)


if __name__ == "__main__":
    main()
