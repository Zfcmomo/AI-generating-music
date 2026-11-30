import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from musicgen.events import normalize_piece  # noqa: E402
from musicgen.midi_io import Piece, read_smf  # noqa: E402

CORPUS_SUBDIR = Path("Classical Piano Midi Music") / "midi_songs"
CORPUS = ROOT / CORPUS_SUBDIR
if not CORPUS.is_dir():
    CORPUS = ROOT.parents[2] / CORPUS_SUBDIR
if not CORPUS.is_dir():
    CORPUS = ROOT.parents[2] / "AI-generating-music" / CORPUS_SUBDIR


@pytest.fixture(scope="session")
def corpus_files():
    files = sorted(CORPUS.glob("*.mid"))
    if not files:
        pytest.skip("语料目录为空")
    return files


@pytest.fixture(scope="session")
def normalized_pieces(corpus_files):
    pieces = []
    for path in corpus_files[:8]:
        piece, _ = normalize_piece(read_smf(path))
        piece.name = path.stem
        pieces.append(piece)
    return pieces


@pytest.fixture()
def simple_piece() -> Piece:
    """C 大调音阶 + 一个三和弦，用于确定性指标测试。"""
    from musicgen.midi_io import Note, TempoChange, TimeSignature

    ppq = 480
    step = ppq // 4
    notes = []
    for index, pitch in enumerate([60, 62, 64, 65, 67, 69, 71, 72]):
        notes.append(Note(pitch=pitch, start=index * step, duration=step, velocity=80))
    # 第 3 拍一个 C 大三和弦
    for pitch in (60, 64, 67):
        notes.append(Note(pitch=pitch, start=8 * step, duration=4 * step, velocity=90))
    return Piece(
        notes=notes,
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
        name="simple",
    )
