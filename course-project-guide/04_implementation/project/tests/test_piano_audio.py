"""Run with the optional Python >= 3.10 audio environment."""
import sys
from pathlib import Path

import numpy as np
import pytest

if sys.version_info < (3, 10):
    pytest.skip('SoundFont Python binding requires Python >= 3.10', allow_module_level=True)
pytest.importorskip('tinysoundfont')

from musicgen.midi_io import Note, Piece
from musicgen.piano_audio import render_piano

FONT = Path(__file__).resolve().parents[1] / 'assets/soundfonts/florestan-subset.sf2'
pytestmark = pytest.mark.skipif(not FONT.exists(), reason='Optional SoundFont not downloaded')


def test_piano_preserves_initial_rest_and_note_off_release():
    # 120 BPM: onset at .25 s, note-off at .50 s.
    p = Piece(notes=[Note(60, 240, 240, 90)])
    audio = render_piano(p, FONT, seconds=1.0, sample_rate=22050)
    assert len(audio) == 22050
    assert np.all(audio[:5512] == 0)
    assert np.max(np.abs(audio[5600:10000])) > .001
    assert np.max(np.abs(audio[12000:15000])) > .0001  # release is not cut off
    assert np.isfinite(audio).all()


def test_future_notes_do_not_change_common_prompt():
    prompt = Note(60, 0, 240, 90)
    a = render_piano(Piece(notes=[prompt,Note(64,960,240,90)]),FONT,seconds=2.0)
    b = render_piano(Piece(notes=[prompt,Note(67,960,240,90)]),FONT,seconds=2.0)
    assert np.array_equal(a[:22050],b[:22050])
    assert not np.array_equal(a,b)


def test_empty_bar_is_full_length_silence():
    a = render_piano(Piece(notes=[]),FONT,seconds=2.0)
    assert len(a) == 44100 and np.all(a == 0)
