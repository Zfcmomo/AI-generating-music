from musicgen.melody import upper_voice_candidate
from musicgen.midi_io import Note, Piece


def test_held_high_note_blocks_later_bass_and_rest_is_preserved():
    piece = Piece(notes=[Note(72,0,480,90), Note(48,120,120,80),
                         Note(60,720,120,90)])
    line = upper_voice_candidate(piece, end_tick=960)
    assert [(n.pitch,n.start,n.duration) for n in line] == [(72,0,480),(60,720,120)]


def test_new_high_note_cuts_candidate_overlap_without_mutating_source():
    piece = Piece(notes=[Note(60,0,480,90),Note(67,120,600,90),Note(48,120,60,90)])
    line = upper_voice_candidate(piece,end_tick=600)
    assert [(n.pitch,n.start,n.duration) for n in line] == [(60,0,120),(67,120,480)]
    assert piece.notes[0].duration == 480


def test_no_forced_note_in_empty_window():
    assert upper_voice_candidate(Piece(notes=[Note(60,960,120,90)]),end_tick=960) == []
