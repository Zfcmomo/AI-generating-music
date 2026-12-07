import pytest
from musicgen.midi_io import Note, Piece
from musicgen.motif import motif_anchors, generate_with_motif
from musicgen.plan import PITCH, build_rhythm_plan, PromptCut
from musicgen.tokenizer import REMITokenizer
from test_rhythm_plan import _BarLover, _tiny_generator, _prompt_piece


def case():
    g=_tiny_generator(vocab_size=len(REMITokenizer().vocab),max_seq_len=512)
    piece=_prompt_piece()
    tokens=g.tokenizer.encode(piece)
    cut=PromptCut(tokens,2,16,120,piece)
    plan=build_rhythm_plan(piece,g.vocab,output_bars=4,end_bar=1)
    return g,cut,plan


def test_zero_strength_exactly_reproduces_baseline():
    g,cut,plan=case()
    expected=g.generate_with_plan(prompt=cut.tokens,plan=plan,seed=17)
    actual=generate_with_motif(g,cut.tokens,plan,motif_anchors(cut,plan),strength=0,seed=17)
    assert actual==expected


def test_anchor_mapping_repeats_and_rhythm_is_unchanged():
    g,cut,plan=case()
    anchors=motif_anchors(cut,plan)
    assert len(anchors)>0
    pitches=list(anchors.values())
    assert pitches[:len(pitches)//2]==pitches[len(pitches)//2:]
    # Source chord at position 8 has pitches 67/72 with same duration: one lead only.
    assert pitches.count(72)==4
    generated=generate_with_motif(g,cut.tokens,plan,anchors,strength=1,seed=5)
    piece=g.to_piece(generated,start_bar=-1)
    assert sorted((n.start//120,n.duration//120) for n in piece.notes)==sorted(
        (n.onset_step,n.duration_steps) for n in plan.notes)


def test_invalid_anchor_and_overflow_fail_closed():
    g,cut,plan=case()
    with pytest.raises(ValueError,match='pitch slot'):
        generate_with_motif(g,cut.tokens,plan,{0:60})
    g.cfg.model.max_seq_len=20
    with pytest.raises(ValueError,match='Context'):
        generate_with_motif(g,cut.tokens,plan,motif_anchors(cut,plan))


def test_short_melody_anchors_top_slot_in_each_cycle():
    tokenizer = REMITokenizer()
    vocab = tokenizer.vocab
    generator = _tiny_generator(len(vocab))
    piece = Piece(notes=[Note(43, 0, 1440, 80), Note(50, 0, 1440, 80), Note(60, 0, 480, 80)])
    cut = PromptCut(tokenizer.encode(piece), 1, 16, 120, piece)
    plan = build_rhythm_plan(piece, vocab, last_bars=1, output_bars=2)
    pitch_steps = [index for index, (kind, _) in enumerate(plan.steps) if kind == PITCH]

    anchors = motif_anchors(cut, plan)
    assert anchors == {pitch_steps[2]: 60, pitch_steps[5]: 60}

    generator.model = _BarLover(len(vocab), vocab.id("Pitch_108"))
    generator.cfg.sampling.top_k = 1
    generated = generate_with_motif(generator, cut.tokens, plan, anchors, strength=100, seed=5)
    pitches = [int(vocab.token(generated[i]).split("_")[1]) for i in pitch_steps]
    for low, middle, top in (pitches[:3], pitches[3:]):
        assert low < middle < top
        assert top == max(60, middle + 1)
