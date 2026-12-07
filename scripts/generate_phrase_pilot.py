"""Generate a separately frozen 4-bar pilot without touching v4 or the live quiz."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from musicgen.dataset import ProcessedData
from musicgen.generate import load_generator
from musicgen.midi_io import read_smf, write_smf
from musicgen.phrase import generate_segmented
from musicgen.plan import build_rhythm_plan, cut_prompt
from musicgen.motif import motif_anchors, generate_with_motif


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def keys(piece):
    return sorted((n.start, n.pitch, n.duration, n.velocity) for n in piece.notes)


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/phrase_pilot.json')
    parser.add_argument('--out', default='reports/phrase_pilot_20261130')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    out = Path(args.out)
    # Existing experiments must not be silently overwritten or reseeded.
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / 'protocol.json', config)
    started = time.perf_counter()
    data = ProcessedData.load(config['data'])
    g = load_generator(config['checkpoint'], args.device)
    if sha(config['checkpoint'])[:12] != config['expected_checkpoint_sha256_12']:
        raise ValueError('Checkpoint differs from predeclared weights')
    if g.vocab.tokens != data.vocab.tokens:
        raise ValueError('Data and checkpoint vocabulary differ')
    if set(config['pieces']) & set(config['reserved_validation_pieces']):
        raise ValueError('Pilot overlaps reserved works')
    if not set(config['pieces']) <= set(data.splits[config['split']]):
        raise ValueError('Pilot sample not in declared split')
    for name, value in config['sampling'].items():
        setattr(g.cfg.sampling, name, value)
    tokenizer = data.tokenizer()
    baseline = config.get('baseline_condition', 'skeleton4')
    candidate = config.get('candidate_condition', 'segmented2plus2')
    if baseline not in ('skeleton4', 'segmented_uncapped'):
        raise ValueError('Unknown baseline condition')
    if candidate not in ('segmented2plus2', 'segmented_capped', 'motif_guided'):
        raise ValueError('Unknown candidate condition')
    manifest = {
        'protocol': config, 'config_sha256': sha(args.config),
        'checkpoint_sha256': sha(config['checkpoint']),
        'device': str(next(g.model.parameters()).device),
        'source_sha256': {p: sha(ROOT / p) for p in [
            'src/musicgen/phrase.py', 'src/musicgen/generate.py',
            'src/musicgen/plan.py', 'src/musicgen/sampling.py',
            'src/musicgen/tokenizer.py', 'src/musicgen/midi_io.py',
            'scripts/generate_phrase_pilot.py', 'src/musicgen/motif.py', 'src/musicgen/melody.py']},
        'pairs': [], 'failures': [],
    }
    for name in config['pieces']:
        source = data.pieces[name]
        sig = source.time_signatures[0]
        signature = (sig.numerator, sig.denominator)
        bpm = source.tempo_bpm_at(0)
        cut = cut_prompt(data.tokens[name], vocab=g.vocab, tokenizer=tokenizer,
                         time_signature=signature, default_bpm=bpm,
                         min_bars=2, max_tokens=config['prompt_max_tokens'],
                         prefer_seconds=config['prompt_target_seconds'])
        kwargs = dict(last_bars=2, end_bar=cut.bars-1,
                      steps_per_beat=g.cfg.data.steps_per_beat)
        plan4 = build_rhythm_plan(cut.piece, g.vocab, output_bars=4, **kwargs)
        plan2 = build_rhythm_plan(cut.piece, g.vocab, output_bars=2, **kwargs)
        ticks_per_bar = cut.bar_steps * cut.step_ticks
        ending = cut.end_tick + 4 * ticks_per_bar
        reference = tokenizer.decode(data.tokens[name], time_signature=signature, default_bpm=bpm)
        reference.notes = [n for n in reference.notes if n.start < ending]
        write_smf(reference, out / f'{name}.reference.mid')
        for seed in config['seeds']:
            pair = {'name': name, 'seed': seed, 'prompt_bars': cut.bars,
                    'seam_tick': cut.end_tick, 'end_tick': ending,
                    'bpm': bpm, 'ppq': source.ppq, 'bar_ticks': ticks_per_bar,
                    'prompt_counts': [sum(n.start//ticks_per_bar == i for n in cut.piece.notes)
                                      for i in range(cut.bars-2, cut.bars)],
                    'conditions': {}}
            prefix_tokens = None
            cap_cfg = config.get('density_cap')
            cap = (math.ceil(sum(pair['prompt_counts']) / 2 * cap_cfg['factor'])
                   if cap_cfg is not None else None)
            pair['free_bar_cap'] = cap
            for condition in (baseline, candidate):
                item_started = time.perf_counter()
                try:
                    if condition == 'skeleton4':
                        tokens = g.generate_with_plan(prompt=cut.tokens, plan=plan4, seed=seed)
                        prefix_tokens = tokens[:len(plan2)]
                    elif condition == 'motif_guided':
                        anchors = motif_anchors(cut, plan4)
                        tokens = generate_with_motif(g, cut.tokens, plan4, anchors,
                                                    strength=config['motif_strength'], seed=seed)
                    else:
                        tokens = generate_segmented(
                            g, cut.tokens, plan2, seed=seed,
                            max_notes_per_free_bar=(cap if condition == 'segmented_capped' else None))
                    if condition == baseline:
                        prefix_tokens = tokens[:len(plan2)]
                    elif condition != 'motif_guided' and tokens[:len(plan2)] != prefix_tokens:
                            raise ValueError('Paired first two bars differ')
                    full = g.full_piece(cut.tokens, tokens, time_signature=signature, bpm=bpm)
                    cont = g.continuation_piece(tokens, prompt_bars=cut.bars,
                                                time_signature=signature, bpm=bpm)
                    if keys(full) != sorted(keys(cut.piece) + keys(cont)):
                        raise ValueError('Full decode and merged timeline differ')
                    if tokens.count(g.vocab.id('Bar')) != 4:
                        raise ValueError('Expected exactly four output bars')
                    if any(n.start < cut.end_tick or n.start >= ending for n in cont.notes):
                        raise ValueError('Onset outside four-bar window')
                    if len({(n.start, n.pitch) for n in full.notes}) != len(full.notes):
                        raise ValueError('Duplicate onset/pitch')
                    expected = Counter((n.onset_step, n.duration_steps) for n in
                                       (plan4 if condition in ('skeleton4','motif_guided') else plan2).notes)
                    limit = (4 if condition in ('skeleton4','motif_guided') else 2) * ticks_per_bar
                    actual = Counter(((n.start-cut.end_tick)//cut.step_ticks,
                                      n.duration//cut.step_ticks) for n in cont.notes
                                     if n.start-cut.end_tick < limit)
                    if actual != expected:
                        raise ValueError('Forced rhythm differs from plan')
                    if condition == 'segmented_capped':
                        counts = [sum(n.start//ticks_per_bar == cut.bars+i for n in cont.notes)
                                  for i in (2,3)]
                        if any(count > cap for count in counts):
                            raise ValueError('Free bar exceeds declared density cap')
                    stem = f'{name}.{seed}.{condition}'
                    path = write_smf(full, out / f'{stem}.mid')
                    if keys(read_smf(path)) != keys(full):
                        raise ValueError('MIDI roundtrip changed notes')
                    save_json(out / f'{stem}.tokens.json',
                              {'prompt': list(map(int,cut.tokens)), 'generated':tokens})
                    pair['conditions'][condition] = {
                        'midi':path.name, 'sha256':sha(path),
                        'counts':[sum(n.start//ticks_per_bar == cut.bars+i for n in cont.notes)
                                  for i in range(4)],
                        'elapsed_seconds':round(time.perf_counter()-item_started,3),
                        'run':dict(g.last_run), 'acceptance':'passed',
                    }
                    print(name, seed, condition, pair['conditions'][condition]['counts'], flush=True)
                except Exception as exc:
                    manifest['failures'].append({'name':name, 'seed':seed,
                                                 'condition':condition, 'error':str(exc)})
                    print('FAILED', name, seed, condition, str(exc), flush=True)
            manifest['pairs'].append(pair)
            save_json(out / 'manifest.json', manifest)
    manifest['elapsed_seconds'] = round(time.perf_counter()-started,3)
    save_json(out / 'manifest.json', manifest)
    return bool(manifest['failures'])


if __name__ == '__main__':
    raise SystemExit(main())
