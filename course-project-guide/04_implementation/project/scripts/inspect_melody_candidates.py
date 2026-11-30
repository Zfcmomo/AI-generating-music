"""Offline diagnostic on the three already-used prompts; does not load a model.

Run with Python >=3.10 in the optional sampled-piano environment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from musicgen.audio import write_wav
from musicgen.melody import upper_voice_candidate
from musicgen.midi_io import Note, Piece, read_smf, write_smf
from musicgen.piano_audio import render_piano


def svg_roll(piece, candidate, end_tick, bar_ticks):
    lo = min(n.pitch for n in piece.notes)-2
    hi = max(n.pitch for n in piece.notes)+2
    width,height = 960,320
    left,top = 42,25
    usable_w,usable_h = width-left-12,height-top-25
    row = usable_h/(hi-lo+1)
    sx = lambda tick: left+tick/end_tick*usable_w
    sy = lambda pitch: top+(hi-pitch)*row
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="前奏灰色音符与橙色旋律候选"><rect width="100%" height="100%" fill="#fff"/>']
    # Last two complete prompt bars, the potential source motif.
    x = sx(max(0,end_tick-2*bar_ticks))
    items.append(f'<rect x="{x}" y="{top}" width="{width-x-12}" height="{usable_h}" fill="#fff3d6"/>')
    for tick in range(0,end_tick+1,bar_ticks):
        x=sx(tick)
        items.append(f'<path d="M{x} {top}V{height-25}" stroke="#d3d8df"/><text x="{x+3}" y="17" font-size="11">{tick//bar_ticks+1}</text>')
    for pitch in range(lo,hi+1):
        if pitch%12==0:
            y=sy(pitch)
            items.append(f'<text x="3" y="{y+7}" font-size="10">C{pitch//12-1}</text>')
    for notes,color in [(piece.notes,'#aab4c3'),(candidate,'#d56319')]:
        for n in notes:
            items.append(f'<rect x="{sx(n.start):.2f}" y="{sy(n.pitch):.2f}" width="{max(1,sx(n.end)-sx(n.start)):.2f}" height="{max(2,row*.85):.2f}" fill="{color}"/>')
    return ''.join(items)+'</svg>'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',default='reports/phrase_pilot_20261130')
    parser.add_argument('--out',default='reports/melody_diagnostic_20261130')
    parser.add_argument('--soundfont',default='assets/soundfonts/florestan-subset.sf2')
    parser.add_argument('--midi-dir', type=Path, default=ROOT/'Classical Piano Midi Music/midi_songs',
                        help='Original target MIDI directory for channel and track audit')
    args=parser.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    (out/'clips').mkdir()
    root=Path(args.pilot)
    pilot=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    seen=set(); records=[]; cards=[]
    for pair in pilot['pairs']:
        name=pair['name']
        if name in seen: continue
        seen.add(name)
        source_path=root/pair['conditions']['skeleton4']['midi']
        full=read_smf(source_path)
        end=pair['seam_tick']
        notes=[Note(n.pitch,n.start,min(n.duration,end-n.start),n.velocity,n.channel)
               for n in full.notes if n.start<end]
        prompt=Piece(notes=notes,ppq=full.ppq,tempos=full.tempos,
                     time_signatures=full.time_signatures,name=name)
        selected=upper_voice_candidate(prompt,end_tick=end)
        line=Piece(notes=selected,ppq=prompt.ppq,tempos=prompt.tempos,
                   time_signatures=prompt.time_signatures,name=name+'_candidate')
        write_smf(prompt,out/f'{name}.prompt.mid')
        write_smf(line,out/f'{name}.candidate.mid')
        duration=end*60/pair['bpm']/pair['ppq']+1
        raw=[render_piano(p,args.soundfont,seconds=duration) for p in (prompt,line)]
        gain=min(.9/max(float(np.abs(x).max()) for x in raw),
                 10**(-22/20)/max(float(np.sqrt(np.mean(raw[0]**2))),1e-8))
        for label,audio in zip(('full','candidate'),raw):
            audio*=gain
            ramp=round(.025*22050)
            audio[-ramp:]*=np.linspace(1,0,ramp)
            write_wav(audio,out/'clips'/f'{name}.{label}.wav')
        (out/f'{name}.svg').write_text(svg_roll(prompt,selected,end,pair['bar_ticks']),encoding='utf8')
        with (out/f'{name}.candidate.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['index','bar_1based','step_in_bar','pitch','duration_steps','pitch_change_semitones'])
            for i,n in enumerate(selected):
                writer.writerow([i+1,n.start//pair['bar_ticks']+1,(n.start%pair['bar_ticks'])/(prompt.ppq/4),n.pitch,n.duration/(prompt.ppq/4),'' if i==0 else n.pitch-selected[i-1].pitch])
        rawpath=args.midi_dir/f'{name}.mid'
        original=read_smf(rawpath)
        channels=sorted({n.channel for n in original.notes})
        jumps=[{'from_index':i,'to_index':i+1,'semitones':n.pitch-selected[i-1].pitch}
               for i,n in enumerate(selected) if i>0 and abs(n.pitch-selected[i-1].pitch)>12]
        records.append({'name':name,'prompt_notes':len(notes),'candidate_notes':len(selected),
                        'source_midi_sha256':hashlib.sha256(source_path.read_bytes()).hexdigest(),
                        'raw_track_count':struct.unpack('>H',rawpath.read_bytes()[10:12])[0],
                        'raw_channels':channels,'candidate_jumps_over_octave':jumps,
                        'review_status':'pending_human_review','uses_reference_continuation':False})
        cards.append(f'''<article><h2>{html.escape(name)}</h2><p>只播放已有前奏，不含AI续写。灰色=原音符，橙色=算法候选，浅黄=前奏最后两小节。</p>
<img src="{name}.svg" alt="{name}前奏音符与旋律候选"><label>完整前奏</label><audio controls preload="none" src="clips/{name}.full.wav"></audio>
<label>旋律候选单听（可能错误）</label><audio controls preload="none" src="clips/{name}.candidate.wav"></audio>
<p>原前奏{len(notes)}音；候选{len(selected)}音。原MIDI有{len(channels)}个音符通道，轨道数不等于声部数。</p>
<p>请回答：基本抓住主旋律／夹入明显伴奏／主要不是旋律／这段无明确主旋律。若有错，记下秒数即可。</p></article>''')
    manifest={'kind':'human review prerequisite, not melody extraction accuracy or musical-quality evidence',
              'algorithm':'highest new onset unless a higher note is held; clip overlaps, preserve rests',
              'soundfont_sha256':hashlib.sha256(Path(args.soundfont).read_bytes()).hexdigest(),
              'code_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
                  ['src/musicgen/melody.py','scripts/inspect_melody_candidates.py','src/musicgen/piano_audio.py']},
              'records':records}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>旋律候选诊断</title><style>body{font:17px/1.7 system-ui;color:#182638;background:#f2f4f8;max-width:1000px;margin:auto;padding:24px}article{background:white;padding:20px;margin:24px 0;border-radius:12px}img,audio{width:100%;display:block;margin:12px 0}</style><h1>先确认：算法有没有找对旋律</h1><p>这里只检查三首开发前奏；未训练、未生成续写，也不使用真人后续。候选规则很简单，会把伴奏误作旋律。请先听完整前奏，再听单线，判断是否是你能跟随或哼出的主线。无需填表或导出，直接在聊天回复三首的判断即可。</p><p>两段沿用同一音源与增益；单线可能更轻，音量不是评价目标。结尾按前奏边界截短音符并留1秒释音，不用于判定句尾质量。</p>'''+''.join(cards)+'''<script>document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>'''
    (out/'index.html').write_text(page,encoding='utf8')
    print(json.dumps(records,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
