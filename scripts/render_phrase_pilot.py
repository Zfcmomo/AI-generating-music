"""Render the same pilot MIDIs with additive and sampled piano; create local A/B."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import random
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from musicgen.audio import render_piece, write_wav
from musicgen.midi_io import read_smf
from musicgen.piano_audio import render_piano

SR = 22050


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='reports/phrase_pilot_20261130')
    parser.add_argument('--soundfont', default='assets/soundfonts/florestan-subset.sf2')
    parser.add_argument('--out', help='Separate output directory; never overwrite an earlier listening page')
    args = parser.parse_args()
    root = Path(args.input)
    target = Path(args.out) if args.out else root / 'listening'
    target.mkdir(parents=True, exist_ok=False)
    clips = target / 'clips'
    clips.mkdir()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['failures']:
        raise ValueError('Generation failures must be reviewed before rendering')
    baseline = manifest['protocol'].get('baseline_condition', 'skeleton4')
    candidate = manifest['protocol'].get('candidate_condition', 'segmented2plus2')
    audit = {'soundfont_sha256':hashlib.sha256(Path(args.soundfont).read_bytes()).hexdigest(),
             'soundfont':str(args.soundfont), 'preset':2, 'bank':0,
             'sample_rate':SR, 'channels':1, 'release_window_seconds':1.0,
             'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'piano_code_sha256':hashlib.sha256((ROOT/'src/musicgen/piano_audio.py').read_bytes()).hexdigest(),
             'gain_rule':'renderer-specific prompt RMS target -22 dBFS; shared peak protection for all four clips in pair',
             'pairs':[]}
    forms, soundforms = [], []
    flags = [False, True] * ((len(manifest['pairs'])+1)//2)
    flags = flags[:len(manifest['pairs'])]
    random.Random(11230).shuffle(flags)
    for index, pair in enumerate(manifest['pairs']):
        seconds_per_tick = 60 / pair['bpm'] / pair['ppq']
        duration = pair['end_tick'] * seconds_per_tick + 1.0
        frames = round(duration * SR)
        seam = round(pair['seam_tick'] * seconds_per_tick * SR)
        shared_bars = 0 if candidate == 'motif_guided' else 2
        shared_end = round((pair['seam_tick']+shared_bars*pair['bar_ticks']) * seconds_per_tick * SR)
        sources = {c: read_smf(root / item['midi']) for c,item in pair['conditions'].items()}
        raw = {}
        for condition, piece in sources.items():
            additive = render_piece(piece, seconds=duration, sample_rate=SR, normalize=False)
            # An explicit time grid includes real rests even after the last note.
            fixed = np.zeros(frames, dtype=np.float32)
            fixed[:min(frames,len(additive))] = additive[:frames]
            raw[('additive',condition)] = fixed
            raw[('piano',condition)] = render_piano(piece, args.soundfont, seconds=duration, sample_rate=SR)
        gains = {}
        for engine in ('additive','piano'):
            base = raw[(engine,baseline)]
            rms = float(np.sqrt(np.mean(base[:seam].astype(np.float64)**2)))
            if rms <= 1e-8:
                raise ValueError('No prompt audio available for level calibration')
            gains[engine] = (10**(-22/20)) / rms
            if not np.array_equal(base[:shared_end],raw[(engine,candidate)][:shared_end]):
                raise ValueError('Common prompt / first two bars differ in rendered PCM')
        peak = max(float(np.abs(buf*gains[engine]).max()) for (engine,_),buf in raw.items())
        protection = min(1.0, (10**(-1/20))/max(peak,1e-8))
        files = {}
        for (engine,condition),buf in raw.items():
            audio = buf * gains[engine] * protection
            # Same boundary fades for every clip, never at the continuation seam.
            ramp = round(.025*SR)
            audio[:ramp] *= np.linspace(0,1,ramp)
            audio[-ramp:] *= np.linspace(1,0,ramp)
            filename = f'{pair["name"]}.{pair["seed"]}.{engine}.{condition}.wav'
            path = write_wav(audio, clips / filename, SR)
            with wave.open(str(path)) as f:
                if f.getnframes()!=frames:
                    raise ValueError('Rendered WAV length mismatch')
            files[f'{engine}/{condition}'] = 'clips/'+filename
        a,b = ((candidate,baseline) if flags[index] else (baseline,candidate))
        pid = f'P{index+1}'
        title = f'{pid} · {html.escape(pair["name"])} · 种子 {pair["seed"]}'
        info = f'前奏 {seam/SR:.2f} 秒；之后四小节；末尾统一保留 1 秒播放尾部。'
        def player(label, file):
            return f'<label>{label}</label><audio controls preload="none" src="{file}"></audio>'
        questions = ''
        for q,label in [('listen','整体更愿意听哪段？'),('phrase','哪段更像一个完整乐句？')]:
            questions += f'<fieldset><legend>{label}</legend>' + ''.join(
                f'<label><input type="radio" name="{pid}_{q}" value="{choice}">{text}</label>'
                for choice,text in [('A','A'),('B','B'),('tie','无明显差别')]) + '</fieldset>'
        forms.append(f'<article><h3>{title}</h3><p>{info}两段均为采样钢琴。</p>'+
                     player('A',files['piano/'+a])+player('B',files['piano/'+b])+questions+
                     f'<textarea name="{pid}_notes" placeholder="可选：第几秒的堆音、旋律或收尾问题"></textarea></article>')
        if pair['seed'] == manifest['protocol']['seeds'][0]:
            soundforms.append(f'<article><h3>{html.escape(pair["name"])}</h3><p>相同基线 MIDI，按共同前奏 RMS 校准响度。</p>'+
                              player('原五谐波音源',files['additive/'+baseline])+
                              player('采样钢琴（Florestan, bank 0 / preset 2）',files['piano/'+baseline])+'</article>')
        audit['pairs'].append({'id':pid, 'name':pair['name'], 'seed':pair['seed'],
                              'A':a,'B':b,'frames':frames,'seam_frame':seam,
                              'common_prefix_pcm_equal':True,'shared_continuation_bars':shared_bars,'gains':gains,
                              'peak_protection':protection, 'files':files})
    audit['build'] = hashlib.sha256(json.dumps(audit,sort_keys=True).encode()).hexdigest()[:12]
    (target/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>四小节原型 · 本地听评</title><style>body{font:17px/1.6 system-ui;max-width:850px;margin:auto;padding:24px;background:#f1f4f8;color:#172334}article{background:white;border-radius:12px;padding:22px;margin:20px 0}audio{display:block;width:100%;margin:8px 0 18px}fieldset{border:1px solid #ddd;margin:12px 0}fieldset label{margin-right:20px}textarea{width:96%;min-height:64px}button{padding:12px 20px;font-size:16px}input[type=text]{padding:10px}summary{cursor:pointer}</style>
<h1>四小节续写：先接续，再展开</h1><p>这是开发原型，不是已证明的改善。请先用耳机比较音色，再听下方 6 对；每对前奏与续写前两小节相同。A/B 方法全做完后再查看 audit.json。中途刷新会保留本机答案。</p>
<p>尾部保留 1 秒，不额外强制终止音或添加和弦；较长延音仍可能在播放末尾截断。重复、休止与不好听也请照实记下。</p>
<h2>1. 同 MIDI 音源对照</h2>__SOUND__<h2>2. 解码方式盲听</h2><form id="survey"><label>听者代号（不要实名）<input type="text" name="listener"></label>__PAIRS__</form>
<button id="export" type="button">保存本地听评 JSON</button><p id="status"></p><p>此开发页不连接线上问卷，也不会上传结果。正式听评另行冻结题目与样本。</p>
<script>
const build='__BUILD__', form=document.querySelector('#survey'), key='phrase_pilot_'+build;
let saved={};try{saved=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}
for(const el of form.elements){if(el.type==='radio')el.checked=saved[el.name]===el.value;else if(el.name)el.value=saved[el.name]||''}
function answers(){return Object.fromEntries(new FormData(form).entries())}
form.addEventListener('change',()=>{try{localStorage.setItem(key,JSON.stringify(answers()))}catch(e){document.querySelector('#status').textContent='本机保存不可用，请导出结果。'}});
document.querySelector('#export').onclick=()=>{const data={build,created_at:new Date().toISOString(),answers:answers()};const u=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='phrase_pilot_'+build+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);document.querySelector('#status').textContent='已导出；请勿把此开发页的结果当成独立正式评估。'};
document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true);
</script></html>'''
    page=page.replace('__SOUND__',''.join(soundforms)).replace('__PAIRS__',''.join(forms)).replace('__BUILD__',audit['build'])
    if candidate == 'segmented_capped':
        page=page.replace('四小节续写：先接续，再展开', '单次密度上限诊断')
        page=page.replace('这是开发原型，不是已证明的改善。',
                          '这是限密度与不限密度的诊断，不是已证明的旋律改善。P1、P2、P4、P6两侧MIDI完全相同，无需重复听；只有P3、P5改变。')
    elif candidate == 'motif_guided':
        page=page.replace('四小节续写：先接续，再展开','前奏动机提示：旋律连贯性对照')
        page=page.replace('每对前奏与续写前两小节相同。','每对前奏完全相同，四小节续写的节奏、音数与时值一致；音高与力度可能不同。')
        page=page.replace('这是开发原型，不是已证明的改善。','这是固定动机提示强度的一次原型，不是已证明的改善。请同时注意：更连贯了吗，还是只是重复前奏？')
    (target/'index.html').write_text(page,encoding='utf-8')
    print(f'Rendered {len(audit["pairs"])} pairs / {len(audit["pairs"])*4} WAVs; audit={audit["build"]}')


if __name__=='__main__':
    main()
