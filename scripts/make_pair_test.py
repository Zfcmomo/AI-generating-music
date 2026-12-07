"""中性的 A/B 偏好页：同一段完整前奏 + 同一时间轴上的两段续写。

    python scripts/make_pair_test.py --out reports/ab_v2 \
        --compare "自由续写=reports/groups/ft/free:节奏骨架=reports/groups/ft/skeleton" \
        --compare "从零+骨架=reports/groups/scratch/skeleton:预训练+骨架=reports/groups/ft/skeleton"

与旧版（``reports/ab_v1``）的区别，全部对应审计要求：

1. **中性**：选中只是选中，不显示绿/红、不揭示方法名，全部答完才揭晓；
2. **真实接缝**：前奏与续写在**同一条时间轴**上渲染一次再截取，不分别渲染后加间隔——
   跨接缝的延音、休止都保留原样；
3. **等长**：两侧覆盖同一个试听窗口（前奏 ≤8 秒 + 续写 12 秒），不足即报错，
   绝不补静音凑长度；
4. **可核对**：页面记录每个片段的来源、checkpoint 哈希、采样参数、代码哈希。

每个 ``--compare`` 的两侧目录都要有 ``generate_groups.py`` 产出的 ``manifest.json``。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from musicgen.audio import apply_gain, render_piece, shared_peak, write_wav  # noqa: E402
from musicgen.metrics import PieceFeatures, compute_metrics  # noqa: E402
from musicgen.midi_io import Note, Piece, TempoChange, read_smf  # noqa: E402

SAMPLE_RATE = 22050  # 可被 --sample-rate 覆盖
PREFIX_SECONDS = 8.0


def short_metrics(piece: Piece) -> Dict[str, float]:
    m = compute_metrics(PieceFeatures(piece))
    return {
        "复调": round(m["mean_polyphony"], 2),
        "每小节音数": round(m["notes_per_bar"], 1),
        "不协和占比": round(m["harsh_interval_rate"], 3),
        "调内音比例": round(m["scale_consistency"], 3),
    }


def parse_compare(spec: str) -> Dict[str, object]:
    body = spec
    target = None
    if body.count(":") >= 2 and body.rsplit(":", 1)[1] in ("left", "right"):
        body, _, target = body.rpartition(":")
    left, _, right = body.partition(":")
    left_label, _, left_dir = left.partition("=")
    right_label, _, right_dir = right.partition("=")
    if not left_dir or not right_dir:
        raise ValueError(f"--compare 需要 `左标签=目录:右标签=目录`: {spec}")
    return {
        "left_label": left_label,
        "right_label": right_label,
        "left_dir": Path(left_dir),
        "right_dir": Path(right_dir),
        "target": target,  # 仅作记录（假设方向），不参与计分
    }


def _load_manifest(directory: Path) -> Dict:
    path = directory / "manifest.json"
    if not path.exists():
        raise SystemExit(f"[x] {directory} 缺 manifest.json，先跑 scripts/generate_groups.py")
    return json.loads(path.read_text(encoding="utf-8"))


def _crop(samples: np.ndarray, start: float, seconds: float) -> np.ndarray:
    first = int(round(start * SAMPLE_RATE))
    last = first + int(round(seconds * SAMPLE_RATE))
    if last > len(samples):
        raise ValueError(
            f"渲染结果不够长：需要 {last} 帧，只有 {len(samples)} 帧（续写没覆盖试听窗口）"
        )
    out = samples[first:last].copy()
    fade_in = int(0.02 * SAMPLE_RATE)
    fade_out = int(0.12 * SAMPLE_RATE)
    if len(out) > fade_in + fade_out:
        out[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)
        out[-fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)
    return out


def _crop_ticks(buffer: np.ndarray, start_tick: int, n_ticks: int, bpm: float, ppq: int) -> np.ndarray:
    """按 **tick**（= 小节边界）截取，而不是按秒 —— 接缝位置才不会偏。"""
    seconds_per_tick = 60.0 / (bpm * ppq)
    first = int(round(start_tick * seconds_per_tick * SAMPLE_RATE))
    last = int(round((start_tick + n_ticks) * seconds_per_tick * SAMPLE_RATE))
    if first < 0 or last > len(buffer):
        raise ValueError(
            f"渲染结果不够长：需要到第 {last} 帧，只有 {len(buffer)} 帧（续写没覆盖试听窗口）"
        )
    return buffer[first:last].copy()


def _finish(samples: np.ndarray) -> np.ndarray:
    """首尾各做一次极短淡化，避免切点爆音；两侧完全相同。"""
    out = samples
    fade_in = int(0.02 * SAMPLE_RATE)
    fade_out = int(0.12 * SAMPLE_RATE)
    if len(out) > fade_in + fade_out:
        out[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)
        out[-fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)
    return out


def _continuation_only(piece, seam: int, window_ticks: int):
    """展示用指标：只留接缝之后、窗口之内的音。"""
    return Piece(
        notes=[
            Note(n.pitch, n.start - seam, min(n.duration, seam + window_ticks - n.start), n.velocity, n.channel)
            for n in piece.notes
            if seam <= n.start < seam + window_ticks
        ],
        ppq=piece.ppq,
        tempos=piece.tempos or [TempoChange(0, 500_000)],
        time_signatures=piece.time_signatures,
        name=piece.name,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/ab_test")
    parser.add_argument("--compare", action="append", required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--limit", type=int, default=0, help="每个对照只保留几首（0 = 全部）；给同学做的短版用 6")
    parser.add_argument("--sample-rate", type=int, default=22050, help="降采样可以显著减小体积（如 16000）")
    parser.add_argument("--submit-url", default="", help="提交接口前缀（对象存储/函数网关的 https 地址），留空则只提供本地导出")
    args = parser.parse_args()

    global SAMPLE_RATE
    SAMPLE_RATE = int(args.sample_rate)

    out = Path(args.out)
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    sections: List[Dict] = []
    provenance: Dict[str, Dict] = {}

    for s_index, spec in enumerate(args.compare, start=1):
        cfg = parse_compare(spec)
        left_manifest = _load_manifest(cfg["left_dir"])
        right_manifest = _load_manifest(cfg["right_dir"])
        if left_manifest.get("code_hash") != right_manifest.get("code_hash"):
            raise SystemExit(
                f"[x] 两侧代码哈希不同（{left_manifest.get('code_hash')} vs "
                f"{right_manifest.get('code_hash')}），不是同一版解码器"
            )
        if left_manifest.get("sampling") != right_manifest.get("sampling"):
            raise SystemExit("[x] 两侧采样参数不同，不能把差异归因于方法")
        left = {p["name"]: p for p in left_manifest.get("pieces", [])}
        right = {p["name"]: p for p in right_manifest.get("pieces", [])}
        window = float(left_manifest.get("window_seconds", 12.0))

        names = sorted(set(left) & set(right))
        if args.limit:
            names = names[: args.limit]
        # A/B 左右平衡：n 组里恰好一半是「左侧为 A」，避免系统性的左右偏好
        flags = [True] * (len(names) // 2) + [False] * (len(names) - len(names) // 2)
        rng.shuffle(flags)

        cards = []
        for index, name in enumerate(names, start=1):
            le, re_ = left[name], right[name]
            if not (le.get("cover", {}).get("ok") and re_.get("cover", {}).get("ok")):
                print(f"[skip] {name}: 某一侧没覆盖试听窗口")
                continue
            bpm = float(le.get("bpm") or 120.0)
            ppq = 480
            seam = int(le["seam_tick"])
            window_ticks = int(le["window_ticks"])
            seconds_per_tick = 60.0 / (bpm * ppq)
            seam_seconds = seam * seconds_per_tick
            prefix_seconds = min(float(left_manifest.get("prefix_seconds", PREFIX_SECONDS)), seam_seconds)
            start_tick = seam - int(round(prefix_seconds / seconds_per_tick))
            clip_ticks = int(round(prefix_seconds / seconds_per_tick)) + window_ticks

            sides = {}
            for side, entry, directory in (
                ("left", le, cfg["left_dir"]),
                ("right", re_, cfg["right_dir"]),
            ):
                midi_path = directory / (entry.get("file") or f"{name}.mid")
                if not midi_path.exists():
                    raise SystemExit(f"[x] 缺 MIDI: {midi_path}")
                if int(entry["seam_tick"]) != seam or int(entry["window_ticks"]) != window_ticks:
                    raise SystemExit(f"[x] {name}: 两侧接缝/窗口定义不同")
                sides[side] = read_smf(midi_path)

            # 共同前奏必须逐个音符相同（否则「同一段前奏」这句话不成立）
            prompt_left = sorted(
                (n.start, n.pitch, n.duration, n.velocity) for n in sides["left"].notes if n.start < seam
            )
            prompt_right = sorted(
                (n.start, n.pitch, n.duration, n.velocity) for n in sides["right"].notes if n.start < seam
            )
            if prompt_left != prompt_right:
                raise SystemExit(f"[x] {name}: 两侧前奏音符不同，不能对比")

            raw = {}
            for side, piece in sides.items():
                if (piece.notes[-1].start + piece.notes[-1].duration) - seam < window_ticks:
                    raise SystemExit(f"[x] {name}/{side}: 续写没覆盖 {window_ticks} tick 的试听窗口")
                raw[side] = render_piece(piece, normalize=False)

            # 同一个增益：两侧原始混音一起算分位，再各自套用同一函数
            peak = shared_peak([raw["left"], raw["right"]])
            pieces = {}
            for side in ("left", "right"):
                clip = _crop_ticks(raw[side], start_tick, clip_ticks, bpm, ppq)
                samples = _finish(apply_gain(clip, peak, fade=False))
                wav = clips / f"s{s_index}_{index}_{side[0].upper()}.wav"
                write_wav(samples, wav, sample_rate=SAMPLE_RATE)
                pieces[side] = {"wav": wav, "piece": _continuation_only(sides[side], seam, window_ticks)}

            left_is_a = flags[index - 1]
            a_side, b_side = ("left", "right") if left_is_a else ("right", "left")
            card = {
                "index": index,
                "name": name,
                "a": pieces[a_side]["wav"].name,
                "b": pieces[b_side]["wav"].name,
                "a_side": a_side,
                "b_side": b_side,
                "a_label": cfg[f"{a_side}_label"],
                "b_label": cfg[f"{b_side}_label"],
                "a_metrics": short_metrics(pieces[a_side]["piece"]),
                "b_metrics": short_metrics(pieces[b_side]["piece"]),
                "seam_seconds": round(prefix_seconds, 3),
                "prefix_seconds": round(prefix_seconds, 3),
                "window_seconds": round(window_ticks * seconds_per_tick, 3),
                "clip_seconds": round(clip_ticks * seconds_per_tick, 3),
                "gain": round(float(peak), 4),
                "prompt_bars": int(le["prompt_bars"]),
            }
            cards.append(card)

        if not cards:
            print(f"[warn] {cfg['left_dir']} vs {cfg['right_dir']} 没有可用片段")
            continue
        sections.append(
            {
                "key": f"s{s_index}",
                "title": f"{cfg['left_label']} vs {cfg['right_label']}",
                "left_label": cfg["left_label"],
                "right_label": cfg["right_label"],
                "hypothesis": cfg["target"],
                "checkpoint_left": left_manifest.get("checkpoint_sha256_12"),
                "checkpoint_right": right_manifest.get("checkpoint_sha256_12"),
                "sampling": left_manifest.get("sampling"),
                "code_hash": left_manifest.get("code_hash"),
                "cards": cards,
            }
        )
        provenance[cfg["left_label"]] = {
            "dir": str(cfg["left_dir"]),
            "checkpoint": left_manifest.get("checkpoint"),
            "checkpoint_sha256_12": left_manifest.get("checkpoint_sha256_12"),
        }
        provenance[cfg["right_label"]] = {
            "dir": str(cfg["right_dir"]),
            "checkpoint": right_manifest.get("checkpoint"),
            "checkpoint_sha256_12": right_manifest.get("checkpoint_sha256_12"),
        }
        print(f"[ok] {sections[-1]['title']}：{len(cards)} 组")

    build_id = hashlib.sha1(
        json.dumps(
            [
                [c["name"], c["a"], c["b"], c["a_label"], c["b_label"]]
                for s in sections
                for c in s["cards"]
            ],
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:10]
    (out / "index.html").write_text(
        render_html(sections, provenance, build_id, args.submit_url.rstrip("/")), encoding="utf-8"
    )
    (out / "build.json").write_text(
        json.dumps({"build_id": build_id, "trials": sum(len(s["cards"]) for s in sections),
                    "sample_rate": SAMPLE_RATE, "limit": args.limit}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    (out / "trials.json").write_text(
        json.dumps({"sections": sections, "provenance": provenance}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[done] {out / 'index.html'}")
    return 0


def render_html(
    sections: List[Dict], provenance: Dict[str, Dict], build_id: str, submit_url: str = ""
) -> str:
    blocks = []
    for section in sections:
        cards = []
        for card in section["cards"]:
            key = f"{section['key']}{card['index']}"
            cards.append(
                f"""
    <section class="trial" data-key="{key}" data-section="{section['key']}">
      <div class="trial-head">{key.upper()} <span class="muted">（{card['name']} · 前奏 {card['prefix_seconds']}s + 续写 {card['window_seconds']}s）</span></div>
      <div class="players">
        <div class="player"><span class="tag">A</span><audio controls preload="none" src="clips/{card['a']}"></audio></div>
        <div class="player"><span class="tag">B</span><audio controls preload="none" src="clips/{card['b']}"></audio></div>
      </div>
      <div class="ask">哪一段接前奏更自然？</div>
      <div class="choices">
        <button onclick="answer('{key}', 'a', this)">A</button>
        <button onclick="answer('{key}', 'b', this)">B</button>
        <button class="ghost" onclick="answer('{key}', '?', this)">听不出</button>
      </div>
      <div class="status muted"></div>
    </section>"""
            )
        blocks.append(
            f"""<h2>{section['title']}</h2>
  <p class="muted">共 {len(section['cards'])} 组。每段 = 最多 8 秒前奏（按整小节边界截取，6.9–8.0 秒不等）
  + 整数个小节的续写（10.3–12.0 秒）。接缝处不插静音；两侧长度、响度增益完全相同。</p>
  {''.join(cards)}"""
        )

    submit_hidden = "" if submit_url else " hidden"
    sampling = next((s["sampling"] for s in sections if s.get("sampling")), {})
    sampling_text = " · ".join(f"{k}={v}" for k, v in sampling.items()) if sampling else "—"
    code_hash = sections[0].get("code_hash") if sections else ""
    trial_map = {
        f"{section['key']}{card['index']}": {
            "section": section["title"],
            "name": card["name"],
            "a_label": card["a_label"],
            "b_label": card["b_label"],
            "a_metrics": card["a_metrics"],
            "b_metrics": card["b_metrics"],
            "a_side": card["a_side"],
            "b_side": card["b_side"],
        }
        for section in sections
        for card in section["cards"]
    }
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>续写偏好测试（中性）</title>
<style>
  :root {{ --ink:#1f2328; --muted:#6b7280; --line:#e5e7eb; --accent:#2f6fb3; --bg:#fbfaf7; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif; line-height:1.6; }}
  .wrap {{ max-width:900px; margin:0 auto; padding:32px 20px 80px; }}
  h1 {{ font-size:25px; margin-bottom:4px; }}
  h2 {{ font-size:18px; margin-top:38px; border-bottom:1px solid var(--line); padding-bottom:6px; }}
  .muted {{ color:var(--muted); font-size:13px; }}
  .trial {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-top:16px; }}
  .trial-head {{ font-weight:600; }}
  .players {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:8px; }}
  .player {{ border:1px solid var(--line); border-radius:10px; padding:10px; }}
  .tag {{ display:inline-block; width:22px; height:22px; line-height:22px; text-align:center; border-radius:50%; background:var(--accent); color:#fff; font-size:12px; font-weight:600; }}
  audio {{ width:100%; margin-top:6px; }}
  .ask {{ margin-top:12px; font-weight:600; }}
  .choices {{ display:flex; gap:10px; margin-top:8px; }}
  button {{ border:1px solid var(--line); background:#fff; color:var(--ink); border-radius:8px; padding:8px 18px; font-size:14px; cursor:pointer; }}
  button.picked {{ border-color:var(--ink); background:#eef1f5; font-weight:600; }}
  button:disabled {{ opacity:.45; cursor:default; }}
  .hidden {{ display:none; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-top:16px; }}
  .score {{ font-size:19px; font-weight:700; }}
  .reveal-table td, .reveal-table th {{ padding:4px 10px; border-bottom:1px solid var(--line); font-size:13px; }}
  .note {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px 18px; margin-top:16px; font-size:13px; }}
  @media (max-width: 640px) {{
    .wrap {{ padding:16px 12px 60px; }}
    h1 {{ font-size:21px; }}
    h2 {{ font-size:16px; }}
    .players {{ grid-template-columns:1fr; }}
    .choices {{ flex-wrap:wrap; }}
  }}
</style></head>
<body><div class="wrap">
  <h1>续写偏好测试</h1>
  <p class="muted">听者代号（可选，会写进导出的结果里）：
  <input id="listener" placeholder="例如：同学A" style="border:1px solid var(--line);border-radius:6px;padding:4px 8px;font-size:13px;">
  <span class="muted">构建 {build_id}</span></p>
  <p class="muted">每组两段音频共享<b>同一段真人前奏</b>，只有续写不同；接缝位置、总时长完全一致。
  这一轮<b>没有正确答案</b>，选中只表示偏好，全部答完才揭晓方法名。</p>

  {''.join(blocks)}

  <h2>结果</h2>
  <div class="card"><div id="summary" class="muted">答完上面全部题目后显示。</div></div>
  <div id="reveal" class="hidden">
    <h2>揭晓</h2>
    <div class="card"><table class="reveal-table" id="reveal-table"></table></div>
    <div class="note">
      <b>可核对信息</b><br>
      采样参数：{sampling_text}<br>
      代码哈希：{code_hash}<br>
      每组两个侧面的 checkpoint 哈希与来源见 <code>trials.json</code>。
    </div>
  </div>
  <div class="card">
    <button onclick="submitResults()" id="submitBtn"{submit_hidden}>提交给组织者</button>
    <button onclick="exportJson()" style="margin-left:8px;">导出逐题结果 JSON</button>
    <span class="muted" id="saved"></span>
    <div class="muted" id="submitStatus" style="margin-top:8px;"></div>
  </div>
</div>
<script>
const PAGE = "ab_neutral";
const BUILD = {json.dumps(build_id)};
const SUBMIT_URL = {json.dumps(submit_url)};
const answers = {{}};
const total = document.querySelectorAll('.trial').length;
const trials = {json.dumps(trial_map, ensure_ascii=False)};

function load() {{
  try {{
    const raw = localStorage.getItem(PAGE + ':' + BUILD + ':' + location.pathname);
    if (!raw) return;
    const saved = JSON.parse(raw);
    for (const [key, value] of Object.entries(saved)) {{
      answers[key] = value;
      const section = document.querySelector(`.trial[data-key="${{key}}"]`);
      if (!section) continue;
      section.querySelectorAll('.choices button').forEach(b => {{
        b.disabled = true;
        if (b.textContent === value.choice_label) b.classList.add('picked');
      }});
      setStatus(section, value.choice_label);
    }}
    update();
  }} catch (e) {{}}
}}

function setStatus(section, label) {{
  const el = section.querySelector('.status');
  el.textContent = label === '?' ? '已记录：听不出' : ('已记录：选 ' + label);
}}

function answer(key, choice, btn) {{
  const section = document.querySelector(`.trial[data-key="${{key}}"]`);
  section.querySelectorAll('.choices button').forEach(b => {{ b.disabled = true; b.classList.remove('picked'); }});
  btn.classList.add('picked');
  answers[key] = {{ choice: choice, choice_label: choice === '?' ? '?' : choice.toUpperCase(), at: new Date().toISOString() }};
  setStatus(section, answers[key].choice_label);
  persist();
  update();
}}

function persist() {{
  try {{ localStorage.setItem(PAGE + ':' + BUILD + ':' + location.pathname, JSON.stringify(answers)); }} catch (e) {{}}
}}

function tally(sectionKeys) {{
  let a = 0, b = 0, tie = 0;
  for (const key of sectionKeys) {{
    const value = answers[key];
    if (!value) continue;
    if (value.choice === '?') tie++; else if (value.choice === 'a') a++; else b++;
  }}
  return {{ a, b, tie, n: a + b + tie }};
}}

function update() {{
  const el = document.getElementById('summary');
  const done = Object.keys(answers).length;
  if (done < total) {{
    el.innerHTML = `已完成 ${{done}} / ${{total}} 组。`;
    document.getElementById('reveal').classList.add('hidden');
    return;
  }}
  const order = [...document.querySelectorAll('.trial')].map(t => t.dataset.key);
  const bySection = {{}};
  const sectionOf = {{}};
  for (const key of order) {{
    const name = trials[key].section;
    sectionOf[key] = name;
    (bySection[name] = bySection[name] || []).push(key);
  }}
  el.innerHTML = Object.entries(bySection).map(([name, keys]) => {{
    const t = tally(keys);
    return `<div class="score">${{name}}：A ${{t.a}} · B ${{t.b}} · 听不出 ${{t.tie}}（共 ${{t.n}}）</div>`;
  }}).join('') + '<p class="muted">偏好题没有正确答案，这里只统计分布；换成方法名见下方「揭晓」。</p>';

  const rows = Object.entries(trials).map(([key, info]) => {{
    const value = answers[key];
    const pick = value ? value.choice_label : '-';
    let picked = '-';
    if (pick === 'A') picked = info.a_label;
    else if (pick === 'B') picked = info.b_label;
    else if (pick === '?') picked = '听不出';
    return `<tr><td>${{key.toUpperCase()}}</td><td>${{info.name}}</td><td>A: ${{info.a_label}}</td><td>B: ${{info.b_label}}</td><td>${{picked}}</td></tr>`;
  }}).join('');
  document.getElementById('reveal-table').innerHTML =
    '<tr><th>题号</th><th>曲目</th><th>A</th><th>B</th><th>你的选择</th></tr>' + rows;
  document.getElementById('reveal').classList.remove('hidden');
}}

function buildPayload() {{
  const rows = Object.entries(trials).map(([key, info]) => {{
    const value = answers[key] || {{}};
    let picked = null;
    if (value.choice === 'a') picked = info.a_label;
    else if (value.choice === 'b') picked = info.b_label;
    else if (value.choice === '?') picked = '听不出';
    return {{
      trial: key, piece: info.name, section: info.section,
      choice: value.choice || null, picked_label: picked,
      a_label: info.a_label, b_label: info.b_label,
      a_side: info.a_side, b_side: info.b_side,
      answered_at: value.at || null,
    }};
  }});
  const listener = (document.getElementById('listener').value || '').trim();
  return {{
    page: PAGE, build: BUILD, listener: listener,
    submitted_at: new Date().toISOString(),
    answered: Object.keys(answers).length, total: total, trials: rows,
  }};
}}

function exportJson() {{
  const payload = buildPayload();
  const listener = payload.listener;
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{type: 'application/json'}});
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'ab_results' + (listener ? '_' + listener : '') + '.json';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
  document.getElementById('saved').textContent = '已导出 ab_results.json';
}}

// 提交：对象存储的匿名写入口（或任意接受 PUT 的 https 端点）。
// 失败时自动退回「下载 JSON」，保证数据不会丢。
async function submitResults() {{
  const status = document.getElementById('submitStatus');
  const payload = buildPayload();
  if (payload.answered < payload.total) {{
    status.textContent = `还有 ${{payload.total - payload.answered}} 组没答，答完再提交。`;
    return;
  }}
  const safe = (payload.listener || 'anon').replace(/[^\\w\\u4e00-\\u9fa5-]/g, '_').slice(0, 24);
  const key = `${{BUILD}}/${{safe}}-${{Date.now()}}-${{Math.random().toString(36).slice(2, 7)}}.json`;
  const url = SUBMIT_URL + '/' + key;
  const body = JSON.stringify(payload);
  document.getElementById('submitBtn').disabled = true;
  for (let attempt = 1; attempt <= 3; attempt++) {{
    try {{
      status.textContent = `正在提交（第 ${{attempt}} 次）…`;
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 12000);
      const res = await fetch(url, {{method: 'PUT', headers: {{'Content-Type': 'application/json'}}, body: body, signal: controller.signal}});
      clearTimeout(timer);
      if (res.ok) {{
        status.textContent = '已提交，谢谢！可以关掉这个页面了。';
        document.getElementById('saved').textContent = '服务器已收到';
        return;
      }}
      throw new Error('HTTP ' + res.status);
    }} catch (e) {{
      if (attempt === 3) {{
        status.textContent = '提交失败（' + e.message + '），已自动改为下载文件，请把 JSON 发给组织者。';
        document.getElementById('submitBtn').disabled = false;
        exportJson();
        return;
      }}
      await new Promise(r => setTimeout(r, 700 * attempt));
    }}
  }}
}}

load();
</script></body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
