"""生成一个「盲听 A/B」测试页：不用懂乐理，也能判断生成得好不好。

    python scripts/make_listening_test.py --reports reports --out reports/listening_test \
        --model-report ft_pop909_t18_aug6 --scratch-report scratch_t18_aug6

两段测试：

    A. 「哪个是原曲」：真曲 vs 预训练微调（8 组）—— 衡量"骗不骗得过耳朵"，50% 为随机水平
    B. 「哪个更像人弹的 / 更连贯」：从零训练 vs 预训练微调（6 组）—— 衡量**预训练到底有没有用**，
       50% 表示听不出差别；这一段比 A 更容易出结论，也更适合放进课程展示。

两段的所有片段都渲染成**严格等长 16 秒**并从同一位置开始：
早先版本按 8 小节截取，模型更密 → 片段更短（9s vs 15s），长度本身就是线索。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.audio import render_piece, write_wav  # noqa: E402
from musicgen.metrics import PieceFeatures, compute_metrics  # noqa: E402
from musicgen.midi_io import read_smf  # noqa: E402

CLIP_SECONDS = 16.0
PREFIX_SECONDS = 8.0
SAMPLE_RATE = 22050


def short_metrics(piece) -> Dict[str, float]:
    m = compute_metrics(PieceFeatures(piece))
    return {
        "复调": round(m["mean_polyphony"], 2),
        "每小节音数": round(m["notes_per_bar"], 1),
        "不协和占比": round(m["harsh_interval_rate"], 3),
        "调内音比例": round(m["scale_consistency"], 3),
    }


def _fit_seconds(samples: np.ndarray, seconds: float) -> np.ndarray:
    target = int(seconds * SAMPLE_RATE)
    if len(samples) < target:
        return np.pad(samples, (0, target - len(samples)))
    return samples[:target]


def render_equal(piece, path: Path) -> None:
    """渲染成固定 16 秒：不足补静音、超出截断，保证 A/B 长度一致。"""
    write_wav(_fit_seconds(render_piece(piece), CLIP_SECONDS), path, sample_rate=SAMPLE_RATE)


def render_prefix(prompt_piece) -> np.ndarray:
    """取前奏最后 8 秒，作为两段对比共同的上下文。"""
    samples = render_piece(prompt_piece)
    target = int(PREFIX_SECONDS * SAMPLE_RATE)
    if len(samples) > target:
        return samples[-target:]
    return np.pad(samples, (target - len(samples), 0))


def render_with_prefix(prefix: np.ndarray, piece, path: Path) -> None:
    """前奏 + 0.15 秒间隔 + 16 秒续写。

    只听孤立片段很难判断"续写是否自然"；带上前奏，问题才成立。
    同一次对比里两段共用同一个前奏，差异只来自续写。
    """
    continuation = _fit_seconds(render_piece(piece), CLIP_SECONDS)
    gap = np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
    write_wav(np.concatenate([prefix * 0.9, gap, continuation]), path, sample_rate=SAMPLE_RATE)


def pairs_from_dirs(left_dir: Path, right_dir: Path, limit: int, kind: str) -> List[Dict]:
    """同一批曲目、同一位置的两段音频：left 目录 vs right 目录。"""
    if not left_dir.exists() or not right_dir.exists():
        return []
    out = []
    for name in sorted(p.name for p in left_dir.glob("*.mid"))[:limit]:
        if not (right_dir / name).exists():
            continue
        out.append(
            {
                "kind": kind,
                "name": name.replace(".mid", ""),
                "a": left_dir / name,
                "b": right_dir / name,
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--out", default="reports/listening_test")
    parser.add_argument("--data", default="data/processed", help="用于还原前奏的 token 数据")
    parser.add_argument("--model-report", default="ft_pop909_t18_aug6")
    parser.add_argument("--scratch-report", default="scratch_t18_aug6")
    parser.add_argument("--n-real", type=int, default=8)
    parser.add_argument("--n-modelpair", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    args = parser.parse_args()

    reports = Path(args.reports)
    model_samples = reports / args.model_report / "samples"
    scratch_samples = reports / args.scratch_report / "samples"
    if not model_samples.exists():
        print(f"[x] 找不到 {model_samples}，先跑 evaluate.py")
        return 1

    out = Path(args.out)
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    real_pairs = pairs_from_dirs(
        model_samples / "reference", model_samples / "model", args.n_real, "real_vs_model"
    )
    model_pairs = pairs_from_dirs(
        scratch_samples / "model", model_samples / "model", args.n_modelpair, "scratch_vs_model"
    )

    # 前奏：从 token 数据还原每首 test 曲的前 128 个 token，用正确拍号/速度解码
    prompts: Dict[str, object] = {}
    try:
        from musicgen.dataset import ProcessedData

        data = ProcessedData.load(args.data)
        tok = data.tokenizer()
        for name in data.splits["test"]:
            piece = data.pieces.get(name)
            if piece is None:  # 预训练语料没有 pieces.json
                continue
            sig = piece.time_signatures[0]
            bpm = piece.tempo_bpm_at(0)
            prompts[name] = tok.decode(
                data.tokens[name][: args.prompt_tokens],
                name=f"prompt_{name}",
                time_signature=(sig.numerator, sig.denominator),
                default_bpm=bpm,
            )
        print(f"[info] 载入 {len(prompts)} 首前奏")
    except Exception as exc:  # 前奏缺失时退化为原行为
        print(f"[warn] 无法载入前奏（{exc}），将只播放续写片段")

    def build(cards: List[Dict], prefix: str, left_label: str, right_label: str) -> List[Dict]:
        built = []
        for index, card in enumerate(cards, start=1):
            left_piece = read_smf(card["a"])
            right_piece = read_smf(card["b"])
            left_wav = clips / f"{prefix}{index}_L.wav"
            right_wav = clips / f"{prefix}{index}_R.wav"
            prompt_piece = prompts.get(card["name"])
            if prompt_piece is not None:
                prefix_audio = render_prefix(prompt_piece)
                render_with_prefix(prefix_audio, left_piece, left_wav)
                render_with_prefix(prefix_audio, right_piece, right_wav)
            else:
                render_equal(left_piece, left_wav)
                render_equal(right_piece, right_wav)
            left_is_a = rng.random() < 0.5
            a_file, b_file = (
                (left_wav.name, right_wav.name) if left_is_a else (right_wav.name, left_wav.name)
            )
            # 目标侧（"正确答案"）：A 段是真曲（左侧），B 段是预训练微调（右侧）
            target_is_left = card["kind"] == "real_vs_model"
            if target_is_left:
                correct = "a" if left_is_a else "b"
            else:
                correct = "b" if left_is_a else "a"
            # 展示用的标签/指标必须跟着随机化走，否则揭示时会张冠李戴
            a_label, a_metrics = (
                (left_label, short_metrics(left_piece))
                if left_is_a
                else (right_label, short_metrics(right_piece))
            )
            b_label, b_metrics = (
                (right_label, short_metrics(right_piece))
                if left_is_a
                else (left_label, short_metrics(left_piece))
            )
            built.append(
                {
                    "index": index,
                    "kind": card["kind"],
                    "name": card["name"],
                    "a": a_file,
                    "b": b_file,
                    "correct": correct,
                    "a_label": a_label,
                    "b_label": b_label,
                    "a_metrics": a_metrics,
                    "b_metrics": b_metrics,
                }
            )
        return built

    real_cards = build(real_pairs, "a", "真曲", "预训练微调")
    model_cards = build(model_pairs, "b", "从零训练", "预训练微调")

    calibration = []
    first = sorted(p.name for p in (model_samples / "reference").glob("*.mid"))[:1]
    if first:
        name = first[0]
        for label, folder in (
            ("真曲（参考）", model_samples / "reference"),
            ("从零训练", scratch_samples / "model"),
            ("预训练微调", model_samples / "model"),
        ):
            path = folder / name
            if not path.exists():
                continue
            wav = clips / f"calib_{label.replace('（参考）', '')}.wav"
            render_equal(read_smf(path), wav)
            calibration.append(
                {"label": label, "file": wav.name, "metrics": short_metrics(read_smf(path))}
            )

    html = render_html(real_cards, model_cards, calibration)
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / "trials.json").write_text(
        json.dumps({"real": real_cards, "model_pair": model_cards}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[ok] A 真曲 vs 模型 {len(real_cards)} 组、B 从零 vs 预训练 {len(model_cards)} 组 "
        f"→ {out / 'index.html'}"
    )
    return 0


def cards_html(cards: List[Dict], prefix: str, question: str) -> str:
    blocks = []
    for card in cards:
        blocks.append(
            f"""
    <section class="trial" data-key="{prefix}{card['index']}" data-kind="{card['kind']}" data-correct="{card['correct']}">
      <div class="trial-head">{prefix.upper()}{card['index']} <span class="muted">（{card['name']}）</span></div>
      <div class="players">
        <div class="player"><span class="tag">A</span><audio controls preload="none" src="clips/{card['a']}"></audio></div>
        <div class="player"><span class="tag">B</span><audio controls preload="none" src="clips/{card['b']}"></audio></div>
      </div>
      <div class="ask">{question}</div>
      <div class="choices">
        <button onclick="answer('{prefix}{card['index']}', 'a', this)">A</button>
        <button onclick="answer('{prefix}{card['index']}', 'b', this)">B</button>
        <button class="ghost" onclick="answer('{prefix}{card['index']}', '?', this)">听不出</button>
      </div>
      <div class="reveal hidden">
        <div class="verdict"></div>
        <div class="muted">A: {card['a_label']} · {fmt(card['a_metrics'])}<br>
        B: {card['b_label']} · {fmt(card['b_metrics'])}</div>
      </div>
    </section>"""
        )
    return "\n".join(blocks)


def render_html(real_cards: List[Dict], model_cards: List[Dict], calibration: List[Dict]) -> str:
    calib_html = "\n".join(
        f"""      <div class="calib">
        <div class="calib-title">{c['label']}</div>
        <audio controls preload="none" src="clips/{c['file']}"></audio>
        <div class="muted">{fmt(c['metrics'])}</div>
      </div>"""
        for c in calibration
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>盲听测试：AI 生成的钢琴，分不分得出来？</title>
<style>
  :root {{ --ink:#1f2328; --muted:#6b7280; --line:#e5e7eb; --accent:#2f6fb3; --bg:#fbfaf7; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif; line-height:1.6; }}
  .wrap {{ max-width:880px; margin:0 auto; padding:32px 20px 80px; }}
  h1 {{ font-size:26px; margin-bottom:4px; }}
  h2 {{ font-size:18px; margin-top:38px; border-bottom:1px solid var(--line); padding-bottom:6px; }}
  .muted {{ color:var(--muted); font-size:13px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:18px 20px; margin-top:16px; }}
  .calib {{ padding:10px 0; border-bottom:1px dashed var(--line); }}
  .calib:last-child {{ border-bottom:none; }}
  .calib-title {{ font-weight:600; }}
  audio {{ width:100%; margin-top:6px; }}
  .trial {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-top:16px; }}
  .trial-head {{ font-weight:600; }}
  .players {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:8px; }}
  .player {{ border:1px solid var(--line); border-radius:10px; padding:10px; }}
  .tag {{ display:inline-block; width:22px; height:22px; line-height:22px; text-align:center; border-radius:50%; background:var(--accent); color:#fff; font-size:12px; font-weight:600; }}
  .ask {{ margin-top:12px; font-weight:600; }}
  .choices {{ display:flex; gap:10px; margin-top:8px; }}
  button {{ border:1px solid var(--accent); background:var(--accent); color:#fff; border-radius:8px; padding:8px 18px; font-size:14px; cursor:pointer; }}
  button.ghost {{ background:#fff; color:var(--accent); }}
  button:disabled {{ opacity:.45; cursor:default; }}
  .hidden {{ display:none; }}
  .reveal {{ margin-top:12px; padding-top:10px; border-top:1px dashed var(--line); }}
  .verdict {{ font-weight:600; margin-bottom:4px; }}
  .ok {{ color:#2f855a; }} .bad {{ color:#c53030; }}
  .score {{ font-size:20px; font-weight:700; }}
  .bar {{ height:8px; background:var(--line); border-radius:4px; overflow:hidden; margin:8px 0 12px; }}
  .bar > div {{ height:100%; background:var(--accent); width:0; transition:width .3s; }}
</style></head>
<body><div class="wrap">
  <h1>盲听测试：AI 续写的钢琴，分得出来吗？</h1>
  <p class="muted">每组都先放<b>同一段 8 秒前奏</b>（真人作品），再分别接上两段 16 秒续写。
  所以你要判断的是「哪一段接得更自然」，而不是孤立地评判一段音乐。
  建议关注：①续写进来时节奏有没有突然变密/变碎 ②有没有突然的撞音 ③乐句有没有收束。</p>

  <h2>0. 校准（三段有标签）</h2>
  <div class="card">
{calib_html}
  </div>

  <h2>A. 哪一段的续写更像真人作品？（{len(real_cards)} 组）</h2>
  <p class="muted">每组一段是真曲的后续、一段是模型续写。随机水平 50%。</p>
  {cards_html(real_cards, 'a', '哪一段的续写更像真人作品？')}

  <h2>B. 哪一段接前奏更自然？（{len(model_cards)} 组）</h2>
          <p class="muted">两段<b>都是 AI 生成</b>：一段从零训练 VGM-92，一段 POP909 预训练后微调。
  这一组问的是「接得顺不顺」，而不是「像不像人」——50% = 听不出差别。</p>
  {cards_html(model_cards, 'b', '哪一段接前奏更自然？')}

  <h2>结果</h2>
  <div class="card"><div id="summary" class="muted">完成上面的选择后显示。</div></div>
</div>
<script>
const answers = {{}};
const total = document.querySelectorAll('.trial').length;
function answer(key, choice, btn) {{
  const section = document.querySelector(`.trial[data-key="${{key}}"]`);
  const correct = section.dataset.correct;
  section.querySelectorAll('.choices button').forEach(b => b.disabled = true);
  btn.style.outline = '2px solid #1f2328';
  const reveal = section.querySelector('.reveal');
  const verdict = section.querySelector('.verdict');
  const isA = key.startsWith('a');
  let cls = 'muted', text;
  if (choice === '?') {{
    text = '你选了「听不出」。';
  }} else if (choice === correct) {{
    cls = 'ok';
    text = isA ? '选对了：' + correct.toUpperCase() + ' 是原曲。'
               : '你更偏好「预训练微调」（' + correct.toUpperCase() + '）。';
  }} else {{
    cls = 'bad';
    text = isA ? '选错了：原曲是 ' + correct.toUpperCase() + '。'
               : '你更偏好「从零训练」。';
  }}
  verdict.className = 'verdict ' + cls;
  verdict.textContent = text;
  reveal.classList.remove('hidden');
  answers[key] = {{ section: isA ? 'A' : 'B', correct: choice === correct, unsure: choice === '?' }};
  update();
}}
function rate(list) {{
  const done = list.filter(x => !x.unsure);
  const hit = done.filter(x => x.correct).length;
  return {{ hit, n: done.length, pct: done.length ? Math.round(100 * hit / done.length) : 0, unsure: list.length - done.length }};
}}
function update() {{
  const el = document.getElementById('summary');
  const done = Object.keys(answers).length;
  if (done < total) {{ el.innerHTML = `已完成 ${{done}} / ${{total}} 组。`; return; }}
  const a = rate(Object.entries(answers).filter(([k]) => k.startsWith('a')).map(([, v]) => v));
  const b = rate(Object.entries(answers).filter(([k]) => k.startsWith('b')).map(([, v]) => v));
  const aComment = a.pct >= 85 ? '模型一听就露馅——这解释了为什么你觉得「难听」。'
    : a.pct >= 65 ? '大部分能听出来，但已经有几段骗到你了。'
    : '接近随机水平——这个测试已经区分不出模型和真曲。';
  const bComment = b.pct >= 75 ? '预训练带来的差别，人耳能明确听出来（对展示是好消息）。'
    : b.pct >= 58 ? '预训练略占优，但差别不压倒性。'
    : '两版听感难分，预训练的收益主要体现在客观指标上。';
  el.innerHTML = `
    <div class="score">A. 原曲识别：${{a.hit}} / ${{a.n}}（${{a.pct}}%，随机 50%）</div>
    <div class="bar"><div style="width:${{a.pct}}%"></div></div>
    <p>${{aComment}}${{a.unsure ? ` 另有 ${{a.unsure}} 组选了「听不出」。` : ''}}</p>
    <div class="score">B. 偏好预训练版：${{b.hit}} / ${{b.n}}（${{b.pct}}%，随机 50%）</div>
    <div class="bar"><div style="width:${{b.pct}}%"></div></div>
    <p>${{bComment}}${{b.unsure ? ` 另有 ${{b.unsure}} 组选了「听不出」。` : ''}}</p>`;
}}
</script></body></html>
"""


def fmt(m: Dict[str, float]) -> str:
    return " / ".join(f"{k} {v}" for k, v in m.items())


if __name__ == "__main__":
    raise SystemExit(main())
