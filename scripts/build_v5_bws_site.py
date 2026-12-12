"""Build the v5 3-Track Anonymous Blind Listening site (Approval + Best Choice).

Reads 4 representative piano continuation pieces (3 equal-loudness WAVs per piece:
scratch, ft_pop909, and human_ref; never keynorm) and emits:
  1. A strictly zero-leak static website under ``--out`` (default: ``reports/pages_v5_bws``)
     containing ONLY anonymous slots X/Y/Z, serial in-memory Blob audio caching
     (``preload="none"`` + ``data-src``), and zero model identifiers or answer mappings.
  2. The private answer key under ``--key-out`` (default: ``secret/v5_bws_answer_key.json``),
     which is gitignored and never published to GitHub Pages.

Example:
    python scripts/build_v5_bws_site.py \
        --audit-dir reports/v5_listening_audit \
        --replace-piece "FF3_Third_Phase_Final_(Piano)=reports/audition/sandy_seed1337" \
        --out reports/pages_v5_bws \
        --key-out secret/v5_bws_answer_key.json \
        --config reports/pages/submission-config.json
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import secrets
import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SLOTS: Tuple[str, str, str] = ("X", "Y", "Z")
SYSTEM_SUFFIXES: Tuple[Tuple[str, str], ...] = (
    ("scratch_t18_aug6", "A_scratch.wav"),
    ("ft_pop909_t18_aug6", "B_ft_pop909.wav"),
    ("human_ref", "human_ref.wav"),
)
AUDITION_SYSTEM_FILES: Tuple[Tuple[str, str], ...] = (
    ("scratch_t18_aug6", "01_scratch.wav"),
    ("ft_pop909_t18_aug6", "02_ft_pop909.wav"),
    ("human_ref", "00_origin.wav"),
)
SYSTEM_IDS: Tuple[str, ...] = tuple(sys_id for sys_id, _ in SYSTEM_SUFFIXES)

DEFAULT_AUDIT_DIR = Path("reports/v5_listening_audit")
DEFAULT_REPLACE_PIECES: Dict[str, Path] = {
    "FF3_Third_Phase_Final_(Piano)": Path("reports/audition/sandy_seed1337"),
}

DEFAULT_PAGE = "v5_bws"
DEFAULT_PROTOCOL = "3-track-approval-best"

# Case-insensitive forbidden strings that must NEVER appear in any public file or filename.
FORBIDDEN_TOKENS: Tuple[str, ...] = (
    "scratch",
    "ft_pop909",
    "human_ref",
    "keynorm",
    "pop909",
    "maestro",
    "节奏骨架",
    "t18_aug6",
    "从零",
    "微调",
    "预训练",
    "answer_key",
)


def _write_salted_wav(src_path: Path, dst_path: Path, rng: random.Random) -> None:
    """Write an anonymous PCM WAV with 1-16 trailing silent frames (<0.7 ms) so
    public clips never match local source WAV hashes byte-for-byte while staying audibly identical."""
    with wave.open(str(src_path), "rb") as rf:
        params = rf.getparams()
        frames = rf.readframes(params.nframes)
    pad_frames = rng.randint(1, 16)
    silence = b"\x00" * (pad_frames * params.nchannels * params.sampwidth)
    with wave.open(str(dst_path), "wb") as wf:
        wf.setnchannels(params.nchannels)
        wf.setsampwidth(params.sampwidth)
        wf.setframerate(params.framerate)
        wf.writeframes(frames + silence)


def _wav_info(path: Path) -> Tuple[int, int, float]:
    """Return (sample_rate, channels, duration_seconds) for a PCM WAV file."""
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.getnframes()
    duration = round(frames / float(rate), 2) if rate > 0 else 0.0
    return rate, channels, duration


def _load_audition_replacement(audition_dir: Path) -> Tuple[str, float, Dict[str, Path]]:
    """Load piece metadata and the 3 allowed system WAVs from an audition directory."""
    if not audition_dir.is_dir():
        raise FileNotFoundError(f"Replacement audition directory not found: {audition_dir}")
    metrics_path = audition_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics.json in audition directory: {metrics_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
    if not isinstance(metrics, dict) or "seam_sec" not in metrics:
        raise ValueError(f"Invalid metrics.json (missing seam_sec): {metrics_path}")

    piece = str(metrics.get("piece") or audition_dir.name).strip()
    if not piece:
        raise ValueError(f"Empty piece name in {metrics_path}")
    seam_sec = round(float(metrics["seam_sec"]), 2)

    sys_files: Dict[str, Path] = {}
    for sys_id, filename in AUDITION_SYSTEM_FILES:
        wav_path = audition_dir / filename
        if not wav_path.is_file():
            raise FileNotFoundError(
                f"Missing required WAV for replacement piece '{piece}' ({sys_id}): {wav_path}"
            )
        sys_files[sys_id] = wav_path
    return piece, seam_sec, sys_files


def parse_replace_piece_args(specs: Sequence[str]) -> Dict[str, Path]:
    """Parse ``OLD_SONG=AUDITION_DIR`` CLI specs into a mapping."""
    mapping: Dict[str, Path] = {}
    for raw in specs:
        if "=" not in raw:
            raise ValueError(
                f"Invalid --replace-piece format '{raw}' (expected OLD_SONG=AUDITION_DIR)"
            )
        old_key, dir_str = raw.split("=", 1)
        old_key = old_key.strip()
        dir_str = dir_str.strip()
        if not old_key or not dir_str:
            raise ValueError(
                f"Invalid --replace-piece format '{raw}' (expected non-empty OLD_SONG=AUDITION_DIR)"
            )
        mapping[old_key] = Path(dir_str)
    return mapping


def _build_submission_js() -> str:
    """Return the self-contained result transport script (zero model strings)."""
    return """/* Result transport for 3-track approval + best blind listening site.
 * Reads PAGE, BUILD, and resultData() from index.html.
 *
 * Backend configured in submission-config.json:
 *   {"mode": "obs", "bucket_url": "https://<bucket>.obs.../ab"}
 *       -> PUT JSON to ${bucket_url}/${BUILD}/${safeName(listener)}-${submission_id}.json
 */
(() => {
  const VALID_SLOTS = ['X', 'Y', 'Z'];

  const button = document.getElementById('submit-results');
  const status = document.getElementById('submit-status');
  const receiptBox = document.getElementById('submit-receipt');
  const listener = document.getElementById('listener');
  const storageKey = PAGE + ':submission:' + BUILD + ':' + location.pathname;

  let saved = null;
  let transport = null;
  let sending = false;

  try {
    saved = JSON.parse(localStorage.getItem(storageKey) || 'null');
  } catch (e) {
    saved = null;
  }
  if (saved && saved.payload && typeof saved.payload.listener === 'string' && !listener.value) {
    listener.value = saved.payload.listener;
  }

  function remember() {
    try {
      localStorage.setItem(storageKey, JSON.stringify(saved));
    } catch (e) {}
  }

  function makeUuid() {
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
      return crypto.randomUUID();
    }
    if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
      const bytes = new Uint8Array(16);
      crypto.getRandomValues(bytes);
      bytes[6] = (bytes[6] & 0x0f) | 0x40;
      bytes[8] = (bytes[8] & 0x3f) | 0x80;
      const hex = Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
      return hex.slice(0, 8) + '-' + hex.slice(8, 12) + '-' + hex.slice(12, 16) + '-' +
        hex.slice(16, 20) + '-' + hex.slice(20);
    }
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, ch => {
      const r = (Math.random() * 16) | 0;
      return (ch === 'x' ? r : (r & 0x3) | 0x8).toString(16);
    });
  }

  function transportId() {
    if (!transport) return '';
    return 'obs:' + transport.bucket_url;
  }

  function safeName(value) {
    return (value || 'anon').replace(/[^0-9A-Za-z\\u4e00-\\u9fa5_-]/g, '_').slice(0, 32) || 'anon';
  }

  function isGoodValid(row) {
    if (!row || !Array.isArray(row.good) || typeof row.good_none !== 'boolean') return false;
    const seen = new Set();
    for (const s of row.good) {
      if (!VALID_SLOTS.includes(s) || seen.has(s)) return false;
      seen.add(s);
    }
    if (row.good_none) {
      return row.good.length === 0;
    }
    return row.good.length > 0;
  }

  function isTrialValid(row) {
    return Boolean(
      row &&
      isGoodValid(row) &&
      VALID_SLOTS.includes(row.best)
    );
  }

  function isPayloadComplete(payload) {
    return Boolean(
      payload &&
      Array.isArray(payload.trials) &&
      payload.trials.length > 0 &&
      payload.trials.every(isTrialValid)
    );
  }

  function lockEditing(locked) {
    listener.disabled = locked;
    document.body.classList.toggle('is-submitted', locked);
    document.querySelectorAll('.choice-pill').forEach(btn => {
      btn.disabled = locked;
    });
  }

  function refresh() {
    if (saved && saved.status === 'submitted' && transport && saved.target && saved.target !== transportId()) {
      saved.status = 'pending';
      delete saved.receipt;
      remember();
    }
    const payload = resultData();
    const rows = payload.trials || [];
    const complete = isPayloadComplete(payload);
    const isSubmitted = Boolean(saved && saved.status === 'submitted');

    button.disabled = !complete || !transport || sending || isSubmitted;
    lockEditing(isSubmitted);

    if (isSubmitted) {
      const sid = (saved.receipt && saved.receipt.submission_id) ||
        (saved.payload && saved.payload.submission_id) || '';
      button.textContent = '已提交';
      status.textContent = '提交成功，感谢参与盲听测评！组织者已可收到你的结果。';
      if (receiptBox) {
        receiptBox.hidden = false;
        receiptBox.innerHTML = '提交回执编号：<code>' + sid.slice(0, 8) + '</code>' +
          ' <span class="muted">（完整 ID：' + sid + '）</span>';
      }
    } else {
      if (receiptBox) receiptBox.hidden = true;
      if (sending) {
        button.textContent = '正在提交…';
      } else if (!complete) {
        const doneCount = rows.filter(isTrialValid).length;
        button.textContent = '提交结果';
        status.textContent = '请先完成全部 ' + rows.length + ' 题的两项选择（当前已完成 ' +
          doneCount + ' / ' + rows.length + ' 题）。';
      } else if (!transport) {
        button.textContent = '提交结果';
      } else {
        button.textContent = saved && saved.payload ? '重试提交' : '提交结果';
        status.textContent = saved && saved.payload
          ? '上次提交尚未确认，点击「重试提交」即可补发（不会重复计数）。'
          : '全部 ' + rows.length + ' 题已完成，点击「提交结果」即可发送给组织者。';
      }
    }
  }

  document.addEventListener('click', () => { if (!sending) refresh(); });
  document.addEventListener('bws-change', () => { if (!sending) refresh(); });
  listener.addEventListener('input', () => { if (!sending) refresh(); });

  async function send(payload) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 25000);
    try {
      const objectUrl = transport.bucket_url + '/' + BUILD + '/' + safeName(payload.listener) +
        '-' + payload.submission_id + '.json';
      const response = await fetch(objectUrl, {
        method: 'PUT',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
        signal: controller.signal,
        credentials: 'omit',
      });
      if (!response.ok) throw Error('http_' + response.status);
      return {ok: true, submission_id: payload.submission_id, object: objectUrl};
    } finally {
      clearTimeout(timer);
    }
  }

  button.addEventListener('click', async () => {
    if (sending || !transport || (saved && saved.status === 'submitted')) return;
    const current = resultData();
    if (!isPayloadComplete(current)) {
      refresh();
      return;
    }
    const submissionId = (saved && saved.payload && saved.payload.submission_id) || makeUuid();
    saved = {
      status: 'pending',
      payload: Object.assign({}, current, {
        submission_id: submissionId,
        submitted_at: new Date().toISOString(),
      }),
    };
    remember();

    sending = true;
    refresh();
    status.textContent = '正在提交，请稍候…';
    try {
      saved.receipt = await send(saved.payload);
      saved.status = 'submitted';
      saved.target = transportId();
      sending = false;
      remember();
      refresh();
    } catch (error) {
      sending = false;
      remember();
      refresh();
      status.textContent = '尚未确认提交成功（' + (error.message || 'network') +
        '）。你的选择已自动保存在当前浏览器，可换网络后点击「重试提交」，或使用下方「导出本地 JSON（备用）」发给组织者。';
    }
  });

  refresh();
  fetch('./submission-config.json', {cache: 'no-store'})
    .then(response => {
      if (!response.ok) throw Error('config_unavailable');
      return response.json();
    })
    .then(config => {
      if (config.mode === 'obs') {
        const url = new URL(config.bucket_url);
        const local = url.protocol === 'http:' && ['127.0.0.1', 'localhost'].includes(url.hostname);
        if (url.protocol !== 'https:' && !local) throw Error('invalid_endpoint');
        transport = {mode: 'obs', bucket_url: url.href.replace(/\\/$/, '')};
      } else {
        throw Error('unsupported_mode');
      }
      refresh();
    })
    .catch(() => {
      status.textContent = '在线提交服务暂未就绪或网络受限。答案会自动保留在浏览器，可稍后刷新重试，或直接点击「导出本地 JSON（备用）」。';
    });
})();
"""


def _render_trial_html(trial: Dict, total_trials: int) -> str:
    """Render one anonymous 3-track approval + best choice trial section."""
    tid = html.escape(trial["trial"])
    idx = trial["index"]
    piece = html.escape(trial["piece"])
    seam_sec = float(trial["seam_sec"])
    clip_sec = float(trial["clip_sec"])
    seam_disp = f"{seam_sec:.1f}"
    clip_disp = f"{clip_sec:.1f}"

    players_html = []
    for slot in SLOTS:
        clip_url = html.escape(trial["clips"][slot])
        clip_key = html.escape(f"{trial['trial']}_{slot}")
        players_html.append(
            f"""        <div class="player" data-slot="{slot}" data-clip-key="{clip_key}">
          <div class="player-top">
            <div class="player-label"><span class="slot-badge slot-{slot}">{slot}</span><span>片段 {slot}</span></div>
            <button type="button" class="clip-status is-idle" data-role="clip-status" data-clip-key="{clip_key}" title="音频缓存状态">待加载</button>
          </div>
          <div class="player-actions">
            <button type="button" class="play-btn" data-trial="{tid}" data-slot="{slot}" data-clip-key="{clip_key}">播放</button>
            <button type="button" class="seam-btn" data-trial="{tid}" data-slot="{slot}" data-clip-key="{clip_key}" data-seam="{seam_sec:.2f}" title="跳至接缝前 1.5 秒处播放，方便直接对比续写">从接缝处听 ({seam_disp}s)</button>
          </div>
          <audio controls preload="none" data-src="{clip_url}" data-trial="{tid}" data-slot="{slot}" data-clip-key="{clip_key}"></audio>
        </div>"""
        )

    players_block = "\n".join(players_html)

    def _pills(field: str, options: Sequence[Tuple[str, str]]) -> str:
        items = []
        for val, label in options:
            extra_cls = " ghost-pill" if val == "NONE" else ""
            items.append(
                f'<button type="button" class="choice-pill{extra_cls}" '
                f'data-trial="{tid}" data-field="{field}" data-value="{html.escape(val)}" '
                f'aria-pressed="false">{html.escape(label)}</button>'
            )
        return "\n            ".join(items)

    good_opts = [(s, f"片段 {s}") for s in SLOTS] + [("NONE", "都不太行")]
    best_opts = [(s, f"片段 {s}") for s in SLOTS]

    return f"""    <section class="trial" data-trial="{tid}" data-seam="{seam_sec:.2f}">
      <div class="trial-head">
        <div>
          <span class="trial-num">第 {idx}/{total_trials} 题</span>
          <span class="trial-piece">{piece}</span>
        </div>
        <span class="trial-badge" data-role="badge">未完成</span>
      </div>
      <div class="trial-meta">前奏 0.0–{seam_disp}s 相同，<strong>{seam_disp}s 后进入续写</strong>（全长 {clip_disp}s · 等响对比）</div>
      <div class="players">
{players_block}
      </div>
      <div class="questions">
        <div class="q-row" data-q="good">
          <div class="q-label"><span class="q-tag q-good">多选</span>哪些片段听起来比较自然、不错？（可多选；如都不满意可选“都不太行”）</div>
          <div class="pills">
            {_pills("good", good_opts)}
          </div>
        </div>
        <div class="q-row" data-q="best">
          <div class="q-label"><span class="q-tag q-best">单选</span>如果只能选一个，哪一段整体最好听 / 最自然？（单选）</div>
          <div class="pills">
            {_pills("best", best_opts)}
          </div>
        </div>
      </div>
      <div class="trial-hint" data-role="hint" role="status" aria-live="polite"></div>
    </section>"""


def _render_index_html(build_id: str, page_id: str, protocol: str, public_trials: List[Dict]) -> str:
    """Render the self-contained warm-paper HTML page with serial Blob preloading and zero leakage."""
    total = len(public_trials)
    total_clips = total * len(SLOTS)
    trials_markup = "\n".join(_render_trial_html(t, total) for t in public_trials)
    client_trials = [
        {
            "trial": t["trial"],
            "index": t["index"],
            "piece": t["piece"],
            "seam_sec": t["seam_sec"],
            "clip_sec": t["clip_sec"],
        }
        for t in public_trials
    ]
    trials_json_js = json.dumps(client_trials, ensure_ascii=False)
    build_js = json.dumps(build_id, ensure_ascii=False)
    page_js = json.dumps(page_id, ensure_ascii=False)
    protocol_js = json.dumps(protocol, ensure_ascii=False)
    build_escaped = html.escape(build_id)

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI 钢琴续写匿名盲听测评（v5 三轨对比）</title>
  <style>
    :root {{
      --bg: #fcfbf9;
      --card: #ffffff;
      --ink: #1e242b;
      --muted: #646c75;
      --line: #e6e2da;
      --line-strong: #cfc9be;
      --accent: #2b5f8a;
      --accent-soft: #eef5fb;
      --good: #2d6a8e;
      --good-soft: #edf5fa;
      --best: #1f6f54;
      --best-soft: #ebf7f2;
      --none: #6b5d52;
      --none-soft: #f5f1ec;
      --warn: #8c5a18;
      --warn-soft: #fdf6e9;
      --err: #a84232;
      --err-soft: #fdf0ee;
      --radius: 14px;
    }}
    * {{ box-sizing: border-box; }}
    html {{ -webkit-text-size-adjust: 100%; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      line-height: 1.6;
    }}
    .wrap {{
      max-width: 980px;
      margin: 0 auto;
      padding: 28px 18px 88px;
    }}
    .hero {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 24px 24px 20px;
      box-shadow: 0 1px 3px rgba(30, 36, 43, 0.04);
    }}
    .hero-top {{
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px 14px;
    }}
    h1 {{
      margin: 0;
      font-size: 24px;
      letter-spacing: -0.01em;
      line-height: 1.3;
    }}
    .build-tag {{
      font-size: 12px;
      color: var(--muted);
      background: var(--bg);
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 2px 10px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    .lead {{
      margin: 12px 0 8px;
      font-size: 15px;
      color: var(--ink);
    }}
    .sub-note {{
      margin: 6px 0 0;
      font-size: 13px;
      color: var(--muted);
    }}
    .cache-bar {{
      margin-top: 14px;
      padding: 9px 12px;
      border-radius: 10px;
      background: #f8f6f1;
      border: 1px solid var(--line);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px 14px;
      font-size: 13px;
      color: var(--muted);
    }}
    .cache-bar strong {{
      color: var(--ink);
      font-weight: 600;
    }}
    .cache-meter {{
      flex: 1 1 180px;
      max-width: 260px;
      height: 6px;
      background: #e9e4da;
      border-radius: 999px;
      overflow: hidden;
    }}
    .cache-meter-fill {{
      height: 100%;
      width: 0%;
      background: var(--accent);
      border-radius: 999px;
      transition: width 0.25s ease, background 0.25s ease;
    }}
    .cache-meter-fill.is-done {{
      background: var(--best);
    }}
    .listener-bar {{
      margin-top: 14px;
      padding-top: 14px;
      border-top: 1px dashed var(--line);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px 12px;
    }}
    .listener-bar label {{
      font-size: 14px;
      font-weight: 600;
    }}
    .listener-bar input {{
      flex: 1 1 200px;
      max-width: 280px;
      border: 1px solid var(--line-strong);
      border-radius: 8px;
      padding: 8px 11px;
      font-size: 14px;
      background: #fff;
      color: var(--ink);
    }}
    .listener-bar input:focus {{
      outline: 2px solid rgba(43, 95, 138, 0.25);
      border-color: var(--accent);
    }}
    .listener-bar input:disabled {{
      background: #f5f3ef;
      color: var(--muted);
    }}
    .trials-list {{
      margin-top: 18px;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }}
    .trial {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 20px 22px 18px;
      box-shadow: 0 1px 3px rgba(30, 36, 43, 0.04);
      transition: border-color 0.18s ease;
    }}
    .trial.is-complete {{
      border-color: #b9d8cb;
    }}
    .trial-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }}
    .trial-num {{
      font-weight: 700;
      font-size: 17px;
      margin-right: 10px;
    }}
    .trial-piece {{
      font-size: 14px;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      word-break: break-all;
    }}
    .trial-badge {{
      font-size: 12px;
      font-weight: 600;
      padding: 3px 10px;
      border-radius: 999px;
      background: #f3f1ec;
      color: var(--muted);
    }}
    .trial.is-complete .trial-badge {{
      background: var(--best-soft);
      color: var(--best);
    }}
    .trial-meta {{
      margin-top: 6px;
      font-size: 13.5px;
      color: var(--muted);
    }}
    .trial-meta strong {{
      color: var(--ink);
      font-weight: 600;
    }}
    .players {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-top: 14px;
    }}
    .player {{
      background: #faf8f4;
      border: 1px solid var(--line);
      border-radius: 11px;
      padding: 11px 12px 10px;
      min-width: 0;
      transition: border-color 0.15s ease, background 0.15s ease;
    }}
    .player.is-playing {{
      border-color: var(--accent);
      background: var(--accent-soft);
    }}
    .player-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
    }}
    .player-label {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-weight: 600;
      font-size: 14px;
    }}
    .slot-badge {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 24px;
      height: 24px;
      border-radius: 50%;
      font-size: 12.5px;
      font-weight: 700;
      color: #fff;
      background: var(--accent);
    }}
    .slot-Y {{ background: #3b6f7a; }}
    .slot-Z {{ background: #6b5b7b; }}
    .clip-status {{
      border: 1px solid transparent;
      border-radius: 999px;
      padding: 2px 9px;
      font-size: 11.5px;
      font-weight: 600;
      line-height: 1.4;
      background: #efece6;
      color: var(--muted);
      cursor: default;
      white-space: nowrap;
      transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
    }}
    .clip-status.is-loading {{
      background: var(--warn-soft);
      color: var(--warn);
      border-color: #ecd9b5;
    }}
    .clip-status.is-ready {{
      background: var(--best-soft);
      color: var(--best);
      border-color: #c5e2d5;
    }}
    .clip-status.is-error {{
      background: var(--err-soft);
      color: var(--err);
      border-color: #e6beb7;
      cursor: pointer;
    }}
    .player-actions {{
      display: flex;
      align-items: center;
      gap: 6px;
      margin-bottom: 8px;
      flex-wrap: wrap;
    }}
    .play-btn, .seam-btn {{
      border: 1px solid var(--line-strong);
      background: #fff;
      color: var(--accent);
      border-radius: 999px;
      padding: 4px 10px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      transition: background 0.12s ease, border-color 0.12s ease;
    }}
    .play-btn:hover, .seam-btn:hover {{
      background: var(--accent-soft);
      border-color: var(--accent);
    }}
    .player.is-playing .play-btn {{
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
    }}
    audio {{
      width: 100%;
      height: 36px;
      display: block;
    }}
    .questions {{
      margin-top: 16px;
      padding-top: 14px;
      border-top: 1px solid var(--line);
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .q-row {{
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      gap: 9px;
    }}
    .q-label {{
      font-size: 14px;
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .q-tag {{
      font-size: 11.5px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 6px;
      flex-shrink: 0;
    }}
    .q-good {{ background: var(--good-soft); color: var(--good); }}
    .q-best {{ background: var(--best-soft); color: var(--best); }}
    .pills {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .choice-pill {{
      border: 1px solid var(--line-strong);
      background: #fff;
      color: var(--ink);
      border-radius: 999px;
      padding: 7px 16px;
      font-size: 13.5px;
      font-weight: 500;
      cursor: pointer;
      min-width: 78px;
      transition: all 0.12s ease;
    }}
    .choice-pill:hover:not(:disabled) {{
      border-color: var(--accent);
      background: #f6f9fc;
    }}
    .choice-pill:disabled {{
      opacity: 0.6;
      cursor: default;
    }}
    .q-row[data-q="good"] .choice-pill.is-picked {{
      background: var(--good);
      border-color: var(--good);
      color: #fff;
      font-weight: 700;
    }}
    .q-row[data-q="good"] .choice-pill.ghost-pill.is-picked {{
      background: var(--none);
      border-color: var(--none);
      color: #fff;
      font-weight: 700;
    }}
    .q-row[data-q="best"] .choice-pill.is-picked {{
      background: var(--best);
      border-color: var(--best);
      color: #fff;
      font-weight: 700;
    }}
    .trial-hint {{
      margin-top: 10px;
      font-size: 12.5px;
      color: var(--warn);
      min-height: 18px;
    }}
    .submit-card {{
      margin-top: 22px;
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 20px 22px;
      box-shadow: 0 1px 3px rgba(30, 36, 43, 0.04);
    }}
    .progress-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 8px;
      font-size: 14px;
      font-weight: 600;
    }}
    .progress-track {{
      width: 100%;
      height: 8px;
      background: #eeeae2;
      border-radius: 999px;
      overflow: hidden;
      margin-bottom: 16px;
    }}
    .progress-fill {{
      height: 100%;
      width: 0%;
      background: var(--best);
      border-radius: 999px;
      transition: width 0.2s ease;
    }}
    .submit-actions {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px 12px;
    }}
    .btn-primary {{
      border: none;
      background: var(--accent);
      color: #fff;
      border-radius: 10px;
      padding: 12px 24px;
      font-size: 15px;
      font-weight: 700;
      cursor: pointer;
      min-height: 46px;
      transition: opacity 0.15s ease, background 0.15s ease;
    }}
    .btn-primary:hover:not(:disabled) {{
      background: #234f73;
    }}
    .btn-primary:disabled {{
      opacity: 0.48;
      cursor: not-allowed;
    }}
    .btn-secondary {{
      border: 1px solid var(--line-strong);
      background: #fff;
      color: var(--ink);
      border-radius: 10px;
      padding: 10px 16px;
      font-size: 13.5px;
      font-weight: 600;
      cursor: pointer;
      min-height: 44px;
    }}
    .btn-secondary:hover {{
      background: #f5f3ef;
    }}
    .status-text {{
      margin: 12px 0 0;
      font-size: 13.5px;
      color: var(--muted);
    }}
    .receipt-box {{
      margin-top: 12px;
      padding: 11px 14px;
      border-radius: 10px;
      background: var(--best-soft);
      border: 1px solid #b9d8cb;
      color: var(--best);
      font-size: 13.5px;
      font-weight: 600;
    }}
    .receipt-box code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      background: #fff;
      padding: 2px 6px;
      border-radius: 5px;
      color: var(--ink);
    }}
    .muted {{ color: var(--muted); font-weight: 400; font-size: 12.5px; }}
    .export-msg {{
      margin-top: 8px;
      font-size: 12.5px;
      color: var(--muted);
    }}
    #result-text {{
      width: 100%;
      height: 160px;
      margin-top: 10px;
      border: 1px solid var(--line-strong);
      border-radius: 8px;
      padding: 10px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
    }}
    @media (max-width: 780px) {{
      .wrap {{ padding: 16px 12px 64px; }}
      .hero {{ padding: 18px 16px; }}
      .trial {{ padding: 16px 15px; }}
      h1 {{ font-size: 20px; }}
      .players {{ grid-template-columns: 1fr; }}
      .choice-pill {{ padding: 8px 15px; }}
      .btn-primary {{ width: 100%; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header class="hero">
      <div class="hero-top">
        <h1>AI 钢琴续写匿名盲听测评（v5 三轨对比）</h1>
        <span class="build-tag">{build_escaped}</span>
      </div>
      <p class="lead">
        每题提供同一首钢琴曲的 <strong>3 段等响匿名续写（X / Y / Z）</strong>，前奏完全相同。只需回答两个轻松问题：<strong>① 哪些片段听起来比较自然（可多选）</strong>，以及 <strong>② 哪一段整体最好听（单选）</strong>。预计耗时 <strong>2–3 分钟</strong>。
      </p>
      <p class="sub-note">
        建议佩戴耳机，手机请用 Safari、Edge 或 Chrome 打开。页面已开启<strong>后台逐条内存预缓存</strong>，点击「播放」或「从接缝处听」可优先下载并在缓存后零卡顿瞬跳对比。作答自动暂存于本地浏览器；本页面不展示任何答案或方法标签，请勿填写真实姓名或手机号等个人信息。
      </p>
      <div class="cache-bar" role="status" aria-live="polite">
        <span>音频缓存进度：<strong id="cache-progress-text">0/{total_clips}</strong> <span id="cache-progress-note" class="muted">（后台串行预加载中，点击任意片段可立即优先下载）</span></span>
        <div class="cache-meter" aria-hidden="true">
          <div id="cache-meter-fill" class="cache-meter-fill"></div>
        </div>
      </div>
      <div class="listener-bar">
        <label for="listener">听者代号（可选）</label>
        <input id="listener" type="text" maxlength="32" placeholder="例如：同学A / 听者01">
        <span class="muted">留空将记为匿名</span>
      </div>
    </header>

    <main class="trials-list">
{trials_markup}
    </main>

    <section class="submit-card" aria-label="提交区域">
      <div class="progress-head">
        <span id="progress-text">已完成 0 / {total} 题</span>
        <span class="muted">草稿已自动保存在本地浏览器</span>
      </div>
      <div class="progress-track" aria-hidden="true">
        <div id="progress-fill" class="progress-fill"></div>
      </div>
      <div class="submit-actions">
        <button id="submit-results" type="button" class="btn-primary" disabled>提交结果</button>
        <button id="export-json" type="button" class="btn-secondary">导出本地 JSON（备用）</button>
        <button id="copy-json" type="button" class="btn-secondary">复制 JSON</button>
      </div>
      <p id="submit-status" class="status-text" role="status" aria-live="polite">正在连接提交服务…</p>
      <div id="submit-receipt" class="receipt-box" hidden></div>
      <div id="export-msg" class="export-msg" role="status" aria-live="polite"></div>
      <textarea id="result-text" hidden readonly aria-label="结果 JSON 文本，可全选复制"></textarea>
    </section>
  </div>

  <script>
    const PAGE = {page_js};
    const PROTOCOL = {protocol_js};
    const BUILD = {build_js};
    const TRIALS = {trials_json_js};
    const VALID_SLOTS = ['X', 'Y', 'Z'];
    const DRAFT_KEY = PAGE + ':draft:' + BUILD + ':' + location.pathname;

    const answers = {{}};
    for (const t of TRIALS) {{
      answers[t.trial] = {{ good: [], good_none: false, best: null, answered_at: null }};
    }}

    function normalizeGood(list) {{
      if (!Array.isArray(list)) return [];
      const picked = new Set(list.filter(s => VALID_SLOTS.includes(s)));
      return VALID_SLOTS.filter(s => picked.has(s));
    }}

    function isGoodAnswered(ans) {{
      if (!ans || !Array.isArray(ans.good) || typeof ans.good_none !== 'boolean') return false;
      const clean = normalizeGood(ans.good);
      if (clean.length !== ans.good.length) return false;
      return ans.good_none ? clean.length === 0 : clean.length > 0;
    }}

    function isTrialComplete(ans) {{
      return Boolean(ans && isGoodAnswered(ans) && VALID_SLOTS.includes(ans.best));
    }}

    function saveDraft() {{
      try {{
        const payload = {{
          listener: document.getElementById('listener').value || '',
          answers: answers,
        }};
        localStorage.setItem(DRAFT_KEY, JSON.stringify(payload));
      }} catch (e) {{}}
    }}

    function loadDraft() {{
      try {{
        const raw = localStorage.getItem(DRAFT_KEY);
        if (!raw) return;
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed.listener === 'string') {{
          document.getElementById('listener').value = parsed.listener;
        }}
        if (parsed && parsed.answers && typeof parsed.answers === 'object') {{
          for (const t of TRIALS) {{
            const saved = parsed.answers[t.trial];
            if (!saved || typeof saved !== 'object') continue;
            const good = normalizeGood(saved.good);
            const goodNone = good.length === 0 && saved.good_none === true;
            const best = VALID_SLOTS.includes(saved.best) ? saved.best : null;
            answers[t.trial] = {{
              good: good,
              good_none: goodNone,
              best: best,
              answered_at: typeof saved.answered_at === 'string' ? saved.answered_at : null,
            }};
          }}
        }}
      }} catch (e) {{}}
    }}

    function setTrialHint(tid, hintText) {{
      const section = document.querySelector('.trial[data-trial="' + tid + '"]');
      if (!section) return;
      const hintEl = section.querySelector('[data-role="hint"]');
      if (hintEl && typeof hintText === 'string') {{
        hintEl.textContent = hintText;
      }}
    }}

    function renderTrial(tid, hintText) {{
      const section = document.querySelector('.trial[data-trial="' + tid + '"]');
      if (!section) return;
      const ans = answers[tid];
      section.querySelectorAll('.choice-pill').forEach(btn => {{
        const field = btn.dataset.field;
        const val = btn.dataset.value;
        let picked = false;
        if (field === 'good') {{
          picked = val === 'NONE' ? ans.good_none === true : ans.good.includes(val);
        }} else if (field === 'best') {{
          picked = ans.best === val;
        }}
        btn.classList.toggle('is-picked', picked);
        btn.setAttribute('aria-pressed', picked ? 'true' : 'false');
      }});
      const done = isTrialComplete(ans);
      section.classList.toggle('is-complete', done);
      const badge = section.querySelector('[data-role="badge"]');
      if (badge) badge.textContent = done ? '已完成 ✓' : '未完成';
      if (typeof hintText === 'string') {{
        setTrialHint(tid, hintText);
      }}
    }}

    function updateProgress() {{
      const done = TRIALS.filter(t => isTrialComplete(answers[t.trial])).length;
      const total = TRIALS.length;
      const pct = total > 0 ? Math.round((done / total) * 100) : 0;
      document.getElementById('progress-text').textContent = '已完成 ' + done + ' / ' + total + ' 题';
      document.getElementById('progress-fill').style.width = pct + '%';
      document.dispatchEvent(new Event('bws-change'));
    }}

    function pickChoice(tid, field, val) {{
      if (document.body.classList.contains('is-submitted')) return;
      const ans = answers[tid];
      if (!ans) return;
      let hint = '';
      if (field === 'good') {{
        if (val === 'NONE') {{
          ans.good_none = !ans.good_none;
          if (ans.good_none) {{
            ans.good = [];
          }}
        }} else if (VALID_SLOTS.includes(val)) {{
          ans.good_none = false;
          if (ans.good.includes(val)) {{
            ans.good = ans.good.filter(s => s !== val);
          }} else {{
            ans.good = normalizeGood(ans.good.concat([val]));
          }}
        }}
      }} else if (field === 'best') {{
        if (VALID_SLOTS.includes(val)) {{
          ans.best = val;
        }}
      }}
      ans.answered_at = new Date().toISOString();
      renderTrial(tid, hint);
      saveDraft();
      updateProgress();
    }}

    function resultData() {{
      const listener = (document.getElementById('listener').value || '').trim();
      const rows = TRIALS.map(t => {{
        const ans = answers[t.trial] || {{}};
        const good = normalizeGood(ans.good);
        const goodNone = good.length === 0 && ans.good_none === true;
        return {{
          trial: t.trial,
          piece: t.piece,
          good: good,
          good_none: goodNone,
          best: VALID_SLOTS.includes(ans.best) ? ans.best : null,
          answered_at: ans.answered_at || null,
        }};
      }});
      return {{
        page: PAGE,
        protocol: PROTOCOL,
        build: BUILD,
        listener: listener,
        exported_at: new Date().toISOString(),
        trials: rows,
      }};
    }}

    function exportFilename(data) {{
      const safe = (data.listener || '').replace(/[<>:"/\\\\|?*\\u0000-\\u001f]/g, '_').slice(0, 32);
      return 'v5_bws_results' + (safe ? '_' + safe : '') + '.json';
    }}

    function exportJson() {{
      const data = resultData();
      const text = JSON.stringify(data, null, 2);
      const blob = new Blob([text], {{ type: 'application/json' }});
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = exportFilename(data);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      setTimeout(() => URL.revokeObjectURL(url), 30000);
      document.getElementById('export-msg').textContent = '已导出本地 JSON 文件，如在线提交受限请将该文件发回组织者。';
    }}

    async function copyJson() {{
      const text = JSON.stringify(resultData(), null, 2);
      try {{
        await navigator.clipboard.writeText(text);
        document.getElementById('export-msg').textContent = '已复制结果 JSON，可直接粘贴发送给组织者。';
      }} catch (e) {{
        const area = document.getElementById('result-text');
        area.hidden = false;
        area.value = text;
        area.focus();
        area.select();
        document.getElementById('export-msg').textContent = '浏览器限制自动复制，请全选下方文本框内容复制发回组织者。';
      }}
    }}

    // Strictly serial in-memory Blob preloading queue with user-priority preemption.
    class AudioClipCache {{
      constructor(audios) {{
        this.entries = new Map();
        this.order = [];
        this.queue = [];
        this.activeKey = null;
        this.activeController = null;
        this.activeIsPriority = false;
        this.pendingAction = null; // {{ key, seekTo }}
        this.total = audios.length;

        audios.forEach(audio => {{
          const key = audio.dataset.clipKey;
          const url = audio.dataset.src;
          const trial = audio.dataset.trial;
          const slot = audio.dataset.slot;
          const card = audio.closest('.player');
          const statusBtn = card ? card.querySelector('[data-role="clip-status"]') : null;
          const playBtn = card ? card.querySelector('.play-btn') : null;
          this.entries.set(key, {{
            key: key,
            url: url,
            trial: trial,
            slot: slot,
            audio: audio,
            card: card,
            statusBtn: statusBtn,
            playBtn: playBtn,
            state: 'idle', // idle | loading | ready | error
            objectUrl: null,
          }});
          this.order.push(key);
          this.queue.push(key);
        }});
        this.updateGlobalProgress();
      }}

      pauseOthers(exceptAudio) {{
        this.entries.forEach(entry => {{
          if (entry.audio !== exceptAudio && !entry.audio.paused) {{
            entry.audio.pause();
          }}
        }});
      }}

      setEntryState(entry, state) {{
        entry.state = state;
        if (entry.statusBtn) {{
          entry.statusBtn.classList.remove('is-idle', 'is-loading', 'is-ready', 'is-error');
          entry.statusBtn.classList.add('is-' + state);
          if (state === 'idle') entry.statusBtn.textContent = '待加载';
          else if (state === 'loading') entry.statusBtn.textContent = '加载中…';
          else if (state === 'ready') entry.statusBtn.textContent = '已就绪';
          else if (state === 'error') entry.statusBtn.textContent = '点击重试';
        }}
        this.updateGlobalProgress();
      }}

      updateGlobalProgress() {{
        let readyCount = 0;
        this.entries.forEach(entry => {{
          if (entry.state === 'ready') readyCount += 1;
        }});
        const textEl = document.getElementById('cache-progress-text');
        const noteEl = document.getElementById('cache-progress-note');
        const fillEl = document.getElementById('cache-meter-fill');
        if (textEl) textEl.textContent = readyCount + '/' + this.total;
        if (fillEl) {{
          const pct = this.total > 0 ? Math.round((readyCount / this.total) * 100) : 0;
          fillEl.style.width = pct + '%';
          fillEl.classList.toggle('is-done', readyCount === this.total && this.total > 0);
        }}
        if (noteEl) {{
          noteEl.textContent = readyCount === this.total && this.total > 0
            ? '（全部音频已缓存在内存，切换与跳转零卡顿）'
            : '（后台串行预加载中，点击任意片段可立即优先下载）';
        }}
      }}

      playReadyEntry(entry, seekTo) {{
        const audio = entry.audio;
        this.pauseOthers(audio);
        const startPlayback = () => {{
          if (typeof seekTo === 'number' && !Number.isNaN(seekTo)) {{
            try {{
              audio.currentTime = Math.max(0, seekTo);
            }} catch (e) {{}}
          }}
          const p = audio.play();
          if (p && typeof p.catch === 'function') {{
            p.catch(() => {{}});
          }}
        }};
        if (audio.readyState >= 1) {{
          startPlayback();
        }} else {{
          audio.addEventListener('loadedmetadata', startPlayback, {{ once: true }});
          audio.load();
        }}
      }}

      requestPlay(key, seekTo) {{
        const entry = this.entries.get(key);
        if (!entry) return;
        this.pauseOthers(entry.audio);

        if (entry.state === 'ready') {{
          this.pendingAction = null;
          setTrialHint(entry.trial, '');
          this.playReadyEntry(entry, seekTo);
          return;
        }}

        this.pendingAction = {{ key: key, seekTo: seekTo }};
        setTrialHint(entry.trial, '正在优先加载片段 ' + entry.slot + '，完成后将自动播放…');
        this.prioritize(key);
      }}

      retryClip(key) {{
        const entry = this.entries.get(key);
        if (!entry || entry.state === 'ready') return;
        setTrialHint(entry.trial, '正在重试下载片段 ' + entry.slot + '…');
        this.prioritize(key);
      }}

      prioritize(key) {{
        const entry = this.entries.get(key);
        if (!entry || entry.state === 'ready') return;

        // If already downloading this exact clip, just mark it high priority.
        if (this.activeKey === key) {{
          this.activeIsPriority = true;
          return;
        }}

        // Move key to the very front of the serial queue.
        this.queue = this.queue.filter(k => k !== key);
        this.queue.unshift(key);

        // Preempt any in-flight download so we strictly keep <= 1 concurrent fetch
        // and immediately give full bandwidth to the user-requested clip.
        if (this.activeKey && this.activeController) {{
          const preemptedKey = this.activeKey;
          if (!this.queue.includes(preemptedKey)) {{
            this.queue.push(preemptedKey);
          }}
          this.activeController.abort();
        }} else {{
          this.pump();
        }}
      }}

      startBackground() {{
        this.pump();
      }}

      async fetchWithRetry(url, signal) {{
        let lastErr = null;
        for (let attempt = 0; attempt < 2; attempt += 1) {{
          if (signal.aborted) {{
            const abortErr = new Error('aborted');
            abortErr.name = 'AbortError';
            throw abortErr;
          }}
          try {{
            const resp = await fetch(url, {{ cache: 'force-cache', signal: signal }});
            if (!resp.ok) throw new Error('http_' + resp.status);
            return await resp.blob();
          }} catch (err) {{
            if (err && err.name === 'AbortError') throw err;
            lastErr = err;
            if (attempt === 0) {{
              await new Promise(resolve => setTimeout(resolve, 600));
            }}
          }}
        }}
        throw lastErr || new Error('download_failed');
      }}

      async pump() {{
        if (this.activeKey) return;
        while (this.queue.length > 0) {{
          const key = this.queue.shift();
          const entry = this.entries.get(key);
          if (!entry || entry.state === 'ready') continue;

          const controller = new AbortController();
          this.activeKey = key;
          this.activeController = controller;
          this.activeIsPriority = Boolean(this.pendingAction && this.pendingAction.key === key);
          this.setEntryState(entry, 'loading');

          try {{
            const blob = await this.fetchWithRetry(entry.url, controller.signal);
            const objectUrl = URL.createObjectURL(blob);
            if (entry.objectUrl) {{
              URL.revokeObjectURL(entry.objectUrl);
            }}
            entry.objectUrl = objectUrl;
            entry.audio.src = objectUrl;
            entry.audio.load();
            this.setEntryState(entry, 'ready');

            if (this.pendingAction && this.pendingAction.key === key) {{
              const action = this.pendingAction;
              this.pendingAction = null;
              setTrialHint(entry.trial, '');
              this.playReadyEntry(entry, action.seekTo);
            }}
          }} catch (err) {{
            if (err && err.name === 'AbortError') {{
              this.setEntryState(entry, 'idle');
            }} else {{
              this.setEntryState(entry, 'error');
              if (this.pendingAction && this.pendingAction.key === key) {{
                this.pendingAction = null;
                setTrialHint(
                  entry.trial,
                  '片段 ' + entry.slot + ' 加载失败，请点击右上角「点击重试」重新下载。'
                );
              }}
            }}
          }} finally {{
            this.activeKey = null;
            this.activeController = null;
            this.activeIsPriority = false;
          }}
        }}
      }}

      dispose() {{
        if (this.activeController) {{
          try {{ this.activeController.abort(); }} catch (e) {{}}
        }}
        this.entries.forEach(entry => {{
          if (entry.objectUrl) {{
            URL.revokeObjectURL(entry.objectUrl);
            entry.objectUrl = null;
          }}
        }});
      }}
    }}

    // Wire choice pills
    document.querySelectorAll('.choice-pill').forEach(btn => {{
      btn.addEventListener('click', () => {{
        pickChoice(btn.dataset.trial, btn.dataset.field, btn.dataset.value);
      }});
    }});

    // Initialize serial Blob cache and audio UI bindings
    const allAudios = Array.from(document.querySelectorAll('audio'));
    const clipCache = new AudioClipCache(allAudios);
    window.AudioClipCache = AudioClipCache;
    window.clipCache = clipCache;

    allAudios.forEach(player => {{
      const key = player.dataset.clipKey;
      const card = player.closest('.player');
      const playBtn = card ? card.querySelector('.play-btn') : null;

      player.addEventListener('pointerdown', () => {{
        const entry = clipCache.entries.get(key);
        if (entry && entry.state !== 'ready') {{
          clipCache.requestPlay(key, null);
        }}
      }});
      player.addEventListener('play', () => {{
        clipCache.pauseOthers(player);
        if (card) card.classList.add('is-playing');
        if (playBtn) playBtn.textContent = '暂停';
      }});
      player.addEventListener('pause', () => {{
        if (card) card.classList.remove('is-playing');
        if (playBtn) playBtn.textContent = '播放';
      }});
      player.addEventListener('ended', () => {{
        if (card) card.classList.remove('is-playing');
        if (playBtn) playBtn.textContent = '播放';
      }});
    }});

    document.querySelectorAll('.play-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        const key = btn.dataset.clipKey;
        const entry = clipCache.entries.get(key);
        if (!entry) return;
        if (entry.state === 'ready' && !entry.audio.paused) {{
          entry.audio.pause();
        }} else {{
          clipCache.requestPlay(key, null);
        }}
      }});
    }});

    document.querySelectorAll('.seam-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        const key = btn.dataset.clipKey;
        const seamSec = parseFloat(btn.dataset.seam || '0');
        const target = Math.max(0, seamSec - 1.5);
        clipCache.requestPlay(key, target);
      }});
    }});

    document.querySelectorAll('[data-role="clip-status"]').forEach(btn => {{
      btn.addEventListener('click', () => {{
        const key = btn.dataset.clipKey;
        const entry = clipCache.entries.get(key);
        if (!entry) return;
        if (entry.state === 'error') {{
          clipCache.retryClip(key);
        }} else if (entry.state === 'idle') {{
          clipCache.prioritize(key);
        }}
      }});
    }});

    window.addEventListener('beforeunload', () => clipCache.dispose());

    document.getElementById('listener').addEventListener('input', saveDraft);
    document.getElementById('export-json').addEventListener('click', exportJson);
    document.getElementById('copy-json').addEventListener('click', copyJson);

    loadDraft();
    for (const t of TRIALS) {{
      renderTrial(t.trial, '');
    }}
    updateProgress();
    clipCache.startBackground();
  </script>
  <script src="submission.js" defer></script>
</body>
</html>
"""


def scan_public_dir_for_leaks(
    out_dir: Path,
    forbidden_tokens: Sequence[str] = FORBIDDEN_TOKENS,
) -> List[str]:
    """Scan all filenames and file contents in ``out_dir`` for forbidden tokens.

    Returns a list of violation descriptions (empty means zero leaks).
    """
    violations: List[str] = []
    lower_tokens = [(tok, tok.lower(), tok.lower().encode("utf-8")) for tok in forbidden_tokens]
    for path in sorted(out_dir.rglob("*")):
        rel = path.relative_to(out_dir).as_posix()
        rel_lower = rel.lower()
        for raw_tok, tok_lower, _ in lower_tokens:
            if tok_lower in rel_lower:
                violations.append(f"filename leak in {rel}: contains '{raw_tok}'")
        if not path.is_file():
            continue
        raw_bytes = path.read_bytes()
        if path.suffix.lower() in {".html", ".js", ".json", ".css", ".txt", ".md"}:
            text_lower = raw_bytes.decode("utf-8", errors="ignore").lower()
            for raw_tok, tok_lower, _ in lower_tokens:
                if tok_lower in text_lower:
                    violations.append(f"content leak in {rel}: contains '{raw_tok}'")
        else:
            bytes_lower = raw_bytes.lower()
            for raw_tok, _, tok_bytes in lower_tokens:
                if tok_bytes in bytes_lower:
                    violations.append(f"binary leak in {rel}: contains '{raw_tok}'")
    return violations


def build_site(
    *,
    audit_dir: Path,
    out_dir: Path,
    key_out: Path,
    config_path: Optional[Path] = None,
    seed: Optional[int] = None,
    build_id: Optional[str] = None,
    replace_pieces: Optional[Dict[str, Path]] = None,
    allow_non_secret_key: bool = False,
) -> Dict:
    """Build the anonymous 3-track blind listening site and write the private answer key."""
    # Enforce private key placement BEFORE doing work
    if key_out.resolve().is_relative_to(out_dir.resolve()):
        raise ValueError(f"Refusing to write private answer key inside public out_dir: {key_out}")
    if (not allow_non_secret_key) and ("secret" not in [p.lower() for p in key_out.resolve().parent.parts]):
        raise ValueError(
            f"Refusing to write private answer key outside a gitignored 'secret/' directory: {key_out} "
            "(pass --allow-non-secret-key only for isolated test paths)"
        )

    manifest_path = audit_dir / "listening_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing listening manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, list) or not manifest:
        raise ValueError(f"Invalid listening manifest (expected non-empty list): {manifest_path}")
    manifest_sorted = sorted(manifest, key=lambda row: int(row["index"]))

    replacements = dict(replace_pieces or {})
    matched_replacements: set[str] = set()

    if seed is None:
        rng: random.Random = secrets.SystemRandom()
        resolved_build = build_id or f"v5-eval-{secrets.token_hex(4)}"
    else:
        rng = random.Random(seed)
        seed_tag = hashlib.sha256(f"v5-eval-salt:{seed}".encode("utf-8")).hexdigest()[:8]
        resolved_build = build_id or f"v5-eval-{seed_tag}"

    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    public_trials: List[Dict] = []
    private_trials: List[Dict] = []
    written_clips: set[str] = set()
    sample_rates: set[int] = set()

    for order_idx, item in enumerate(manifest_sorted, start=1):
        idx = int(item["index"])
        orig_song = str(item["song"])
        trial_id = f"t{order_idx:02d}"

        replace_key: Optional[str] = None
        if orig_song in replacements:
            replace_key = orig_song
        elif str(idx) in replacements:
            replace_key = str(idx)
        elif trial_id in replacements:
            replace_key = trial_id

        sys_files: Dict[str, Path] = {}
        durations: List[float] = []

        if replace_key is not None:
            matched_replacements.add(replace_key)
            audition_dir = replacements[replace_key]
            song, seam_sec, sys_files = _load_audition_replacement(audition_dir)
            source_dir = audition_dir
            for sys_id in SYSTEM_IDS:
                rate, _ch, dur = _wav_info(sys_files[sys_id])
                sample_rates.add(rate)
                durations.append(dur)
        else:
            song = orig_song
            seam_sec = round(float(item["seam_sec"]), 2)
            source_dir = audit_dir
            for sys_id, suffix in SYSTEM_SUFFIXES:
                wav_path = audit_dir / f"{idx:02d}_{song}_{suffix}"
                if not wav_path.is_file():
                    raise FileNotFoundError(f"Missing required WAV for {song} ({sys_id}): {wav_path}")
                rate, _ch, dur = _wav_info(wav_path)
                sample_rates.add(rate)
                durations.append(dur)
                sys_files[sys_id] = wav_path

        clip_sec = round(sum(durations) / len(durations), 2)

        shuffled = list(SYSTEM_IDS)
        rng.shuffle(shuffled)

        slot_to_system: Dict[str, str] = {}
        system_to_slot: Dict[str, str] = {}
        source_files: Dict[str, str] = {}
        clip_rel_paths: Dict[str, str] = {}

        for slot, sys_id in zip(SLOTS, shuffled):
            clip_name = f"{trial_id}_{slot}.wav"
            dst_path = clips_dir / clip_name
            _write_salted_wav(sys_files[sys_id], dst_path, rng)
            written_clips.add(clip_name)

            slot_to_system[slot] = sys_id
            system_to_slot[sys_id] = slot
            source_files[slot] = sys_files[sys_id].name
            clip_rel_paths[slot] = f"clips/{clip_name}"

        public_trials.append(
            {
                "trial": trial_id,
                "index": order_idx,
                "piece": song,
                "seam_sec": seam_sec,
                "clip_sec": clip_sec,
                "clips": clip_rel_paths,
            }
        )
        private_trials.append(
            {
                "trial": trial_id,
                "index": order_idx,
                "piece": song,
                "seam_sec": seam_sec,
                "clip_sec": clip_sec,
                "source_dir": source_dir.as_posix(),
                "slot_to_system": slot_to_system,
                "system_to_slot": system_to_slot,
                "source_files": source_files,
            }
        )

    unmatched = sorted(set(replacements.keys()) - matched_replacements)
    if unmatched:
        raise ValueError(f"Unmatched --replace-piece target(s) not found in manifest: {unmatched}")

    # Remove stale WAVs in clips_dir if rebuilding over an existing directory.
    for existing in clips_dir.glob("*.wav"):
        if existing.name not in written_clips:
            existing.unlink()

    # Write public metadata and assets (ZERO model identifiers or seed).
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    build_meta = {
        "build": resolved_build,
        "build_id": resolved_build,
        "page": DEFAULT_PAGE,
        "protocol": DEFAULT_PROTOCOL,
        "trials": len(public_trials),
        "tracks_per_trial": len(SLOTS),
        "sample_rate": sorted(sample_rates)[0] if len(sample_rates) == 1 else sorted(sample_rates),
    }
    (out_dir / "build.json").write_text(
        json.dumps(build_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    public_trials_doc = {
        "build": resolved_build,
        "page": DEFAULT_PAGE,
        "protocol": DEFAULT_PROTOCOL,
        "slots": list(SLOTS),
        "trials": public_trials,
    }
    (out_dir / "trials.json").write_text(
        json.dumps(public_trials_doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    (out_dir / "submission.js").write_text(_build_submission_js(), encoding="utf-8")
    (out_dir / "index.html").write_text(
        _render_index_html(resolved_build, DEFAULT_PAGE, DEFAULT_PROTOCOL, public_trials),
        encoding="utf-8",
    )

    # Copy submission-config.json when provided or when default exists.
    resolved_config: Optional[Path] = config_path
    if resolved_config is None:
        for fallback_cfg in (
            Path("reports/pages/submission-config.json"),
            Path("../music-ab-test-deploy/submission-config.json"),
        ):
            if fallback_cfg.is_file():
                resolved_config = fallback_cfg
                break
    if resolved_config is not None:
        if not resolved_config.is_file():
            raise FileNotFoundError(f"Submission config not found: {resolved_config}")
        cfg_obj = json.loads(resolved_config.read_text(encoding="utf-8-sig"))
        (out_dir / "submission-config.json").write_text(
            json.dumps(cfg_obj, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    else:
        (out_dir / "submission-config.json").write_text(
            json.dumps({"mode": "unconfigured"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # Mandatory zero-leakage self-audit before finalizing!
    leaks = scan_public_dir_for_leaks(out_dir)
    if leaks:
        raise RuntimeError(
            "Zero-leakage check FAILED for public site:\n  - " + "\n  - ".join(leaks)
        )

    # Write private answer key ONLY to key_out (must not be inside out_dir).
    if key_out.resolve().is_relative_to(out_dir.resolve()):
        raise ValueError(f"Refusing to write private answer key inside public out_dir: {key_out}")
    key_out.parent.mkdir(parents=True, exist_ok=True)
    answer_key = {
        "build": resolved_build,
        "page": DEFAULT_PAGE,
        "protocol": DEFAULT_PROTOCOL,
        "seed": seed,
        "systems": list(SYSTEM_IDS),
        "slots": list(SLOTS),
        "trials": private_trials,
    }
    key_out.write_text(
        json.dumps(answer_key, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return answer_key


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the zero-leak v5 3-track blind listening site (approval + best choice)."
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=DEFAULT_AUDIT_DIR,
        help="Directory containing listening_manifest.json and individual WAV clips.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/pages_v5_bws"),
        help="Output directory for the public static site.",
    )
    parser.add_argument(
        "--key-out",
        type=Path,
        default=Path("secret/v5_bws_answer_key.json"),
        help="Output path for the private answer key JSON (keep gitignored!).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to submission-config.json (defaults to reports/pages/submission-config.json if present).",
    )
    parser.add_argument(
        "--replace-piece",
        action="append",
        default=None,
        metavar="OLD_SONG=AUDITION_DIR",
        help=(
            "Replace a piece in listening_manifest.json with a 3-track audition directory "
            "(containing metrics.json, 00_origin.wav, 01_scratch.wav, 02_ft_pop909.wav). Repeatable."
        ),
    )
    parser.add_argument(
        "--no-default-replace",
        action="store_true",
        help="Disable automatic default replacement of FF3 with reports/audition/sandy_seed1337.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic shuffle seed for tests (default: None = cryptographic SystemRandom).",
    )
    parser.add_argument(
        "--build",
        type=str,
        default=None,
        help="Optional build identifier (default: opaque random hex v5-eval-<hex>).",
    )
    parser.add_argument(
        "--allow-non-secret-key",
        action="store_true",
        help="Allow writing --key-out outside a secret/ directory (tests only).",
    )
    args = parser.parse_args(argv)

    replace_map: Dict[str, Path] = {}
    if args.replace_piece is not None:
        replace_map = parse_replace_piece_args(args.replace_piece)
    elif not args.no_default_replace and args.audit_dir == DEFAULT_AUDIT_DIR:
        for old_song, audition_dir in DEFAULT_REPLACE_PIECES.items():
            if (audition_dir / "metrics.json").is_file():
                replace_map[old_song] = audition_dir

    key = build_site(
        audit_dir=args.audit_dir,
        out_dir=args.out,
        key_out=args.key_out,
        config_path=args.config,
        seed=args.seed,
        build_id=args.build,
        replace_pieces=replace_map,
        allow_non_secret_key=args.allow_non_secret_key,
    )
    print(
        f"[ok] Built blind listening site '{key['build']}' ({key['protocol']}, "
        f"{len(key['trials'])} trials, {len(key['trials']) * len(SLOTS)} clips) -> {args.out}"
    )
    print(f"[ok] Zero-leakage check passed. Private answer key -> {args.key_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
