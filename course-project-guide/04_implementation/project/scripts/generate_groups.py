"""按「条件 × 模型」生成对照片段，并把可复现信息一起落盘。

    python scripts/generate_groups.py --checkpoint runs/ft_maestro/checkpoints/best.pt \
        --out reports/groups/ft --condition free,skeleton --n 9

这是四组对照的**唯一**入口：同一版代码、同一份完整 prompt、同一套采样参数，
只改「时间轴由谁决定」。

每组输出：

    out/
      <name>.mid            整曲时间轴（prompt + 续写），第 0 小节 = prompt 第 1 小节
      tokens/<name>.json    实际生成的 token 流（prompt / generated），供验收复核
      manifest.json         采样参数、checkpoint 哈希、代码哈希、prompt 边界、计划、耗时

四条硬性约定（都由后面的 ``verify_groups.py`` 复核）：

1. prompt 切在完整小节边界，整段送进模型；
2. **两种条件都显式进入下一小节**（自由条件强制一个 ``Bar``，骨架计划本来就有）；
3. 导出的是**完整序列解码**，且必须与「prompt + 续写片段」逐音相等；
4. 续写必须覆盖试听窗口；不足即记失败，绝不补静音。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.generate import bars_for_seconds, build_rhythm_plan, cut_prompt, load_generator  # noqa: E402
from musicgen.midi_io import write_smf  # noqa: E402


def _sha12(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def _code_hash() -> str:
    """把生成相关的源码钉进 manifest，保证「同一版代码」是可核对的。"""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for relative in (
        "src/musicgen/plan.py",
        "src/musicgen/generate.py",
        "src/musicgen/sampling.py",
        "src/musicgen/tokenizer.py",
        "src/musicgen/midi_io.py",
        "scripts/generate_groups.py",
    ):
        path = root / relative
        digest.update(relative.encode())
        digest.update(path.read_bytes() if path.exists() else b"")
    return digest.hexdigest()[:12]


def _note_keys(piece) -> list:
    return sorted((n.start, n.pitch, n.duration, n.velocity) for n in piece.notes)


def _sampling_dict(cfg) -> dict:
    return {
        "temperature": cfg.temperature,
        "top_k": cfg.top_k,
        "top_p": cfg.top_p,
        "repetition_penalty": cfg.repetition_penalty,
        "repetition_window": cfg.repetition_window,
        "constrained": cfg.constrained,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--condition", default="skeleton", help="free / skeleton / free,skeleton")
    parser.add_argument("--n", type=int, default=0)
    parser.add_argument("--prompt-tokens", type=int, default=320)
    parser.add_argument("--prefix-seconds", type=float, default=8.0, help="前奏大约多长（秒）")
    parser.add_argument("--seconds", type=float, default=12.0, help="续写要覆盖的试听窗口（秒）")
    parser.add_argument("--last-bars", type=int, default=2, help="从 prompt 最后几小节取节奏型")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default=None)
    # 采样参数显式给定并写进 manifest：四组必须完全一致，否则差异无法归因于方法。
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--repetition-window", type=int, default=64)
    args = parser.parse_args()

    generator = load_generator(args.checkpoint, args.device or "auto")
    cfg = generator.cfg
    data = ProcessedData.load(args.data)
    # 关键：prompt 的 token id 是用**数据**的分词器编出来的。解码/建计划必须用同一个
    # 分词器，否则 TimeSig/Bar 会被错认（审计里 Pos_18 非法就是这么来的）。
    tokenizer = data.tokenizer()
    vocab = tokenizer.vocab
    if list(vocab.tokens) != list(generator.vocab.tokens):
        raise SystemExit(
            f"checkpoint 词表（{len(generator.vocab)}）与数据词表（{len(vocab)}）不一致，"
            "token id 含义不同，不能直接解码 data 里的 token"
        )
    sampling = cfg.sampling
    sampling.temperature = args.temperature
    sampling.top_p = args.top_p
    sampling.top_k = args.top_k
    sampling.repetition_penalty = args.repetition_penalty
    sampling.repetition_window = args.repetition_window
    max_len = cfg.model.max_seq_len
    steps_per_beat = cfg.data.steps_per_beat

    names = data.splits.get("test") or list(data.tokens)
    if args.n:
        names = names[: args.n]
    names = sorted(names)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conditions = [c.strip() for c in args.condition.split(",") if c.strip()]
    for condition in conditions:
        (out / condition).mkdir(parents=True, exist_ok=True)
    tokens_dir = out / "tokens"
    tokens_dir.mkdir(parents=True, exist_ok=True)

    device = next(generator.model.parameters()).device
    header = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256_12": _sha12(Path(args.checkpoint)),
        "code_hash": _code_hash(),
        "sampling": _sampling_dict(sampling),
        "seed": args.seed,
        "window_seconds": args.seconds,
        "prompt_budget": args.prompt_tokens,
        "prefix_seconds": args.prefix_seconds,
        "last_bars": args.last_bars,
        "max_seq_len": max_len,
        "torch": torch.__version__,
        "device": str(device),
        "conditions": conditions,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    pieces = []
    started = time.time()
    for index, name in enumerate(names):
        source = data.pieces.get(name)
        tokens = data.tokens[name]
        if source is None:
            print(f"[skip] {name}: 没有 pieces.json，无法还原前奏")
            continue
        sig = source.time_signatures[0] if source.time_signatures else None
        signature = (sig.numerator, sig.denominator) if sig else (4, 4)
        bpm = source.tempo_bpm_at(0)

        # prompt：切在完整小节边界，长度按「大约 8 秒」算，而不是能塞多少塞多少
        cut = cut_prompt(
            tokens,
            vocab=vocab,
            tokenizer=tokenizer,
            time_signature=signature,
            default_bpm=bpm,
            steps_per_beat=steps_per_beat,
            max_tokens=args.prompt_tokens,
            min_bars=1,
            prefer_seconds=args.prefix_seconds,
        )
        # 试听窗口取整数个完整小节：音频与指标用同一个 window_bars，分母才固定
        window_bars = max(1, int(args.seconds // max(1e-6, cut.bar_seconds)))
        window_ticks = window_bars * cut.bar_steps * cut.step_ticks

        entry = {
            "name": name,
            "time_signature": list(signature),
            "bpm": round(bpm, 1),
            "prompt_tokens": len(cut.tokens),
            "prompt_bars": cut.bars,
            "prompt_boundary_seconds": round(cut.boundary_seconds, 3),
            "prompt_last_note_seconds": round(cut.last_note_seconds, 3),
            "seam_tick": cut.end_tick,
            "bar_ticks": cut.bar_steps * cut.step_ticks,
            "window_bars": window_bars,
            "window_ticks": window_ticks,
            "window_seconds_target": args.seconds,
            "seed": args.seed + index,
            "files": {},
            "cover": {},
        }
        ok = True

        for condition in conditions:
            seed = args.seed + index
            budget_tokens = max_len - len(cut.tokens) - 2
            if condition == "free":
                if budget_tokens < 64:
                    entry["cover"][condition] = {"ok": False, "reason": "prompt 太长，没有生成预算"}
                    ok = False
                    continue
                began = time.time()
                generated = generator.generate_continuation(
                    prompt=cut.tokens,
                    n_tokens=budget_tokens,
                    sampling=sampling,
                    seed=seed,
                    eos=False,
                    first_token=vocab.id("Bar"),  # 显式进入下一小节
                )
                elapsed = time.time() - began
            elif condition == "skeleton":
                output_bars = bars_for_seconds(
                    cut.piece,
                    window_bars * cut.bar_seconds + cut.bar_seconds,
                    steps_per_beat=steps_per_beat,
                )
                output_bars = max(output_bars, window_bars)
                plan = None
                while output_bars >= window_bars:
                    plan = build_rhythm_plan(
                        cut.piece,
                        vocab,
                        last_bars=args.last_bars,
                        output_bars=output_bars,
                        steps_per_beat=steps_per_beat,
                        end_bar=cut.bars - 1,  # 末尾休止小节也要算进去
                    )
                    if len(plan) <= budget_tokens:
                        break
                    output_bars -= 1
                    if output_bars < window_bars:
                        plan = None
                        break
                if plan is None or not plan.steps:
                    entry["cover"][condition] = {
                        "ok": False,
                        "reason": f"计划装不进预算（窗口 {window_bars} 小节，预算 {budget_tokens} token）",
                    }
                    ok = False
                    continue
                began = time.time()
                generated = generator.generate_with_plan(
                    prompt=cut.tokens, plan=plan, sampling=sampling, seed=seed
                )
                elapsed = time.time() - began
                entry["plan"] = {
                    "bars": plan.bars,
                    "bar_steps": plan.bar_steps,
                    "pattern_bars": plan.pattern_bars,
                    "steps": len(plan),
                    "notes": plan.n_notes,
                    "last_bars": args.last_bars,
                    "end_bar": cut.bars - 1,
                    "tokens": plan.token_names(vocab),
                    "expected_notes": [[n.onset_step, n.duration_steps] for n in plan.notes],
                }
            else:
                raise SystemExit(f"未知 condition: {condition}")

            # 两条时间轴必须一致：完整流解码 == prompt + 续写片段
            full = generator.full_piece(
                cut.tokens, generated, name=f"{name}_{condition}", time_signature=signature, bpm=bpm
            )
            cont = generator.continuation_piece(
                generated,
                prompt_bars=cut.bars,
                name=f"{name}_{condition}_cont",
                time_signature=signature,
                bpm=bpm,
            )
            merged_ok = _note_keys(full) == sorted(
                (n.start, n.pitch, n.duration, n.velocity) for n in list(cut.piece.notes) + list(cont.notes)
            )
            if not merged_ok:
                entry["cover"][condition] = {"ok": False, "reason": "完整流解码与拼接不一致"}
                ok = False
                continue

            path = write_smf(full, out / condition / f"{name}.mid")
            (tokens_dir / f"{name}.{condition}.json").write_text(
                json.dumps({"prompt": list(int(t) for t in cut.tokens), "generated": list(int(t) for t in generated)}),
                encoding="utf-8",
            )

            # 覆盖：续写最后一个音的结束时间 - 边界 >= 窗口
            cont_end = max((n.start + n.duration for n in cont.notes), default=cut.end_tick)
            cover_ticks = cont_end - cut.end_tick
            covered = cover_ticks >= window_ticks - 1 and bool(cont.notes)
            tick_seconds = 60.0 / (bpm * source.ppq)
            entry["files"][condition] = f"{condition}/{path.name}"
            entry["cover"][condition] = {
                "ok": covered,
                "seconds": round(cover_ticks * tick_seconds, 2),
                "window_seconds": round(window_ticks * tick_seconds, 3),
                "notes": len(cont.notes),
                "generated_tokens": len(generated),
                "elapsed_seconds": round(elapsed, 2),
                "full_decode_matches": merged_ok,
                "first_note_offset_seconds": round(
                    (
                        (min(n.start for n in cont.notes) - cut.end_tick) * tick_seconds
                        if cont.notes
                        else 0.0
                    ),
                    3,
                ),
            }
            ok = ok and covered
            print(
                f"[{index:02d}] {name[:34]:34s} {condition:9s} "
                f"prompt={len(cut.tokens):3d}t/{cut.boundary_seconds:5.2f}s "
                f"notes={len(cont.notes):3d} cover={cover_ticks * tick_seconds:5.2f}s/{window_ticks * tick_seconds:5.2f}s "
                f"{'ok' if covered else 'SHORT'} {elapsed:5.1f}s"
            )

        entry["usable"] = ok
        pieces.append(entry)

    header["elapsed_seconds"] = round(time.time() - started, 1)
    header["pieces"] = pieces
    header["usable_pieces"] = [p["name"] for p in pieces if p["usable"]]
    (out / "manifest.json").write_text(
        json.dumps(header, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # 每个条件再单独落一份 manifest：一个目录 = 一个组，方便直接做对照
    for condition in conditions:
        view = dict(header)
        view["condition"] = condition
        view["pieces"] = [
            {
                **piece,
                "file": Path(piece["files"][condition]).name,
                # 计划只属于骨架条件；自由续写没有「应该长成什么样」
                "plan": piece.get("plan") if condition == "skeleton" else None,
                "cover": piece["cover"].get(condition, {}),
                "usable": bool(piece["cover"].get(condition, {}).get("ok")) and piece["usable"],
            }
            for piece in pieces
            if condition in piece["files"]
        ]
        view["usable_pieces"] = [p["name"] for p in view["pieces"] if p["usable"]]
        (out / condition / "manifest.json").write_text(
            json.dumps(view, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(f"[ok] {len(pieces)} 首，可用 {len(header['usable_pieces'])} 首 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
