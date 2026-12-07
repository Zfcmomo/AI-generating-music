"""对照片段的自动验收：先证明产物是对的，再谈听感。

    python scripts/verify_groups.py --group reports/groups/ft/skeleton \
        --group reports/groups/ft/free --pair reports/groups/scratch/skeleton:reports/groups/ft/skeleton

每个条件目录里存的是**整曲时间轴**（prompt + 续写）的 MIDI，所以所有检查都以
manifest 里的 ``seam_tick`` 为界。逐首检查：

1. ``rhythm_matches_plan``：接缝之后每个音的 (起音格−接缝, 时值格) 多重集 = 计划；
2. ``plan_source_ok``：计划前 ``last_bars`` 小节逐事件等于 prompt **最后** ``last_bars``
   个小节（含休止），防止模式相位偏一小节；
3. ``full_decode_ok``：``decode(prompt + generated)`` 与「prompt + 续写片段」逐音相等；
4. ``no_duplicate_pitch`` / ``grid_aligned`` / ``cover`` / ``no_lead_silence``；
5. ``config_recorded``：manifest 记了采样参数、checkpoint 与代码哈希。

``--pair A:B`` 额外要求两个模型的计划与实际节奏完全一致（「只比音高/力度」的前提）。
退出码非 0 表示有检查未通过。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.midi_io import read_smf  # noqa: E402
from musicgen.plan import cut_prompt, extract_pattern  # noqa: E402


def _grid(piece) -> int:
    return max(1, piece.ppq // 4)


def _note_key(note) -> tuple:
    return (note.start, note.pitch, note.duration, note.velocity)


def _split_pair_spec(spec: str) -> tuple[str, str]:
    """把 ``A:B`` 拆成左右两个目录，跳过 Windows 盘符里的冒号。

    ``D:\\a\\b:D:\\c\\d`` 的第一个冒号在 index 1 且后面紧跟 ``\\``/``/``，
    那是盘符而不是分隔符；真正的分隔符是它之后的那个冒号。
    """
    for index, char in enumerate(spec):
        if char != ":":
            continue
        if index == 1 and len(spec) > 2 and spec[2] in "\\/":
            continue
        return spec[:index], spec[index + 1:]
    raise ValueError(f"--pair 需要 A:B 形式，实际收到 {spec!r}")


def _reconstruct_prompt(data, tokenizer, entry: dict, manifest: dict):
    sig = entry.get("time_signature") or [4, 4]
    return cut_prompt(
        data.tokens[entry["name"]],
        vocab=tokenizer.vocab,
        tokenizer=tokenizer,
        time_signature=(int(sig[0]), int(sig[1])),
        default_bpm=float(entry.get("bpm") or 120.0),
        steps_per_beat=4,
        max_tokens=int(manifest.get("prompt_budget", 320)),
        min_bars=1,
        prefer_seconds=float(manifest.get("prefix_seconds", 8.0)),
    )


def _check_piece(entry, midi_path, manifest, *, data, tokenizer, tokens_path) -> dict:
    report: dict = {"name": entry.get("name"), "file": str(midi_path), "checks": {}}
    seam = int(entry.get("seam_tick") or 0)
    bar_ticks = int(entry.get("bar_ticks") or 1)
    window_ticks = int(entry.get("window_ticks") or 1)
    if not midi_path.exists():
        report["checks"]["file_exists"] = False
        return report
    piece = read_smf(midi_path)
    step = _grid(piece)
    report["notes"] = len(piece.notes)
    report["checks"]["file_exists"] = True
    report["checks"]["has_notes"] = len(piece.notes) > 0
    report["checks"]["grid_aligned"] = all(
        note.start % step == 0 and note.duration % step == 0 for note in piece.notes
    )

    seen = Counter((note.start, note.pitch) for note in piece.notes)
    duplicates = {k: v for k, v in seen.items() if v > 1}
    report["duplicates"] = len(duplicates)
    report["checks"]["no_duplicate_pitch"] = not duplicates

    after = [n for n in piece.notes if n.start >= seam]
    exposure = (max((n.start + n.duration for n in after), default=seam) - seam)
    report["exposure_seconds"] = round(exposure * 60.0 / (float(entry["bpm"]) * piece.ppq), 3)
    report["checks"]["cover"] = exposure >= window_ticks - 1 and bool(after)
    report["checks"]["no_lead_silence"] = bool(after) and (min(n.start for n in after) - seam) <= bar_ticks

    # 完整流解码 == prompt + 续写片段
    tokens_file = Path(tokens_path)
    if tokens_file.exists():
        blob = json.loads(tokens_file.read_text(encoding="utf-8"))
        prompt_tokens = [int(t) for t in blob["prompt"]]
        generated = [int(t) for t in blob["generated"]]
        sig = entry.get("time_signature") or [4, 4]
        full = tokenizer.decode(
            prompt_tokens + generated,
            time_signature=(int(sig[0]), int(sig[1])),
            default_bpm=float(entry["bpm"]),
        )
        prompt_piece = tokenizer.decode(
            prompt_tokens,
            time_signature=(int(sig[0]), int(sig[1])),
            default_bpm=float(entry["bpm"]),
        )
        cont = tokenizer.decode(
            generated,
            time_signature=(int(sig[0]), int(sig[1])),
            default_bpm=float(entry["bpm"]),
            start_bar=int(entry["prompt_bars"]) - 1,
        )
        expected = sorted(_note_key(n) for n in list(prompt_piece.notes) + list(cont.notes))
        report["checks"]["full_decode_ok"] = sorted(_note_key(n) for n in full.notes) == expected
        report["checks"]["midi_is_full_decode"] = sorted(_note_key(n) for n in piece.notes) == sorted(
            _note_key(n) for n in full.notes
        )
        report["checks"]["prompt_tokens_match"] = len(prompt_tokens) == int(entry["prompt_tokens"])
    else:
        report["checks"]["full_decode_ok"] = False
        report["checks"]["midi_is_full_decode"] = False
        report["checks"]["prompt_tokens_match"] = False
        report["missing_tokens_file"] = str(tokens_file)

    plan = entry.get("plan")
    if plan:
        actual = Counter((n.start // step - seam // step, n.duration // step) for n in after)
        expected_notes = Counter(tuple(pair) for pair in plan["expected_notes"])
        report["expected_notes"] = sum(expected_notes.values())
        report["actual_notes"] = sum(actual.values())
        report["checks"]["rhythm_matches_plan"] = actual == expected_notes
        if actual != expected_notes:
            report["rhythm_diff"] = {
                "missing": sorted((list(k), v) for k, v in (expected_notes - actual).items())[:10],
                "extra": sorted((list(k), v) for k, v in (actual - expected_notes).items())[:10],
            }
        # 计划取源：前 last_bars 小节必须等于 prompt 最后 last_bars 小节（含休止）
        cut = _reconstruct_prompt(data, tokenizer, entry, manifest)
        pattern, bar_steps, end_bar = extract_pattern(
            cut.piece, last_bars=int(plan["last_bars"]), end_bar=cut.bars - 1
        )
        from_plan = []
        for bar in range(int(plan["last_bars"])):
            lo, hi = bar * bar_steps, (bar + 1) * bar_steps
            pos_map: dict = {}
            for onset, dur in plan["expected_notes"]:
                if lo <= onset < hi:
                    pos_map.setdefault(onset - lo, []).append(dur)
            from_plan.append(sorted((pos, sorted(durs)) for pos, durs in pos_map.items()))
        normalized_pattern = [[(pos, tuple(sorted(durs))) for pos, durs in bar] for bar in pattern]
        normalized_plan = [[(pos, tuple(sorted(durs))) for pos, durs in bar] for bar in from_plan]
        report["checks"]["plan_source_ok"] = (
            len(from_plan) == len(pattern) and normalized_pattern == normalized_plan
        )
        report["plan_source"] = {
            "prompt_last_bars": pattern,
            "plan_first_bars": from_plan,
        }
    else:
        report["checks"]["rhythm_matches_plan"] = True
        report["checks"]["plan_source_ok"] = True

    report["ok"] = all(report["checks"].values())
    return report


def _check_header(header: dict) -> dict:
    sampling = header.get("sampling") or {}
    return {
        "checkpoint_sha256_12": bool(header.get("checkpoint_sha256_12")),
        "code_hash": bool(header.get("code_hash")),
        "sampling_temperature": "temperature" in sampling,
        "sampling_top_p": "top_p" in sampling,
        "sampling_repetition": "repetition_penalty" in sampling,
        "torch_version": bool(header.get("torch")),
    }


def _rhythm_relative(midi_path: Path, seam: int) -> Counter:
    if not midi_path.exists():
        return Counter()
    piece = read_smf(midi_path)
    step = _grid(piece)
    return Counter(
        (n.start // step - seam // step, n.duration // step) for n in piece.notes if n.start >= seam
    )


def _load_group(directory: Path, groups: dict, data, tokenizer) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    condition = manifest.get("condition", directory.name)
    header_checks = _check_header(manifest)
    reports = []
    for entry in manifest.get("pieces", []):
        midi = directory / (entry.get("file") or f"{entry['name']}.mid")
        tokens_path = directory.parent / "tokens" / f"{entry['name']}.{condition}.json"
        report = _check_piece(
            entry, midi, manifest, data=data, tokenizer=tokenizer, tokens_path=tokens_path
        )
        report["checks"]["config_recorded"] = all(header_checks.values())
        report["ok"] = all(report["checks"].values())
        reports.append(report)
    groups[str(directory)] = {
        "condition": condition,
        "window_seconds": float(manifest.get("window_seconds", 12.0)),
        "header": header_checks,
        "reports": reports,
    }
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", action="append", required=True, help="生成组目录（含 manifest.json）")
    parser.add_argument("--pair", action="append", default=[], help="A:B 两组节奏必须完全一致")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--json", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    data = ProcessedData.load(args.data)
    tokenizer = data.tokenizer()

    groups: dict = {}
    manifests: dict = {}
    failures = 0
    for group_dir in args.group:
        path = Path(group_dir)
        manifests[str(path)] = _load_group(path, groups, data, tokenizer)
        reports = groups[str(path)]["reports"]
        bad = [r for r in reports if not r["ok"]]
        failures += len(bad)
        passed = len(reports) - len(bad)
        print(f"[{groups[str(path)]['condition']:9s}] {path}  通过 {passed}/{len(reports)}")
        if not args.quiet:
            for report in reports:
                failed = [k for k, v in report["checks"].items() if not v]
                flag = "ok  " if report["ok"] else "FAIL"
                print(
                    f"   {flag} {str(report['name'])[:34]:34s} notes={report.get('notes',0):4d} "
                    f"exposure={report.get('exposure_seconds',0):5.2f}s "
                    f"{'' if not failed else '未通过: ' + ','.join(failed)}"
                )
                if report.get("rhythm_diff"):
                    print(f"        计划差异 {report['rhythm_diff']}")
                if report.get("plan_source") and not report["checks"].get("plan_source_ok"):
                    print(f"        取源 {report['plan_source']}")

    for spec in args.pair:
        try:
            left, right = _split_pair_spec(spec)
        except ValueError as exc:
            print(f"[x] {exc}")
            failures += 1
            continue
        left_dir, right_dir = Path(left), Path(right)
        for directory in (left_dir, right_dir):
            if str(directory) not in groups:
                manifests[str(directory)] = _load_group(directory, groups, data, tokenizer)
        if not (left_dir / "manifest.json").exists():
            print(f"[x] --pair {spec}: 缺 manifest")
            failures += 1
            continue
        lm, rm = manifests[str(left_dir)], manifests[str(right_dir)]
        if lm.get("condition") != rm.get("condition"):
            print(f"[x] --pair {spec}: 条件不同")
            failures += 1
            continue
        if lm.get("code_hash") != rm.get("code_hash"):
            print(f"[x] --pair {spec}: 代码哈希不同")
            failures += 1
            continue
        lp = {p["name"]: p for p in lm.get("pieces", [])}
        rp = {p["name"]: p for p in rm.get("pieces", [])}
        shared = sorted(set(lp) & set(rp))
        plan_same = rhythm_same = 0
        for name in shared:
            if (lp[name].get("plan") or {}).get("tokens") == (rp[name].get("plan") or {}).get("tokens"):
                plan_same += 1
            if _rhythm_relative(
                left_dir / lp[name]["file"], int(lp[name]["seam_tick"])
            ) == _rhythm_relative(right_dir / rp[name]["file"], int(rp[name]["seam_tick"])):
                rhythm_same += 1
        ok = len(shared) > 0 and plan_same == len(shared) and rhythm_same == len(shared)
        print(
            f"[pair] {left_dir.name}:{right_dir.name} 计划一致 {plan_same}/{len(shared)}，"
            f"实际节奏一致 {rhythm_same}/{len(shared)}"
        )
        if not ok:
            failures += 1
        groups[f"pair:{left_dir.parent.name}:{right_dir.parent.name}"] = {
            "shared": len(shared),
            "plan_same": plan_same,
            "rhythm_same": rhythm_same,
            "ok": ok,
        }

    if args.json:
        Path(args.json).write_text(
            json.dumps({"failures": failures, "groups": groups}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[json] {args.json}")

    print("全部通过" if failures == 0 else f"有 {failures} 项未通过")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
