"""把同学提交上来的结果合并成一张表（带校验）。

    python scripts/collect_submissions.py --input reports/submissions/ab --trials 12

输入：一个目录（含子目录）里的若干 ``*.json``。支持两种来源：

- 页面「提交」写进对象存储的 JSON（``submitted_at`` + ``submission_id``）；
- 页面「导出」下载的 JSON（``exported_at``，没有 ``submission_id``）。

它会做四件事，缺一不可：

1. **校验**：构建号、题数、题号唯一、``choice`` 合法；任何一项不对就记进 ``issues.md``，
   不参与统计，也不让一个坏文件中断整批；
2. **重算选择**：不信任文件里写好的 ``picked_label``，一律按
   ``choice`` + ``a_label``/``b_label`` 重新算，防止有人（或脚本）改坏了标签；
   给了 ``--trials-map`` 时，标签直接取冻结表，上传的标签只用于比对并记进 ``issues``；
3. **去重**：有 ``submission_id`` 的按它去重（同一份重复提交只算一次）；
   没有的按「听者代号 + 构建号」保留最新一份；
4. **报告**：``summary.md``（分布）、``trials.csv``（逐人逐题）、``aggregate.json``、``issues.md``。

刻意**不做**显著性检验：n≈10、二选一，检验没有意义。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from fnmatch import fnmatch
from pathlib import Path
from typing import Dict, List, Optional, Tuple

VALID_CHOICES = ("a", "b", "?")


def _time_of(blob: Dict) -> str:
    return str(blob.get("submitted_at") or blob.get("exported_at") or "")


def _load(path: Path) -> Tuple[Optional[Dict], Optional[str]]:
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # 坏 JSON 不该中断整批
        return None, f"无法解析 JSON：{exc}"
    if not isinstance(blob, dict) or not isinstance(blob.get("trials"), list):
        return None, "缺少 trials 数组"
    return blob, None


def _load_trials_map(path: Path) -> Dict[str, Dict]:
    """读取冻结的 trials.json，返回 ``{题号: 卡片}``。

    兼容两种已经存在的 schema：

    - 线上 ``deploy/listening-results/src/trial-map.json`` 的扁平写法
      ``{"trials": [{"trial": "s11", ...}, ...]}``；
    - ``reports/ab_v2/trials.json`` 的分组写法
      ``{"sections": [{"key": "s1", "cards": [{"index": 1, ...}]}]}``，
      题号为 ``section.key`` + ``card.index``（例如 ``s11``）。
    """
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"[x] 无法读取 --trials-map {path}：{exc}") from exc
    mapping: Dict[str, Dict] = {}
    if isinstance(blob, dict) and isinstance(blob.get("trials"), list):
        for item in blob["trials"]:
            if isinstance(item, dict) and item.get("trial") is not None:
                mapping[str(item["trial"])] = item
    if isinstance(blob, dict) and isinstance(blob.get("sections"), list):
        for section in blob["sections"]:
            if not isinstance(section, dict):
                continue
            key = str(section.get("key") or "")
            for card in section.get("cards") or []:
                if isinstance(card, dict) and card.get("index") is not None:
                    mapping[f"{key}{card['index']}"] = card
    if not mapping:
        raise SystemExit(f"[x] --trials-map {path} 里没有可用的题目信息")
    return mapping


def _validate(
    blob: Dict,
    *,
    build: str,
    expected_trials: int,
    trials_map: Optional[Dict[str, Dict]] = None,
) -> List[str]:
    problems: List[str] = []
    if build and blob.get("build") != build:
        problems.append(f"构建号不符（{blob.get('build')} ≠ {build}）")
    trials = blob.get("trials") or []
    if expected_trials and len(trials) != expected_trials:
        problems.append(f"题数不符（{len(trials)} ≠ {expected_trials}）")
    bad_rows = [index for index, row in enumerate(trials) if not isinstance(row, dict)]
    if bad_rows:
        problems.append(f"第 {bad_rows[:5]} 项不是题目对象（从 0 数）")
    rows = [row for row in trials if isinstance(row, dict)]
    ids = [str(row.get("trial")) for row in rows]
    if len(set(ids)) != len(ids):
        duplicated = [k for k, v in Counter(ids).items() if v > 1]
        problems.append(f"题号重复：{duplicated}")
    bad_choices = [row.get("trial") for row in rows if row.get("choice") not in VALID_CHOICES]
    if bad_choices:
        problems.append(f"choice 非法：{bad_choices[:5]}")
    if trials_map is not None:
        unknown = [row.get("trial") for row in rows if str(row.get("trial")) not in trials_map]
        if unknown:
            problems.append(f"题号不在冻结表中：{unknown[:5]}")
    else:
        missing_labels = [
            row.get("trial") for row in rows if not row.get("a_label") or not row.get("b_label")
        ]
        if missing_labels:
            problems.append(f"缺方法标签：{missing_labels[:5]}")
    return problems


def _resolved_pick(row: Dict) -> Optional[str]:
    """按 choice 重新算「选了哪个方法」，不信任文件里自带的 picked_label。"""
    choice = row.get("choice")
    if choice == "?":
        return "听不出"
    if choice == "a":
        return row.get("a_label")
    if choice == "b":
        return row.get("b_label")
    return None


def _truth_row(row: Dict, trials_map: Optional[Dict[str, Dict]]) -> Optional[Dict]:
    """返回带权威标签的一行。

    没有 ``--trials-map`` 时原样返回上传行；给了冻结表就用表里的
    ``a_label``/``b_label``/``a_side``/``b_side`` 覆盖上传值（上传值只用于比对）。
    题号不在表里时返回 ``None``。
    """
    if trials_map is None:
        return row
    truth = trials_map.get(str(row.get("trial")))
    if not isinstance(truth, dict):
        return None
    merged = dict(row)
    for field in ("a_label", "b_label", "a_side", "b_side"):
        if truth.get(field) is not None:
            merged[field] = truth[field]
    return merged


def _who(blob: Dict, path: Path) -> str:
    """听者代号。页面允许不填代号，这时用 submission_id 前 8 位兜底，
    避免把文件名（anon-<完整 uuid>）原样塞进表格。"""
    name = (blob.get("listener") or "").strip()
    if name:
        return name
    sid = str(blob.get("submission_id") or "")
    return f"匿名-{(sid or path.stem)[:8]}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="存放提交 JSON 的目录（可含子目录）")
    parser.add_argument("--out", default="reports/submissions")
    parser.add_argument("--build", default="", help="期望的构建号；留空则取出现次数最多的那个")
    parser.add_argument("--trials", type=int, default=0, help="期望题数；留空则不检查")
    parser.add_argument(
        "--trials-map", default="",
        help="冻结的 trials.json（每题真实的 a_label/b_label）；给定时按它重算选择，并记录与上传标签的差异",
    )
    parser.add_argument(
        "--exclude", action="append", default=[],
        help="按文件名通配排除（可写多次），用于剔掉作者自测或重复导出的文件，例如 --exclude 'anon-a2e710fe*'",
    )
    args = parser.parse_args()
    trials_map = _load_trials_map(Path(args.trials_map)) if args.trials_map else None

    files = sorted(Path(args.input).rglob("*.json"))
    if args.exclude:
        kept = [p for p in files if not any(fnmatch(p.name, pat) for pat in args.exclude)]
        print(f"[info] 排除 {len(files) - len(kept)} 个文件（--exclude）")
        files = kept
        if not files:
            raise SystemExit(f"[x] --exclude 把 {args.input} 里的 json 全排掉了，没有剩余可汇总的文件")
    if not files:
        raise SystemExit(f"[x] {args.input} 里没有 json")

    raw: List[Tuple[Path, Dict]] = []
    issues: List[Dict[str, str]] = []
    for path in files:
        blob, error = _load(path)
        if error:
            issues.append({"file": str(path), "problem": error})
            continue
        blob["_file"] = str(path)
        raw.append((path, blob))

    if not raw:
        # 所有 JSON 都坏了：仍然写报告，但不能在 most_common(1)[0][0] 上崩掉。
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "issues.md").write_text(
            "\n".join(
                ["# 需要人工看一眼的文件", ""]
                + [f"- `{item['file']}`：{item['problem']}" for item in issues]
            )
            + "\n",
            encoding="utf-8",
        )
        (out / "summary.md").write_text(
            "# 听者结果汇总\n\n没有可解析的提交文件（0 个有效）。\n", encoding="utf-8"
        )
        (out / "aggregate.json").write_text(
            json.dumps(
                {
                    "build": "",
                    "listeners": [],
                    "by_section": {},
                    "per_trial": {},
                    "issues": issues,
                    "duplicates": [],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"[x] {len(files)} 个文件全部无法解析，详见 {out / 'issues.md'}")
        return 1

    build = args.build or Counter(blob.get("build") for _, blob in raw).most_common(1)[0][0]
    print(f"[info] 构建号 {build}，可解析文件 {len(raw)}/{len(files)}")

    valid: List[Tuple[Path, Dict]] = []
    for path, blob in raw:
        problems = _validate(
            blob, build=build, expected_trials=args.trials, trials_map=trials_map
        )
        if problems:
            issues.append({"file": str(path), "problem": "；".join(problems)})
        else:
            valid.append((path, blob))

    # 去重：有 submission_id 按它；没有按「听者 + 构建」
    seen: Dict[str, Tuple[Path, Dict]] = {}
    duplicates: List[Dict[str, str]] = []
    for path, blob in valid:
        listener = _who(blob, path)
        sid = blob.get("submission_id")
        key = f"sid:{sid}" if sid else f"who:{listener}|{blob.get('build')}"
        if key in seen:
            old_path, old_blob = seen[key]
            keep_new = _time_of(blob) >= _time_of(old_blob)
            duplicates.append(
                {
                    "kept": str(path if keep_new else old_path),
                    "dropped": str(old_path if keep_new else path),
                    "key": key,
                }
            )
            if keep_new:
                seen[key] = (path, blob)
        else:
            seen[key] = (path, blob)

    latest = list(seen.values())
    listeners = sorted({_who(blob, path) for path, blob in latest})
    name_counter = Counter(_who(blob, path) for path, blob in latest)
    for name, count in name_counter.items():
        if count > 1:
            issues.append({"file": "（多个文件）", "problem": f"听者代号 `{name}` 出现 {count} 份，请确认是不是同一个人"})

    by_section: Dict[str, Counter] = defaultdict(Counter)
    per_trial: Dict[str, Counter] = defaultdict(Counter)
    label_mismatch = 0
    rows: List[Dict] = []
    for path, blob in sorted(latest, key=lambda item: _time_of(item[1])):
        who = _who(blob, path)
        mismatched: List[str] = []
        for row in blob.get("trials") or []:
            if not isinstance(row, dict):
                continue
            truth = _truth_row(row, trials_map)
            if truth is None:
                mismatched.append(f"{row.get('trial')}（不在冻结表）")
                continue
            if trials_map is not None:
                for field in ("a_label", "b_label", "a_side", "b_side"):
                    if row.get(field) != truth.get(field):
                        mismatched.append(
                            f"{row.get('trial')}.{field}: {row.get(field)!r}≠{truth.get(field)!r}"
                        )
                        break
            picked = _resolved_pick(truth)
            if picked and row.get("picked_label") and picked != row.get("picked_label"):
                label_mismatch += 1
            section = truth.get("section") or "?"
            by_section[section]["总计"] += 1
            if picked == "听不出":
                by_section[section]["听不出"] += 1
            elif picked:
                by_section[section][picked] += 1
            per_trial[truth.get("trial")][picked or "未答"] += 1
            rows.append(
                {
                    "listener": who,
                    "submission_id": blob.get("submission_id") or "",
                    "build": blob.get("build"),
                    "submitted_at": _time_of(blob),
                    "section": section,
                    "trial": truth.get("trial"),
                    "piece": truth.get("piece"),
                    "choice": truth.get("choice"),
                    "picked_label": picked,
                    "a_label": truth.get("a_label"),
                    "b_label": truth.get("b_label"),
                    "a_side": truth.get("a_side"),
                    "b_side": truth.get("b_side"),
                }
            )
        if mismatched:
            extra = f"（共 {len(mismatched)} 条）" if len(mismatched) > 3 else ""
            issues.append(
                {
                    "file": str(path),
                    "problem": "与冻结表不符，已按冻结表重算：" + "；".join(mismatched[:3]) + extra,
                }
            )

    if label_mismatch:
        issues.append(
            {
                "file": "（多个文件）",
                "problem": f"{label_mismatch} 条记录的 picked_label 与 choice+标签不一致，已按 choice 重算",
            }
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out / "trials.csv", "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        "# 听者结果汇总",
        "",
        f"构建 `{build}` · 听者 **{len(listeners)}** 位（{'、'.join(listeners)}）· 逐题 {len(rows)} 条",
        "",
        "## 每个对照的选择分布",
        "",
    ]
    for section, counter in by_section.items():
        lines.append(f"### {section}")
        lines.append("")
        lines.append("| 选项 | 次数 |")
        lines.append("|---|---:|")
        for label, count in counter.most_common():
            if label == "总计":
                continue
            lines.append(f"| {label} | {count} |")
        lines.append(f"| **合计** | {counter['总计']} |")
        lines.append("")
    lines += ["## 逐题分布（看哪几首大家都同意）", "", "| 题号 | 选择 |", "|---|---|"]
    for trial in sorted(per_trial):
        parts = "、".join(f"{k} ×{v}" for k, v in per_trial[trial].most_common())
        lines.append(f"| {str(trial).upper()} | {parts} |")
    lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    (out / "aggregate.json").write_text(
        json.dumps(
            {
                "build": build,
                "listeners": listeners,
                "by_section": {k: dict(v) for k, v in by_section.items()},
                "per_trial": {k: dict(v) for k, v in per_trial.items()},
                "issues": issues,
                "duplicates": duplicates,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if issues or duplicates:
        lines = ["# 需要人工看一眼的文件", ""]
        for item in issues:
            lines.append(f"- `{item['file']}`：{item['problem']}")
        for dup in duplicates:
            lines.append(f"- 重复：保留 `{dup['kept']}`，丢弃 `{dup['dropped']}`")
        (out / "issues.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n每个对照的选择分布：")
    for section, counter in by_section.items():
        parts = ", ".join(f"{k} {v}" for k, v in counter.items() if k != "总计")
        print(f"  {section}: {parts}（合计 {counter['总计']}）")
    if issues or duplicates:
        print(f"\n[!] {len(issues)} 条问题、{len(duplicates)} 条重复 → {out / 'issues.md'}")
    print(f"\n[ok] {out / 'summary.md'} · {out / 'trials.csv'} · {out / 'aggregate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
