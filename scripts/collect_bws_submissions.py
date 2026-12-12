"""Collect, validate, deduplicate, and analyze v5 3-track blind listening submissions.

Supports:
  - ``3-track-approval-best`` (default): multi-select approval (``good`` + ``good_none``)
    plus single-select top-1 best (``best``).
  - ``3-track-bws-turing`` (legacy): Best-Worst Scaling + Turing test.

Usage:
    python scripts/collect_bws_submissions.py \
        --submissions reports/submissions/v5_bws \
        --key secret/v5_bws_answer_key.json \
        --out reports/bws_results

Writes ``summary.json`` and ``summary.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from fnmatch import fnmatch
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

VALID_SLOTS = ("X", "Y", "Z")
VALID_TURING = ("X", "Y", "Z", "?")

PROTOCOL_APPROVAL_BEST = "3-track-approval-best"
PROTOCOL_LEGACY_BWS = "3-track-bws-turing"

SYSTEM_LABELS: Dict[str, str] = {
    "ft_pop909_t18_aug6": "POP909 预训练微调 (ft_pop909)",
    "scratch_t18_aug6": "从零训练基线 (scratch)",
    "human_ref": "人类作曲家原曲 (human_ref)",
}

PAIR_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "ft_pop909_vs_scratch",
        "ft_pop909_t18_aug6",
        "scratch_t18_aug6",
        "ft_pop909 vs scratch",
    ),
    (
        "ft_pop909_vs_human_ref",
        "ft_pop909_t18_aug6",
        "human_ref",
        "ft_pop909 vs human_ref",
    ),
    (
        "human_ref_vs_scratch",
        "human_ref",
        "scratch_t18_aug6",
        "human_ref vs scratch",
    ),
)


def exact_binomial_sign_test_pvalue(wins: int, total: int) -> float:
    """Exact two-sided binomial sign-test p-value under H0: p = 0.5."""
    if total <= 0:
        return 1.0
    if wins < 0 or wins > total:
        raise ValueError(f"Invalid wins/total: {wins}/{total}")
    k = min(wins, total - wins)
    tail_num = sum(math.comb(total, i) for i in range(k + 1))
    prob = float(Fraction(tail_num, 1 << total))
    return min(1.0, 2.0 * prob)


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > total:
        raise ValueError(f"Invalid successes/total: {successes}/{total}")
    p = successes / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = max(0.0, round(center - half, 6))
    high = min(1.0, round(center + half, 6))
    return (low, high)


def _timestamp_of(blob: Dict) -> str:
    return str(blob.get("submitted_at") or blob.get("exported_at") or "")


def _listener_label(blob: Dict, path: Path) -> str:
    name = str(blob.get("listener") or "").strip()
    if name:
        return name
    sid = str(blob.get("submission_id") or "").strip()
    return f"匿名-{(sid or path.stem)[:8]}"


def _load_key(key_path: Path) -> Tuple[Dict, Dict[str, Dict]]:
    key = json.loads(key_path.read_text(encoding="utf-8-sig"))
    if not isinstance(key, dict) or not isinstance(key.get("trials"), list) or not key["trials"]:
        raise ValueError(f"Invalid answer key file: {key_path}")
    trial_map: Dict[str, Dict] = {}
    expected_systems = set(key.get("systems") or SYSTEM_LABELS.keys())
    for item in key["trials"]:
        tid = str(item["trial"])
        slot_map = item.get("slot_to_system")
        if not isinstance(slot_map, dict) or set(slot_map.keys()) != set(VALID_SLOTS):
            raise ValueError(f"Answer key trial {tid} has invalid slot_to_system: {slot_map}")
        if len(set(slot_map.values())) != len(VALID_SLOTS) or set(slot_map.values()) != expected_systems:
            raise ValueError(
                f"Answer key trial {tid} must map X/Y/Z bijectively onto {sorted(expected_systems)}: {slot_map}"
            )
        trial_map[tid] = item
    return key, trial_map


def _validate_submission(
    blob: Dict,
    *,
    expected_build: str,
    expected_protocol: str,
    trial_map: Dict[str, Dict],
) -> List[str]:
    problems: List[str] = []
    if expected_build and str(blob.get("build") or "") != expected_build:
        problems.append(f"build 不符（{blob.get('build')} != {expected_build}）")

    sub_protocol = blob.get("protocol")
    if sub_protocol is not None and str(sub_protocol) != expected_protocol:
        problems.append(f"protocol 不符（{sub_protocol} != {expected_protocol}）")

    trials = blob.get("trials")
    if not isinstance(trials, list):
        problems.append("缺少 trials 数组")
        return problems

    expected_ids = set(trial_map.keys())
    if len(trials) != len(expected_ids):
        problems.append(f"题数不符（{len(trials)} != {len(expected_ids)}）")

    seen_ids: List[str] = []
    for idx, row in enumerate(trials):
        if not isinstance(row, dict):
            problems.append(f"第 {idx} 项不是对象")
            continue
        tid = str(row.get("trial") or "")
        seen_ids.append(tid)
        if tid not in expected_ids:
            problems.append(f"未知题号：{tid}")
            continue

        if expected_protocol == PROTOCOL_APPROVAL_BEST:
            good = row.get("good")
            good_none = row.get("good_none")
            best = row.get("best")

            if not isinstance(good, list):
                problems.append(f"{tid} 的 good 必须是列表：{good}")
            else:
                invalid_slots = [s for s in good if not isinstance(s, str) or s not in VALID_SLOTS]
                if invalid_slots:
                    problems.append(f"{tid} 的 good 含非法槽位：{invalid_slots}")
                if len(set(good)) != len(good):
                    problems.append(f"{tid} 的 good 含重复槽位：{good}")

            if not isinstance(good_none, bool):
                problems.append(f"{tid} 的 good_none 必须是布尔值：{good_none}")
            elif isinstance(good, list):
                if good_none and len(good) != 0:
                    problems.append(f"{tid} 同时选了「都不太行」与认可片段：{good}")
                if (not good_none) and len(good) == 0:
                    problems.append(f"{tid} 的问题 1 未作答（good 为空且 good_none 为 false）")

            if not isinstance(best, str) or best not in VALID_SLOTS:
                problems.append(f"{tid} 的 best 非法：{best}")
        else:
            best = row.get("best")
            worst = row.get("worst")
            human_guess = row.get("human_guess")
            if best not in VALID_SLOTS:
                problems.append(f"{tid} 的 best 非法：{best}")
            if worst not in VALID_SLOTS:
                problems.append(f"{tid} 的 worst 非法：{worst}")
            if best in VALID_SLOTS and worst in VALID_SLOTS and best == worst:
                problems.append(f"{tid} 的 best 与 worst 相同（{best}）")
            if human_guess not in VALID_TURING:
                problems.append(f"{tid} 的 human_guess 非法：{human_guess}")

    dup_ids = [tid for tid, count in Counter(seen_ids).items() if count > 1]
    if dup_ids:
        problems.append(f"题号重复：{sorted(dup_ids)}")
    missing_ids = sorted(expected_ids - set(seen_ids))
    if missing_ids:
        problems.append(f"缺少题目：{missing_ids}")

    return problems


def _dedupe_key(blob: Dict) -> Tuple[str, str]:
    sid = str(blob.get("submission_id") or "").strip()
    if sid:
        return ("submission_id", sid)
    listener = str(blob.get("listener") or "").strip()
    build = str(blob.get("build") or "").strip()
    if listener:
        return ("listener_build", f"{build}::{listener}")
    canonical = json.dumps(blob.get("trials", []), sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return ("anon_digest", f"{build}::{digest}")


def _load_and_dedupe(
    *,
    submissions_dir: Path,
    expected_build: str,
    expected_protocol: str,
    trial_map: Dict[str, Dict],
    exclude_patterns: Sequence[str] = (),
) -> Tuple[List[Path], List[Tuple[Path, Dict]], List[Dict[str, str]], List[Dict[str, str]]]:
    files = sorted(submissions_dir.rglob("*.json")) if submissions_dir.exists() else []
    if exclude_patterns:
        files = [
            p for p in files if not any(fnmatch(p.name, pat) for pat in exclude_patterns)
        ]

    issues: List[Dict[str, str]] = []
    valid_records: List[Tuple[Path, Dict]] = []

    for path in files:
        try:
            blob = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            issues.append({"file": str(path), "problem": f"无法解析 JSON：{exc}"})
            continue
        if not isinstance(blob, dict):
            issues.append({"file": str(path), "problem": "JSON 根对象不是字典"})
            continue
        problems = _validate_submission(
            blob,
            expected_build=expected_build,
            expected_protocol=expected_protocol,
            trial_map=trial_map,
        )
        if problems:
            issues.append({"file": str(path), "problem": "；".join(problems)})
            continue
        valid_records.append((path, blob))

    # Deduplicate: keep latest timestamp (tie-break by path name).
    kept_by_key: Dict[Tuple[str, str], Tuple[Path, Dict]] = {}
    duplicates: List[Dict[str, str]] = []
    for path, blob in valid_records:
        dkey = _dedupe_key(blob)
        if dkey not in kept_by_key:
            kept_by_key[dkey] = (path, blob)
            continue
        prev_path, prev_blob = kept_by_key[dkey]
        cur_rank = (_timestamp_of(blob), path.as_posix())
        prev_rank = (_timestamp_of(prev_blob), prev_path.as_posix())
        if cur_rank >= prev_rank:
            duplicates.append(
                {
                    "dedupe_by": dkey[0],
                    "key": dkey[1],
                    "dropped_file": str(prev_path),
                    "kept_file": str(path),
                }
            )
            kept_by_key[dkey] = (path, blob)
        else:
            duplicates.append(
                {
                    "dedupe_by": dkey[0],
                    "key": dkey[1],
                    "dropped_file": str(path),
                    "kept_file": str(prev_path),
                }
            )

    deduped = sorted(
        kept_by_key.values(),
        key=lambda item: (_timestamp_of(item[1]), item[0].as_posix()),
    )
    return files, deduped, duplicates, issues


def _analyze_approval_best(
    *,
    build: str,
    protocol: str,
    systems: List[str],
    ordered_trials: List[Dict],
    trial_map: Dict[str, Dict],
    files: List[Path],
    deduped: List[Tuple[Path, Dict]],
    duplicates: List[Dict[str, str]],
    issues: List[Dict[str, str]],
) -> Dict:
    listeners = [_listener_label(blob, path) for path, blob in deduped]
    num_listeners = len(deduped)
    num_trials = len(ordered_trials)
    total_judgments = num_listeners * num_trials

    approval_counts: Counter = Counter()
    best_counts: Counter = Counter()
    none_approval_count = 0
    total_approvals = 0

    pooled_only_a: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}
    pooled_only_b: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}

    listener_app_wins: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}
    listener_app_losses: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}
    listener_app_ties: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}

    listener_best_wins: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}
    listener_best_losses: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}
    listener_best_ties: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}

    per_piece_acc: Dict[str, Dict] = {}
    for item in ordered_trials:
        tid = str(item["trial"])
        per_piece_acc[tid] = {
            "trial": tid,
            "index": int(item["index"]),
            "piece": str(item["piece"]),
            "seam_sec": float(item["seam_sec"]),
            "n": 0,
            "none_approval_count": 0,
            "approval": Counter(),
            "best": Counter(),
        }

    for _path, blob in deduped:
        l_app: Counter = Counter()
        l_best: Counter = Counter()
        for row in blob["trials"]:
            tid = str(row["trial"])
            slot_to_sys = trial_map[tid]["slot_to_system"]
            approved_systems = {slot_to_sys[str(slot)] for slot in row["good"]}
            best_sys = slot_to_sys[str(row["best"])]

            piece_acc = per_piece_acc[tid]
            piece_acc["n"] += 1

            if row["good_none"]:
                none_approval_count += 1
                piece_acc["none_approval_count"] += 1

            for sys_id in approved_systems:
                approval_counts[sys_id] += 1
                piece_acc["approval"][sys_id] += 1
                l_app[sys_id] += 1
                total_approvals += 1

            best_counts[best_sys] += 1
            piece_acc["best"][best_sys] += 1
            l_best[best_sys] += 1

            for pair_name, sys_a, sys_b, _label in PAIR_SPECS:
                has_a = sys_a in approved_systems
                has_b = sys_b in approved_systems
                if has_a and not has_b:
                    pooled_only_a[pair_name] += 1
                elif has_b and not has_a:
                    pooled_only_b[pair_name] += 1

        for pair_name, sys_a, sys_b, _label in PAIR_SPECS:
            if l_app[sys_a] > l_app[sys_b]:
                listener_app_wins[pair_name] += 1
            elif l_app[sys_a] < l_app[sys_b]:
                listener_app_losses[pair_name] += 1
            else:
                listener_app_ties[pair_name] += 1

            if l_best[sys_a] > l_best[sys_b]:
                listener_best_wins[pair_name] += 1
            elif l_best[sys_a] < l_best[sys_b]:
                listener_best_losses[pair_name] += 1
            else:
                listener_best_ties[pair_name] += 1

    # 1. Per-system approval rate & top-1 best choice rate
    systems_summary: Dict[str, Dict] = {}
    for sys_id in systems:
        a_cnt = int(approval_counts[sys_id])
        b_cnt = int(best_counts[sys_id])
        a_ci = wilson_ci(a_cnt, total_judgments)
        b_ci = wilson_ci(b_cnt, total_judgments)
        systems_summary[sys_id] = {
            "label": SYSTEM_LABELS.get(sys_id, sys_id),
            "approval_count": a_cnt,
            "approval_rate": round(a_cnt / total_judgments, 6) if total_judgments > 0 else 0.0,
            "approval_ci95": [a_ci[0], a_ci[1]],
            "best_count": b_cnt,
            "best_rate": round(b_cnt / total_judgments, 6) if total_judgments > 0 else 0.0,
            "best_ci95": [b_ci[0], b_ci[1]],
            "total_judgments": total_judgments,
        }

    approval_overview = {
        "none_approval_count": none_approval_count,
        "none_approval_rate": round(none_approval_count / total_judgments, 6) if total_judgments > 0 else 0.0,
        "total_approvals": total_approvals,
        "mean_approved_per_trial": round(total_approvals / total_judgments, 6) if total_judgments > 0 else 0.0,
    }

    # 2. Listener-level independent exact sign tests (approval & best)
    approval_sign_tests: Dict[str, Dict] = {}
    best_sign_tests: Dict[str, Dict] = {}
    for pair_name, sys_a, sys_b, label in PAIR_SPECS:
        aw = int(listener_app_wins[pair_name])
        al = int(listener_app_losses[pair_name])
        at = int(listener_app_ties[pair_name])
        ap = exact_binomial_sign_test_pvalue(aw, aw + al)
        approval_sign_tests[pair_name] = {
            "label": label,
            "system_a": sys_a,
            "system_b": sys_b,
            "listener_wins_a": aw,
            "listener_losses_a": al,
            "listener_ties": at,
            "listener_decided": aw + al,
            "listener_sign_test_p_value": round(ap, 8),
            "pooled_approvals_a": int(approval_counts[sys_a]),
            "pooled_approvals_b": int(approval_counts[sys_b]),
            "pooled_only_a": int(pooled_only_a[pair_name]),
            "pooled_only_b": int(pooled_only_b[pair_name]),
        }

        bw = int(listener_best_wins[pair_name])
        bl = int(listener_best_losses[pair_name])
        bt = int(listener_best_ties[pair_name])
        bp = exact_binomial_sign_test_pvalue(bw, bw + bl)
        best_sign_tests[pair_name] = {
            "label": label,
            "system_a": sys_a,
            "system_b": sys_b,
            "listener_wins_a": bw,
            "listener_losses_a": bl,
            "listener_ties": bt,
            "listener_decided": bw + bl,
            "listener_sign_test_p_value": round(bp, 8),
            "pooled_best_a": int(best_counts[sys_a]),
            "pooled_best_b": int(best_counts[sys_b]),
        }

    # 3. ft_pop909 vs human_ref summary
    ft_id = "ft_pop909_t18_aug6"
    hu_id = "human_ref"
    sc_id = "scratch_t18_aug6"
    ft_app_rate = systems_summary.get(ft_id, {}).get("approval_rate", 0.0)
    hu_app_rate = systems_summary.get(hu_id, {}).get("approval_rate", 0.0)
    ft_best_cnt = int(best_counts[ft_id])
    hu_best_cnt = int(best_counts[hu_id])
    sc_best_cnt = int(best_counts[sc_id])
    ft_plus_hu_best = ft_best_cnt + hu_best_cnt

    ft_vs_human = {
        "ft_approval_rate": ft_app_rate,
        "human_approval_rate": hu_app_rate,
        "approval_rate_gap": round(ft_app_rate - hu_app_rate, 6),
        "ft_best_count": ft_best_cnt,
        "human_best_count": hu_best_cnt,
        "scratch_best_count": sc_best_cnt,
        "ft_best_rate_overall": round(ft_best_cnt / total_judgments, 6) if total_judgments > 0 else 0.0,
        "ft_best_fooling_share_vs_human": (
            round(ft_best_cnt / ft_plus_hu_best, 6) if ft_plus_hu_best > 0 else 0.0
        ),
        "approval_listener_sign_test_p_value": approval_sign_tests["ft_pop909_vs_human_ref"][
            "listener_sign_test_p_value"
        ],
        "best_listener_sign_test_p_value": best_sign_tests["ft_pop909_vs_human_ref"][
            "listener_sign_test_p_value"
        ],
    }

    # 4. Per-piece breakdown
    per_piece_summary: List[Dict] = []
    for item in ordered_trials:
        tid = str(item["trial"])
        acc = per_piece_acc[tid]
        n = int(acc["n"])
        piece_systems: Dict[str, Dict] = {}
        for sys_id in systems:
            a_cnt = int(acc["approval"][sys_id])
            b_cnt = int(acc["best"][sys_id])
            piece_systems[sys_id] = {
                "approval_count": a_cnt,
                "approval_rate": round(a_cnt / n, 6) if n > 0 else 0.0,
                "best_count": b_cnt,
                "best_rate": round(b_cnt / n, 6) if n > 0 else 0.0,
            }
        per_piece_summary.append(
            {
                "trial": tid,
                "index": acc["index"],
                "piece": acc["piece"],
                "seam_sec": acc["seam_sec"],
                "judgments": n,
                "none_approval_count": int(acc["none_approval_count"]),
                "none_approval_rate": round(acc["none_approval_count"] / n, 6) if n > 0 else 0.0,
                "systems": piece_systems,
            }
        )

    return {
        "build": build,
        "protocol": protocol,
        "files_scanned": len(files),
        "num_listeners": num_listeners,
        "num_trials": num_trials,
        "total_judgments": total_judgments,
        "listeners": listeners,
        "systems": systems_summary,
        "approval_overview": approval_overview,
        "listener_sign_tests": {
            "approval": approval_sign_tests,
            "best": best_sign_tests,
        },
        "ft_vs_human": ft_vs_human,
        "per_piece": per_piece_summary,
        "duplicates": duplicates,
        "issues": issues,
    }


def _analyze_legacy_bws(
    *,
    build: str,
    protocol: str,
    systems: List[str],
    ordered_trials: List[Dict],
    trial_map: Dict[str, Dict],
    files: List[Path],
    deduped: List[Tuple[Path, Dict]],
    duplicates: List[Dict[str, str]],
    issues: List[Dict[str, str]],
) -> Dict:
    listeners = [_listener_label(blob, path) for path, blob in deduped]
    num_listeners = len(deduped)
    num_trials = len(ordered_trials)
    total_judgments = num_listeners * num_trials

    best_counts: Counter = Counter()
    middle_counts: Counter = Counter()
    worst_counts: Counter = Counter()
    turing_counts: Counter = Counter()
    pair_wins: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}

    per_piece_acc: Dict[str, Dict] = {}
    for item in ordered_trials:
        tid = str(item["trial"])
        per_piece_acc[tid] = {
            "trial": tid,
            "index": int(item["index"]),
            "piece": str(item["piece"]),
            "seam_sec": float(item["seam_sec"]),
            "n": 0,
            "best": Counter(),
            "middle": Counter(),
            "worst": Counter(),
            "turing": Counter(),
            "pair_wins": {name: 0 for name, _, _, _ in PAIR_SPECS},
        }

    listener_pair_wins: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}
    listener_pair_losses: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}
    listener_pair_ties: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}

    for _path, blob in deduped:
        per_listener_a: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}
        per_listener_b: Dict[str, int] = {name: 0 for name, _, _, _ in PAIR_SPECS}
        for row in blob["trials"]:
            tid = str(row["trial"])
            slot_to_sys = trial_map[tid]["slot_to_system"]
            best_slot = str(row["best"])
            worst_slot = str(row["worst"])
            middle_slot = next(s for s in VALID_SLOTS if s != best_slot and s != worst_slot)

            best_sys = slot_to_sys[best_slot]
            middle_sys = slot_to_sys[middle_slot]
            worst_sys = slot_to_sys[worst_slot]

            rank_of = {best_sys: 1, middle_sys: 2, worst_sys: 3}

            best_counts[best_sys] += 1
            middle_counts[middle_sys] += 1
            worst_counts[worst_sys] += 1

            hg_slot = str(row["human_guess"])
            hg_key = "unsure" if hg_slot == "?" else slot_to_sys[hg_slot]
            turing_counts[hg_key] += 1

            piece_acc = per_piece_acc[tid]
            piece_acc["n"] += 1
            piece_acc["best"][best_sys] += 1
            piece_acc["middle"][middle_sys] += 1
            piece_acc["worst"][worst_sys] += 1
            piece_acc["turing"][hg_key] += 1

            for pair_name, sys_a, sys_b, _label in PAIR_SPECS:
                if rank_of[sys_a] < rank_of[sys_b]:
                    pair_wins[pair_name] += 1
                    piece_acc["pair_wins"][pair_name] += 1
                    per_listener_a[pair_name] += 1
                else:
                    per_listener_b[pair_name] += 1
        for pair_name, _a, _b, _label in PAIR_SPECS:
            if per_listener_a[pair_name] > per_listener_b[pair_name]:
                listener_pair_wins[pair_name] += 1
            elif per_listener_a[pair_name] < per_listener_b[pair_name]:
                listener_pair_losses[pair_name] += 1
            else:
                listener_pair_ties[pair_name] += 1

    bws_summary: Dict[str, Dict] = {}
    for sys_id in systems:
        b = int(best_counts[sys_id])
        m = int(middle_counts[sys_id])
        w = int(worst_counts[sys_id])
        denom = total_judgments
        bws_summary[sys_id] = {
            "label": SYSTEM_LABELS.get(sys_id, sys_id),
            "best_count": b,
            "middle_count": m,
            "worst_count": w,
            "total_judgments": denom,
            "best_rate": round(b / denom, 6) if denom > 0 else 0.0,
            "middle_rate": round(m / denom, 6) if denom > 0 else 0.0,
            "worst_rate": round(w / denom, 6) if denom > 0 else 0.0,
            "bws_score": round((b - w) / denom, 6) if denom > 0 else 0.0,
            "mean_rank": round((b + 2 * m + 3 * w) / denom, 6) if denom > 0 else 0.0,
        }

    pairwise_summary: Dict[str, Dict] = {}
    for pair_name, sys_a, sys_b, label in PAIR_SPECS:
        wins_a = int(pair_wins[pair_name])
        wins_b = total_judgments - wins_a
        win_rate_a = round(wins_a / total_judgments, 6) if total_judgments > 0 else 0.0
        pooled_p = exact_binomial_sign_test_pvalue(wins_a, total_judgments)
        lw = int(listener_pair_wins[pair_name])
        ll = int(listener_pair_losses[pair_name])
        lt = int(listener_pair_ties[pair_name])
        listener_p = exact_binomial_sign_test_pvalue(lw, lw + ll)
        pairwise_summary[pair_name] = {
            "label": label,
            "system_a": sys_a,
            "system_b": sys_b,
            "wins_a": wins_a,
            "wins_b": wins_b,
            "total": total_judgments,
            "win_rate_a": win_rate_a,
            "sign_test_p_value": round(pooled_p, 8),
            "pooled_sign_test_p_descriptive": round(pooled_p, 8),
            "listener_wins_a": lw,
            "listener_losses_a": ll,
            "listener_ties": lt,
            "listener_sign_test_p_value": round(listener_p, 8),
        }

    human_cnt = int(turing_counts["human_ref"])
    ft_cnt = int(turing_counts["ft_pop909_t18_aug6"])
    scratch_cnt = int(turing_counts["scratch_t18_aug6"])
    unsure_cnt = int(turing_counts["unsure"])
    decided = total_judgments - unsure_cnt

    turing_summary = {
        "total_judgments": total_judgments,
        "decided_judgments": decided,
        "counts": {
            "human_ref": human_cnt,
            "ft_pop909_t18_aug6": ft_cnt,
            "scratch_t18_aug6": scratch_cnt,
            "unsure": unsure_cnt,
        },
        "rates": {
            "human_accuracy": round(human_cnt / total_judgments, 6) if total_judgments > 0 else 0.0,
            "ft_turing_fooling_rate": round(ft_cnt / total_judgments, 6) if total_judgments > 0 else 0.0,
            "scratch_turing_fooling_rate": round(scratch_cnt / total_judgments, 6) if total_judgments > 0 else 0.0,
            "unsure_rate": round(unsure_cnt / total_judgments, 6) if total_judgments > 0 else 0.0,
        },
        "conditional_on_decided": {
            "human_accuracy": round(human_cnt / decided, 6) if decided > 0 else 0.0,
            "ft_turing_fooling_rate": round(ft_cnt / decided, 6) if decided > 0 else 0.0,
            "scratch_turing_fooling_rate": round(scratch_cnt / decided, 6) if decided > 0 else 0.0,
        },
    }

    per_piece_summary: List[Dict] = []
    for item in ordered_trials:
        tid = str(item["trial"])
        acc = per_piece_acc[tid]
        n = int(acc["n"])
        piece_bws: Dict[str, Dict] = {}
        for sys_id in systems:
            b = int(acc["best"][sys_id])
            m = int(acc["middle"][sys_id])
            w = int(acc["worst"][sys_id])
            piece_bws[sys_id] = {
                "best_count": b,
                "middle_count": m,
                "worst_count": w,
                "bws_score": round((b - w) / n, 6) if n > 0 else 0.0,
            }
        piece_pairs: Dict[str, Dict] = {}
        for pair_name, _sys_a, _sys_b, _label in PAIR_SPECS:
            wa = int(acc["pair_wins"][pair_name])
            piece_pairs[pair_name] = {
                "wins_a": wa,
                "wins_b": n - wa,
                "win_rate_a": round(wa / n, 6) if n > 0 else 0.0,
                "sign_test_p_value": round(exact_binomial_sign_test_pvalue(wa, n), 8),
            }
        per_piece_summary.append(
            {
                "trial": tid,
                "index": acc["index"],
                "piece": acc["piece"],
                "seam_sec": acc["seam_sec"],
                "judgments": n,
                "bws": piece_bws,
                "pairwise": piece_pairs,
                "turing_counts": {
                    "human_ref": int(acc["turing"]["human_ref"]),
                    "ft_pop909_t18_aug6": int(acc["turing"]["ft_pop909_t18_aug6"]),
                    "scratch_t18_aug6": int(acc["turing"]["scratch_t18_aug6"]),
                    "unsure": int(acc["turing"]["unsure"]),
                },
            }
        )

    return {
        "build": build,
        "protocol": protocol,
        "files_scanned": len(files),
        "num_listeners": num_listeners,
        "num_trials": num_trials,
        "total_judgments": total_judgments,
        "listeners": listeners,
        "bws": bws_summary,
        "pairwise": pairwise_summary,
        "turing": turing_summary,
        "per_piece": per_piece_summary,
        "duplicates": duplicates,
        "issues": issues,
    }


def analyze_submissions(
    *,
    submissions_dir: Path,
    key_path: Path,
    expected_build: Optional[str] = None,
    exclude_patterns: Sequence[str] = (),
) -> Dict:
    """Load, validate, deduplicate, and compute statistics according to the key's protocol."""
    key_doc, trial_map = _load_key(key_path)
    build = expected_build or str(key_doc.get("build") or "")
    protocol = str(key_doc.get("protocol") or PROTOCOL_LEGACY_BWS)
    if protocol not in {PROTOCOL_APPROVAL_BEST, PROTOCOL_LEGACY_BWS}:
        raise ValueError(f"Unsupported protocol in answer key: {protocol}")

    systems: List[str] = list(key_doc.get("systems") or list(SYSTEM_LABELS.keys()))
    ordered_trials: List[Dict] = sorted(key_doc["trials"], key=lambda row: int(row["index"]))

    files, deduped, duplicates, issues = _load_and_dedupe(
        submissions_dir=submissions_dir,
        expected_build=build,
        expected_protocol=protocol,
        trial_map=trial_map,
        exclude_patterns=exclude_patterns,
    )

    if protocol == PROTOCOL_APPROVAL_BEST:
        return _analyze_approval_best(
            build=build,
            protocol=protocol,
            systems=systems,
            ordered_trials=ordered_trials,
            trial_map=trial_map,
            files=files,
            deduped=deduped,
            duplicates=duplicates,
            issues=issues,
        )
    return _analyze_legacy_bws(
        build=build,
        protocol=protocol,
        systems=systems,
        ordered_trials=ordered_trials,
        trial_map=trial_map,
        files=files,
        deduped=deduped,
        duplicates=duplicates,
        issues=issues,
    )


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _fmt_ci(ci: Sequence[float]) -> str:
    return f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"


def _fmt_p(p_val: float) -> str:
    if p_val < 0.0001:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def _render_approval_best_markdown(summary: Dict) -> str:
    lines: List[str] = [
        "# v5 三轨匿名盲听汇总报告（多选认可 + 单选最佳）",
        "",
        f"- **构建号**：`{summary['build']}`",
        f"- **协议版本**：`{summary['protocol']}`",
        f"- **有效听者数**：{summary['num_listeners']} 人（去重丢弃 {len(summary['duplicates'])} 份，无效文件 {len(summary['issues'])} 份）",
        f"- **每份题数**：{summary['num_trials']} 题（有效总评判数 `N = {summary['total_judgments']}`）",
        "",
    ]

    if summary["total_judgments"] == 0:
        lines.append("> 当前暂无有效提交数据。")
        lines.append("")
        return "\n".join(lines)

    # 1. System Approval & Top-1 Best table
    ov = summary["approval_overview"]
    lines.extend(
        [
            "## 1. 各系统综合表现（认可率与最佳胜率）",
            "",
            f"- 「都不太行」占比：{ov['none_approval_count']}/{summary['total_judgments']}（{_fmt_pct(ov['none_approval_rate'])}）；平均每题认可段数：{ov['mean_approved_per_trial']:.2f}。",
            "",
            "| 系统 | 认可次数 / 总评判 | 认可率 (95% Wilson CI) | 最佳次数 / 总评判 | 最佳胜率 (95% Wilson CI) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    sys_sorted = sorted(
        summary["systems"].items(),
        key=lambda kv: (-kv[1]["best_rate"], -kv[1]["approval_rate"]),
    )
    for sys_id, stats in sys_sorted:
        lines.append(
            f"| `{sys_id}` ({stats['label']}) "
            f"| {stats['approval_count']} / {stats['total_judgments']} "
            f"| **{_fmt_pct(stats['approval_rate'])}** {_fmt_ci(stats['approval_ci95'])} "
            f"| {stats['best_count']} / {stats['total_judgments']} "
            f"| **{_fmt_pct(stats['best_rate'])}** {_fmt_ci(stats['best_ci95'])} |"
        )
    lines.append("")

    # 2. Listener-level exact sign tests
    app_tests = summary["listener_sign_tests"]["approval"]
    best_tests = summary["listener_sign_tests"]["best"]
    lines.extend(
        [
            "## 2. 听者级独立精确符号检验（Listener-Level Exact Sign Test）",
            "",
            "每名听者跨 4 题汇总为 **1 个独立观测**（比较两系统在该听者处的累计认可次数或累计最佳次数），彻底杜绝跨题伪重复；显著性采用双侧精确符号检验（`H0: p = 0.5`，去除平局听者）：",
            "",
            "| 对比组合 (A vs B) | 指标 | 听者级净胜/负/平 | 有效非平局听者 | 双侧精确 Sign Test p 值 | 汇总次数参考 (A vs B) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pair_name, _a, _b, _label in PAIR_SPECS:
        ap = app_tests[pair_name]
        sig_a = " *" if ap["listener_sign_test_p_value"] < 0.05 else ""
        lines.append(
            f"| **{ap['label']}** | 认可次数 (Approval) "
            f"| {ap['listener_wins_a']}W / {ap['listener_losses_a']}L / {ap['listener_ties']}T "
            f"| {ap['listener_decided']} "
            f"| `{_fmt_p(ap['listener_sign_test_p_value'])}`{sig_a} "
            f"| {ap['pooled_approvals_a']} vs {ap['pooled_approvals_b']} |"
        )
        bp = best_tests[pair_name]
        sig_b = " *" if bp["listener_sign_test_p_value"] < 0.05 else ""
        lines.append(
            f"| **{bp['label']}** | 最佳选择 (Best) "
            f"| {bp['listener_wins_a']}W / {bp['listener_losses_a']}L / {bp['listener_ties']}T "
            f"| {bp['listener_decided']} "
            f"| `{_fmt_p(bp['listener_sign_test_p_value'])}`{sig_b} "
            f"| {bp['pooled_best_a']} vs {bp['pooled_best_b']} |"
        )
    lines.append("")

    # 3. ft_pop909 vs human_ref summary
    fvh = summary["ft_vs_human"]
    lines.extend(
        [
            "## 3. 微调模型 vs 人类原曲逼近度（`ft_pop909` vs `human_ref`）",
            "",
            f"- **认可率差距（`ft_pop909 - human_ref`）**：`{fvh['approval_rate_gap'] * 100:+.1f}%`（`{_fmt_pct(fvh['ft_approval_rate'])}` vs `{_fmt_pct(fvh['human_approval_rate'])}`，听者级精确符号检验 `p = {_fmt_p(fvh['approval_listener_sign_test_p_value'])}`）",
            f"- **`ft_pop909` 赢得最佳的整体占比**：{fvh['ft_best_count']}/{summary['total_judgments']}（**{_fmt_pct(fvh['ft_best_rate_overall'])}**）",
            f"- **`ft_pop909` 在 `{ft_label}` 与人类原曲中赢得最佳的迷惑占比**：{fvh['ft_best_count']}/{fvh['ft_best_count'] + fvh['human_best_count']}（**{_fmt_pct(fvh['ft_best_fooling_share_vs_human'])}**，听者级精确符号检验 `p = {_fmt_p(fvh['best_listener_sign_test_p_value'])}`）",
            "",
        ]
    )

    # 4. Per-piece breakdown
    lines.extend(
        [
            "## 4. 分曲目明细（Per-Piece Breakdown）",
            "",
            "| 题号 | 曲目 | 评判数 | `human_ref` 认可 / 最佳 | `ft_pop909` 认可 / 最佳 | `scratch` 认可 / 最佳 | 都不太行 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in summary["per_piece"]:
        ps = row["systems"]
        hu = ps.get("human_ref", {})
        ft = ps.get("ft_pop909_t18_aug6", {})
        sc = ps.get("scratch_t18_aug6", {})
        lines.append(
            f"| `{row['trial']}` | `{row['piece']}` | {row['judgments']} "
            f"| {_fmt_pct(hu.get('approval_rate', 0.0))} / {_fmt_pct(hu.get('best_rate', 0.0))} "
            f"| {_fmt_pct(ft.get('approval_rate', 0.0))} / {_fmt_pct(ft.get('best_rate', 0.0))} "
            f"| {_fmt_pct(sc.get('approval_rate', 0.0))} / {_fmt_pct(sc.get('best_rate', 0.0))} "
            f"| {row['none_approval_count']} ({_fmt_pct(row['none_approval_rate'])}) |"
        )
    lines.append("")

    if summary["duplicates"]:
        lines.extend(["## 重复提交去重记录", ""])
        for dup in summary["duplicates"]:
            lines.append(
                f"- `{dup['dedupe_by']}={dup['key']}`：丢弃 `{dup['dropped_file']}`，保留 `{dup['kept_file']}`"
            )
        lines.append("")

    if summary["issues"]:
        lines.extend(["## 无效文件记录", ""])
        for item in summary["issues"]:
            lines.append(f"- `{item['file']}`：{item['problem']}")
        lines.append("")

    return "\n".join(lines)


ft_label = "ft_pop909"


def _render_legacy_bws_markdown(summary: Dict) -> str:
    lines: List[str] = [
        "# v5 三轨匿名盲听汇总报告（Best-Worst Scaling + 图灵测试）",
        "",
        f"- **构建号**：`{summary['build']}`",
        f"- **有效听者数**：{summary['num_listeners']} 人（去重丢弃 {len(summary['duplicates'])} 份，无效文件 {len(summary['issues'])} 份）",
        f"- **每份题数**：{summary['num_trials']} 题（有效总评判数 `N = {summary['total_judgments']}`）",
        "",
    ]

    if summary["total_judgments"] == 0:
        lines.append("> 当前暂无有效提交数据。")
        lines.append("")
        return "\n".join(lines)

    lines.extend(
        [
            "## 1. Best-Worst Scaling (BWS) 综合评分",
            "",
            "`BWS Score = (Best - Worst) / N ∈ [-1, +1]`，越高越好。",
            "",
            "| 系统 | BWS Score | Best 次数 (%) | Middle 次数 (%) | Worst 次数 (%) | 平均名次 (1=最佳) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    bws_sorted = sorted(
        summary["bws"].items(),
        key=lambda kv: (-kv[1]["bws_score"], kv[1]["mean_rank"]),
    )
    for sys_id, stats in bws_sorted:
        lines.append(
            f"| `{sys_id}` ({stats['label']}) "
            f"| **{stats['bws_score']:+.3f}** "
            f"| {stats['best_count']} ({_fmt_pct(stats['best_rate'])}) "
            f"| {stats['middle_count']} ({_fmt_pct(stats['middle_rate'])}) "
            f"| {stats['worst_count']} ({_fmt_pct(stats['worst_rate'])}) "
            f"| {stats['mean_rank']:.2f} |"
        )
    lines.append("")

    lines.extend(
        [
            "## 2. 隐含两两胜率与听者级独立符号检验",
            "",
            "每题由 `Best > Middle > Worst` 唯一诱导全序排名（零平局）；为避免同一听者跨题重复投票造成伪重复，正式显著性以**听者级净胜（每名听者 1 个独立观测）精确双侧符号检验**为准，同时给出汇总评判胜率作描述性参考：",
            "",
            "| 对比组合 (A vs B) | 汇总评判 A 胜 / 总评判（描述性） | 汇总 A 胜率 | 听者级净胜/负/平 | 听者级独立 Sign Test p 值 |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for pair_name, _a, _b, _label in PAIR_SPECS:
        p = summary["pairwise"][pair_name]
        sig = " *" if p["listener_sign_test_p_value"] < 0.05 else ""
        lines.append(
            f"| **{p['label']}** "
            f"| {p['wins_a']} / {p['total']} "
            f"| **{_fmt_pct(p['win_rate_a'])}** "
            f"| {p['listener_wins_a']}W / {p['listener_losses_a']}L / {p['listener_ties']}T "
            f"| `{_fmt_p(p['listener_sign_test_p_value'])}`{sig} |"
        )
    lines.append("")

    turing = summary["turing"]
    tc = turing["counts"]
    tr = turing["rates"]
    tcond = turing["conditional_on_decided"]
    lines.extend(
        [
            "## 3. 图灵判断（辨识率与迷惑率）",
            "",
            "| 听者猜测为「最像人类原曲」的选项 | 次数 | 占全部评判 (%) | 占非「听不出」评判 (%) |",
            "| :--- | :---: | :---: | :---: |",
            f"| `human_ref`（人类原曲辨识率 / Human Accuracy） | {tc['human_ref']} | **{_fmt_pct(tr['human_accuracy'])}** | {_fmt_pct(tcond['human_accuracy'])} |",
            f"| `ft_pop909_t18_aug6`（**微调模型图灵迷惑率 / FT Fooling Rate**） | {tc['ft_pop909_t18_aug6']} | **{_fmt_pct(tr['ft_turing_fooling_rate'])}** | {_fmt_pct(tcond['ft_turing_fooling_rate'])} |",
            f"| `scratch_t18_aug6`（从零模型图灵迷惑率） | {tc['scratch_t18_aug6']} | {_fmt_pct(tr['scratch_turing_fooling_rate'])} | {_fmt_pct(tcond['scratch_turing_fooling_rate'])} |",
            f"| `听不出`（Unsure） | {tc['unsure']} | {_fmt_pct(tr['unsure_rate'])} | — |",
            "",
        ]
    )

    lines.extend(
        [
            "## 4. 分曲目明细（Per-Piece Breakdown）",
            "",
            "| 题号 | 曲目 | 评判数 | BWS (`ft_pop909`) | BWS (`scratch`) | BWS (`human_ref`) | `ft_pop909 > scratch` | 图灵选择 (原曲 / FT / Scratch / 听不出) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in summary["per_piece"]:
        pb = row["bws"]
        ft_bws = pb.get("ft_pop909_t18_aug6", {}).get("bws_score", 0.0)
        sc_bws = pb.get("scratch_t18_aug6", {}).get("bws_score", 0.0)
        hu_bws = pb.get("human_ref", {}).get("bws_score", 0.0)
        ft_vs_sc = row["pairwise"]["ft_pop909_vs_scratch"]
        pt = row["turing_counts"]
        lines.append(
            f"| `{row['trial']}` | `{row['piece']}` | {row['judgments']} "
            f"| {ft_bws:+.3f} | {sc_bws:+.3f} | {hu_bws:+.3f} "
            f"| {ft_vs_sc['wins_a']}/{row['judgments']} ({_fmt_pct(ft_vs_sc['win_rate_a'])}) "
            f"| {pt['human_ref']} / {pt['ft_pop909_t18_aug6']} / {pt['scratch_t18_aug6']} / {pt['unsure']} |"
        )
    lines.append("")

    if summary["duplicates"]:
        lines.extend(["## 重复提交去重记录", ""])
        for dup in summary["duplicates"]:
            lines.append(
                f"- `{dup['dedupe_by']}={dup['key']}`：丢弃 `{dup['dropped_file']}`，保留 `{dup['kept_file']}`"
            )
        lines.append("")

    if summary["issues"]:
        lines.extend(["## 无效文件记录", ""])
        for item in summary["issues"]:
            lines.append(f"- `{item['file']}`：{item['problem']}")
        lines.append("")

    return "\n".join(lines)


def render_summary_markdown(summary: Dict) -> str:
    """Render a clean Markdown report from the summary dict."""
    if summary.get("protocol") == PROTOCOL_APPROVAL_BEST:
        return _render_approval_best_markdown(summary)
    return _render_legacy_bws_markdown(summary)


def write_outputs(summary: Dict, out_target: Path) -> Tuple[Path, Path]:
    """Write ``summary.json`` and ``summary.md`` to ``out_target`` (directory or file path)."""
    md_text = render_summary_markdown(summary)
    json_text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"

    if out_target.suffix.lower() in {".md", ".json"}:
        out_dir = out_target.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "summary.json"
        md_path = out_dir / "summary.md"
        json_path.write_text(json_text, encoding="utf-8")
        md_path.write_text(md_text, encoding="utf-8")
        if out_target.suffix.lower() == ".md" and out_target.resolve() != md_path.resolve():
            out_target.write_text(md_text, encoding="utf-8")
            md_path = out_target
        elif out_target.suffix.lower() == ".json" and out_target.resolve() != json_path.resolve():
            out_target.write_text(json_text, encoding="utf-8")
            json_path = out_target
    else:
        out_dir = out_target
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "summary.json"
        md_path = out_dir / "summary.md"
        json_path.write_text(json_text, encoding="utf-8")
        md_path.write_text(md_text, encoding="utf-8")

    return json_path, md_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze v5 3-track blind listening submissions (approval+best and legacy BWS)."
    )
    parser.add_argument(
        "--submissions",
        type=Path,
        required=True,
        help="Directory containing submitted/exported JSON files (searched recursively).",
    )
    parser.add_argument(
        "--key",
        type=Path,
        default=Path("secret/v5_bws_answer_key.json"),
        help="Path to the private answer key JSON.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory (or .md/.json path) for summary.json and summary.md.",
    )
    parser.add_argument(
        "--build",
        type=str,
        default=None,
        help="Expected build ID (defaults to the build ID in --key).",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Filename glob pattern to exclude (repeatable).",
    )
    args = parser.parse_args(argv)

    summary = analyze_submissions(
        submissions_dir=args.submissions,
        key_path=args.key,
        expected_build=args.build,
        exclude_patterns=args.exclude,
    )
    json_path, md_path = write_outputs(summary, args.out)
    print(
        f"[ok] Analyzed {summary['num_listeners']} valid listeners "
        f"({summary['protocol']}, {summary['total_judgments']} judgments, "
        f"{len(summary['duplicates'])} dupes, {len(summary['issues'])} invalid) -> {json_path}, {md_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
