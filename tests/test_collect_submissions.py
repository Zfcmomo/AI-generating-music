"""汇总脚本的回归测试：坏文件、重复提交、标签被改坏，都必须被正确处理。

对应审计提的第 2、3 条：
- 页面写的是 ``exported_at``，脚本不能只看 ``submitted_at``；
- 不能盲信上传文件里的 ``picked_label``，要按 ``choice`` + 标签重算；
- 一个坏文件不能让整批汇总失败。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = "5971fd4f23"
SECTIONS = ["自由续写 vs 节奏骨架", "从零+骨架 vs 预训练+骨架"]


def _row(index: int, choice: str, picked: str | None = None) -> dict:
    a_label = "节奏骨架" if index % 2 == 0 else "自由续写"
    b_label = "自由续写" if a_label == "节奏骨架" else "节奏骨架"
    if picked is None:
        picked = {"a": a_label, "b": b_label, "?": "听不出"}[choice]
    return {
        "trial": f"s{1 if index <= 6 else 2}{index if index <= 6 else index - 6}",
        "piece": f"piece{index}",
        "section": SECTIONS[0] if index <= 6 else SECTIONS[1],
        "choice": choice,
        "picked_label": picked,
        "a_label": a_label,
        "b_label": b_label,
        "a_side": "left",
        "b_side": "right",
        "answered_at": "2026-11-17T12:00:00Z",
    }


def _blob(listener: str, *, submitted: str, sid: str | None = None, choices=None, build=BUILD) -> dict:
    choices = choices or ["a", "b", "?", "a", "b", "a", "b", "a", "?", "b", "a", "b"]
    payload = {
        "page": "ab_neutral",
        "build": build,
        "listener": listener,
        "trials": [_row(i, c) for i, c in enumerate(choices, start=1)],
    }
    if sid:
        payload["submission_id"] = sid
        payload["submitted_at"] = submitted
    else:
        payload["exported_at"] = submitted  # 旧导出只有 exported_at
    return payload


def _run(tmp_path: Path, files: list[dict | str], extra_args: tuple[str, ...] = ()) -> tuple[int, dict, str]:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    for index, payload in enumerate(files):
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        (inbox / f"f{index}.json").write_text(text, encoding="utf-8")
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/collect_submissions.py"),
         "--input", str(inbox), "--out", str(out), "--trials", "12", *extra_args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    aggregate = json.loads((out / "aggregate.json").read_text(encoding="utf-8"))
    summary = (out / "summary.md").read_text(encoding="utf-8")
    return proc.returncode, aggregate, summary


def test_collects_good_files_and_dedupes_by_submission_id(tmp_path):
    files = [
        _blob("同学A", submitted="2026-11-17T12:00:00Z", sid="s-1"),
        # 同一个 submission_id 再交一次（更新的时间）→ 只算一次
        _blob("同学A", submitted="2026-11-17T12:30:00Z", sid="s-1"),
        _blob("同学B", submitted="2026-11-17T12:10:00Z", sid="s-2"),
    ]
    code, aggregate, summary = _run(tmp_path, files)
    assert code == 0
    assert sorted(aggregate["listeners"]) == ["同学A", "同学B"]
    assert len(aggregate["duplicates"]) == 1
    section = aggregate["by_section"][SECTIONS[0]]
    assert section["总计"] == 12  # 2 位听者 × 6 题
    assert section["总计"] == sum(v for k, v in section.items() if k != "总计")
    assert "同学A" in summary


def test_exported_at_only_files_are_accepted(tmp_path):
    """旧导出只有 exported_at；不能因为缺 submitted_at 就判坏文件。"""
    code, aggregate, _ = _run(
        tmp_path,
        [
            _blob("老同学", submitted="2026-11-17T09:00:00Z"),  # 无 sid，只有 exported_at
            _blob("同学B", submitted="2026-11-17T12:10:00Z", sid="s-2"),
        ],
    )
    assert code == 0
    assert sorted(aggregate["listeners"]) == ["同学B", "老同学"]


def test_bad_files_are_reported_not_fatal(tmp_path):
    files = [
        _blob("同学A", submitted="2026-11-17T12:00:00Z", sid="s-1"),
        "{ not json",  # 坏 JSON
        _blob("同学C", submitted="2026-11-17T12:00:00Z", sid="s-3", build="deadbeef"),  # 构建号不符
    ]
    code, aggregate, _ = _run(tmp_path, files)
    assert code == 0
    assert sorted(aggregate["listeners"]) == ["同学A"]
    problems = " ".join(item["problem"] for item in aggregate["issues"])
    assert "无法解析 JSON" in problems
    assert "构建号不符" in problems


def test_picked_label_is_recomputed_from_choice(tmp_path):
    """上传文件里的 picked_label 被改坏，也必须按 choice 重算。"""
    tampered = _blob("同学A", submitted="2026-11-17T12:00:00Z", sid="s-1")
    for row in tampered["trials"]:
        row["picked_label"] = "预训练+骨架"  # 全部改成同一个假标签
    code, aggregate, _ = _run(tmp_path, [tampered])
    assert code == 0
    notes = " ".join(item["problem"] for item in aggregate["issues"])
    assert "picked_label" in notes or "重算" in notes
    section = aggregate["by_section"][SECTIONS[0]]
    assert "预训练+骨架" not in section


def test_duplicate_listener_names_are_flagged(tmp_path):
    files = [
        _blob("同学A", submitted="2026-11-17T12:00:00Z", sid="s-1"),
        _blob("同学A", submitted="2026-11-17T12:05:00Z", sid="s-2"),  # 不同 submission_id，同代号
    ]
    code, aggregate, _ = _run(tmp_path, files)
    assert code == 0
    assert len(aggregate["listeners"]) == 1  # 两个文件都算同学A
    notes = " ".join(item["problem"] for item in aggregate["issues"])
    assert "出现 2 份" in notes


def test_blank_listener_falls_back_to_short_id(tmp_path):
    """页面允许不填代号；汇总时不能把文件名（anon-<完整 uuid>）原样当听者代号。"""
    blob = _blob("", submitted="2026-11-17T12:00:00Z", sid="a2e710fe-7cda-4bdf-b525-9e6110e096c4")
    code, aggregate, summary = _run(tmp_path, [blob])
    assert code == 0
    assert aggregate["listeners"] == ["匿名-a2e710fe"]
    assert "匿名-a2e710fe" in summary


def test_exclude_drops_files(tmp_path):
    files = [
        _blob("同学A", submitted="2026-11-17T12:00:00Z", sid="s-1"),
        _blob("作者自测", submitted="2026-11-17T12:10:00Z", sid="s-2"),
    ]
    code, aggregate, _ = _run(tmp_path, files, extra_args=("--exclude", "f1.json"))
    assert code == 0
    assert aggregate["listeners"] == ["同学A"]


def test_non_dict_trial_entry_is_reported_not_fatal(tmp_path):
    """trials 里混进字符串/数字时，不能 AttributeError 中断整批。"""
    good = _blob("同学A", submitted="2026-11-17T12:00:00Z", sid="s-1")
    broken = _blob("同学B", submitted="2026-11-17T12:05:00Z", sid="s-2")
    broken["trials"][3] = "not a trial object"
    code, aggregate, _ = _run(tmp_path, [good, broken])
    assert code == 0
    assert aggregate["listeners"] == ["同学A"]
    problems = " ".join(item["problem"] for item in aggregate["issues"])
    assert "不是题目对象" in problems


def test_missing_single_label_is_rejected(tmp_path):
    """旧的 ``and`` 会让只缺一个标签的题混过去；必须任一标签缺失就拒绝。"""
    broken = _blob("同学A", submitted="2026-11-17T12:00:00Z", sid="s-1")
    broken["trials"][0]["a_label"] = ""
    broken["trials"][1]["b_label"] = ""
    code, aggregate, _ = _run(tmp_path, [broken])
    assert code == 0
    assert aggregate["listeners"] == []
    problems = " ".join(item["problem"] for item in aggregate["issues"])
    assert "缺方法标签" in problems
    assert "s11" in problems and "s12" in problems


def test_all_broken_json_files_do_not_crash(tmp_path):
    """全部 JSON 都解析失败时，不能对空列表取 most_common(1)[0][0]。"""
    code, aggregate, summary = _run(tmp_path, ["{ not json", "[1, 2, 3]"])
    assert code != 0
    assert aggregate["listeners"] == []
    problems = " ".join(item["problem"] for item in aggregate["issues"])
    assert "无法解析 JSON" in problems
    assert "没有可解析" in summary


def _trials_map(tmp_path: Path) -> Path:
    """按 reports/ab_v2/trials.json 的 schema 冻结真值（sections -> cards）。"""
    truth = [
        ("s1", "自由续写", "节奏骨架"),
        ("s2", "预训练+骨架", "从零+骨架"),
    ]
    sections = [
        {
            "key": key,
            "cards": [
                {
                    "index": index,
                    "name": f"piece{index}",
                    "a_label": a_label,
                    "b_label": b_label,
                }
                for index in range(1, 7)
            ],
        }
        for key, a_label, b_label in truth
    ]
    path = tmp_path / "trials.json"
    path.write_text(json.dumps({"sections": sections}, ensure_ascii=False), encoding="utf-8")
    return path


def test_trials_map_overrides_spoofed_uploaded_labels(tmp_path):
    """上传文件把标签全改了；--trials-map 必须按冻结表重算并记录差异。"""
    tampered = _blob("同学A", submitted="2026-11-17T12:00:00Z", sid="s-1")
    for row in tampered["trials"]:
        row["a_label"] = "预训练+骨架"
        row["b_label"] = "从零+骨架"
        row["picked_label"] = "预训练+骨架"
    mapping = _trials_map(tmp_path)
    code, aggregate, _ = _run(tmp_path, [tampered], extra_args=("--trials-map", str(mapping)))
    assert code == 0
    section = aggregate["by_section"][SECTIONS[0]]
    assert section["总计"] == 6
    assert section["自由续写"] == 3
    assert section["节奏骨架"] == 2
    assert section["听不出"] == 1
    assert "预训练+骨架" not in section
    problems = " ".join(item["problem"] for item in aggregate["issues"])
    assert "冻结表" in problems
