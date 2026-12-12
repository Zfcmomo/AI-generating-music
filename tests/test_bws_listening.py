"""Tests for v5 3-track anonymous blind listening site builder and submission collector."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_v5_bws_site as builder
import collect_bws_submissions as collector


SONGS = [
    (1, "ff4-fight1", 7.06),
    (2, "ff8-lfp", 8.0),
    (3, "FF3_Third_Phase_Final_(Piano)", 9.68),
    (4, "waltz_de_choco", 8.47),
]


def _write_silent_wav(
    path: Path,
    *,
    sample_rate: int = 22050,
    duration_sec: float = 0.2,
    marker_byte: int = 0,
) -> None:
    n_frames = int(sample_rate * duration_sec)
    sample = (marker_byte & 0x7F).to_bytes(2, "little", signed=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(sample * n_frames)


def _make_fake_audit_dir(tmp_path: Path) -> Path:
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for idx, song, seam_sec in SONGS:
        _write_silent_wav(audit_dir / f"{idx:02d}_{song}_A_scratch.wav", marker_byte=idx * 10 + 1)
        _write_silent_wav(audit_dir / f"{idx:02d}_{song}_B_ft_pop909.wav", marker_byte=idx * 10 + 2)
        _write_silent_wav(audit_dir / f"{idx:02d}_{song}_human_ref.wav", marker_byte=idx * 10 + 3)
        manifest.append(
            {
                "index": idx,
                "song": song,
                "selection": "test",
                "seed": 1337,
                "seam_sec": seam_sec,
            }
        )
    (audit_dir / "listening_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return audit_dir


def _make_fake_sandy_audition_dir(tmp_path: Path) -> Path:
    audition_dir = tmp_path / "sandy_seed1337"
    audition_dir.mkdir(parents=True, exist_ok=True)
    _write_silent_wav(audition_dir / "00_origin.wav", duration_sec=0.3, marker_byte=91)
    _write_silent_wav(audition_dir / "01_scratch.wav", duration_sec=0.3, marker_byte=92)
    _write_silent_wav(audition_dir / "02_ft_pop909.wav", duration_sec=0.3, marker_byte=93)
    # Decoy keynorm file that must NEVER be loaded or copied
    _write_silent_wav(audition_dir / "03_ft_keynorm.wav", duration_sec=0.3, marker_byte=127)
    (audition_dir / "metrics.json").write_text(
        json.dumps(
            {
                "piece": "sandy",
                "seed": 1337,
                "seam_sec": 9.0,
                "clip_sec": 22.0,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return audition_dir


def test_build_site_zero_leak_serial_cache_and_sandy_replace(tmp_path: Path):
    audit_dir = _make_fake_audit_dir(tmp_path)
    sandy_dir = _make_fake_sandy_audition_dir(tmp_path)
    out_dir = tmp_path / "pages_v5_bws"
    key_out = tmp_path / "secret" / "v5_bws_answer_key.json"
    cfg_path = tmp_path / "submission-config.json"
    cfg_path.write_text(
        json.dumps({"mode": "obs", "bucket_url": "https://example.obs.cn-north-4.myhuaweicloud.com/ab"}),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/build_v5_bws_site.py"),
            "--audit-dir",
            str(audit_dir),
            "--replace-piece",
            f"FF3_Third_Phase_Final_(Piano)={sandy_dir}",
            "--out",
            str(out_dir),
            "--key-out",
            str(key_out),
            "--config",
            str(cfg_path),
            "--seed",
            "20261212",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    # Required public files exist
    for rel in ("index.html", "trials.json", "build.json", "submission.js", "submission-config.json", ".nojekyll"):
        assert (out_dir / rel).is_file(), f"Missing {rel}"

    # Exactly 12 anonymous WAV files
    wavs = sorted(p.name for p in (out_dir / "clips").glob("*.wav"))
    expected_wavs = sorted(f"t{i:02d}_{slot}.wav" for i in range(1, 5) for slot in ("X", "Y", "Z"))
    assert wavs == expected_wavs

    # ZERO leakage across every public file (filenames, text, and binary)
    leaks = builder.scan_public_dir_for_leaks(out_dir)
    assert leaks == [], f"Unexpected leaks: {leaks}"

    for token in ("scratch", "ft_pop909", "human_ref", "keynorm", "pop909", "maestro", "节奏骨架"):
        for pub_file in out_dir.rglob("*"):
            assert token not in pub_file.name.lower()
            if pub_file.is_file():
                assert token.encode("utf-8") not in pub_file.read_bytes().lower(), (
                    f"Forbidden token '{token}' leaked in {pub_file}"
                )

    # Check HTML UI, serial Blob audio cache, and 2-question protocol
    html_text = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "#fcfbf9" in html_text
    assert "AI 钢琴续写匿名盲听测评（v5 三轨对比）" in html_text
    assert "从接缝处听" in html_text
    assert 'id="listener"' in html_text
    assert 'id="submit-results"' in html_text
    assert 'id="export-json"' in html_text
    assert "v5-eval-" in html_text
    assert "20261212" not in html_text  # Build ID must NEVER expose the shuffle seed
    assert "3-track-approval-best" in html_text

    # Requirement 1: strict preload="none", data-src instead of src on <audio>, serial AudioClipCache
    audio_tags = re.findall(r"<audio\b[^>]*>", html_text)
    assert len(audio_tags) == 12
    for tag in audio_tags:
        assert 'preload="none"' in tag
        assert 'data-src="clips/' in tag
        assert ' src="' not in tag
    assert "class AudioClipCache" in html_text
    assert "cache: 'force-cache'" in html_text
    assert "URL.createObjectURL(blob)" in html_text
    assert "音频缓存进度：" in html_text
    assert "待加载" in html_text
    assert "加载中…" in html_text
    assert "已就绪" in html_text
    assert "点击重试" in html_text

    # Requirement 3: new 2-question copy and no legacy worst/Turing UI
    assert "哪些片段听起来比较自然、不错？" in html_text
    assert "都不太行" in html_text
    assert "如果只能选一个，哪一段整体最好听 / 最自然？（单选）" in html_text
    assert "图灵判断" not in html_text
    assert "最生硬" not in html_text

    # Check submission.js enforces new approval+best schema & OBS-only transport
    sub_js = (out_dir / "submission.js").read_text(encoding="utf-8")
    assert "isGoodValid(row)" in sub_js
    assert "row.good_none" in sub_js
    assert "VALID_SLOTS.includes(row.best)" in sub_js
    assert "mode === 'api'" not in sub_js

    # Check public trials.json has 4 pieces with sandy at t03 and NO answer key/seed
    trials_doc = json.loads((out_dir / "trials.json").read_text(encoding="utf-8"))
    assert trials_doc["build"].startswith("v5-eval-")
    assert trials_doc["protocol"] == "3-track-approval-best"
    assert "20261212" not in trials_doc["build"]
    assert "seed" not in trials_doc
    assert [t["piece"] for t in trials_doc["trials"]] == [
        "ff4-fight1",
        "ff8-lfp",
        "sandy",
        "waltz_de_choco",
    ]
    assert trials_doc["trials"][2]["seam_sec"] == pytest.approx(9.0)
    for t in trials_doc["trials"]:
        assert "slot_to_system" not in t
        assert set(t["clips"].keys()) == {"X", "Y", "Z"}

    # Check private answer key is complete, bijective, excludes keynorm, and salted WAVs match source PCM
    key_doc = json.loads(key_out.read_text(encoding="utf-8"))
    assert key_doc["build"] == trials_doc["build"]
    assert key_doc["protocol"] == "3-track-approval-best"
    assert key_doc["seed"] == 20261212
    assert len(key_doc["trials"]) == 4

    for t in key_doc["trials"]:
        assert set(t["slot_to_system"].keys()) == {"X", "Y", "Z"}
        assert set(t["slot_to_system"].values()) == {
            "scratch_t18_aug6",
            "ft_pop909_t18_aug6",
            "human_ref",
        }
        src_dir = Path(t["source_dir"])
        for slot, src_name in t["source_files"].items():
            assert "keynorm" not in src_name.lower()
            dst_wav = out_dir / "clips" / f"{t['trial']}_{slot}.wav"
            src_wav = src_dir / src_name
            assert dst_wav.read_bytes() != src_wav.read_bytes()
            with wave.open(str(src_wav), "rb") as sf, wave.open(str(dst_wav), "rb") as df:
                src_pcm = sf.readframes(sf.getnframes())
                dst_pcm = df.readframes(df.getnframes())
                assert dst_pcm.startswith(src_pcm)
                extra = dst_pcm[len(src_pcm):]
                assert 2 <= len(extra) <= 32 and set(extra) == {0}

    # Unmatched replacement raises ValueError
    with pytest.raises(ValueError, match="Unmatched --replace-piece"):
        builder.build_site(
            audit_dir=audit_dir,
            out_dir=out_dir,
            key_out=key_out,
            config_path=cfg_path,
            replace_pieces={"nonexistent_song": sandy_dir},
            seed=20261212,
        )

    # Refuses writing private key outside a secret/ directory by default
    with pytest.raises(ValueError, match="outside a gitignored 'secret/'"):
        builder.build_site(
            audit_dir=audit_dir,
            out_dir=out_dir,
            key_out=tmp_path / "public_leak.json",
            config_path=cfg_path,
            seed=20261212,
        )

    # Deterministic rebuild with same seed produces identical slot_to_system mapping
    key_out2 = tmp_path / "secret" / "key2.json"
    out_dir2 = tmp_path / "pages_v5_bws_2"
    key_doc2 = builder.build_site(
        audit_dir=audit_dir,
        out_dir=out_dir2,
        key_out=key_out2,
        config_path=cfg_path,
        replace_pieces={"FF3_Third_Phase_Final_(Piano)": sandy_dir},
        seed=20261212,
    )
    assert [t["slot_to_system"] for t in key_doc2["trials"]] == [
        t["slot_to_system"] for t in key_doc["trials"]
    ]

    # Refuses writing private key inside public directory
    with pytest.raises(ValueError, match="Refusing to write private answer key"):
        builder.build_site(
            audit_dir=audit_dir,
            out_dir=out_dir,
            key_out=out_dir / "key.json",
            config_path=cfg_path,
            seed=20261212,
        )


def _approval_submission(
    key_doc: dict,
    *,
    listener: str,
    sid: str | None,
    submitted_at: str,
    per_trial_choices: list[tuple[list[str], bool, str]],
    build: str | None = None,
    protocol: str = "3-track-approval-best",
) -> dict:
    """Build an approval+best submission using system IDs: (good_sys_list, good_none, best_sys)."""
    rows = []
    for trial_key, (good_systems, good_none, best_sys) in zip(key_doc["trials"], per_trial_choices):
        sys_to_slot = trial_key["system_to_slot"]
        good_slots = sorted(
            [sys_to_slot[s] for s in good_systems],
            key=lambda sl: ("X", "Y", "Z").index(sl),
        )
        rows.append(
            {
                "trial": trial_key["trial"],
                "piece": trial_key["piece"],
                "good": good_slots,
                "good_none": good_none,
                "best": sys_to_slot[best_sys],
                "answered_at": submitted_at,
            }
        )
    payload = {
        "page": "v5_bws",
        "protocol": protocol,
        "build": build if build is not None else key_doc["build"],
        "listener": listener,
        "exported_at": submitted_at,
        "trials": rows,
    }
    if sid is not None:
        payload["submission_id"] = sid
        payload["submitted_at"] = submitted_at
    return payload


def _legacy_bws_submission(
    key_doc: dict,
    *,
    listener: str,
    sid: str | None,
    submitted_at: str,
    per_trial_choices: list[tuple[str, str, str]],
) -> dict:
    rows = []
    for trial_key, (best_sys, worst_sys, hg_sys) in zip(key_doc["trials"], per_trial_choices):
        sys_to_slot = trial_key["system_to_slot"]
        rows.append(
            {
                "trial": trial_key["trial"],
                "piece": trial_key["piece"],
                "best": sys_to_slot[best_sys],
                "worst": sys_to_slot[worst_sys],
                "human_guess": "?" if hg_sys == "?" else sys_to_slot[hg_sys],
                "answered_at": submitted_at,
            }
        )
    payload = {
        "page": "v5_bws",
        "protocol": "3-track-bws-turing",
        "build": key_doc["build"],
        "listener": listener,
        "exported_at": submitted_at,
        "trials": rows,
    }
    if sid is not None:
        payload["submission_id"] = sid
        payload["submitted_at"] = submitted_at
    return payload


def test_exact_binomial_sign_test_and_wilson_ci():
    assert collector.exact_binomial_sign_test_pvalue(6, 12) == pytest.approx(1.0)
    assert collector.exact_binomial_sign_test_pvalue(4, 4) == pytest.approx(2 / 16)
    assert collector.exact_binomial_sign_test_pvalue(0, 4) == pytest.approx(2 / 16)
    assert collector.exact_binomial_sign_test_pvalue(10, 12) == pytest.approx(158 / 4096)
    assert collector.exact_binomial_sign_test_pvalue(2, 12) == pytest.approx(158 / 4096)
    assert collector.exact_binomial_sign_test_pvalue(0, 0) == pytest.approx(1.0)

    lo, hi = collector.wilson_ci(0, 0)
    assert (lo, hi) == (0.0, 0.0)
    lo, hi = collector.wilson_ci(8, 16)
    assert lo < 0.5 < hi
    assert lo == pytest.approx(1.0 - hi, abs=1e-5)
    lo0, hi0 = collector.wilson_ci(0, 10)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.4
    lo1, hi1 = collector.wilson_ci(10, 10)
    assert hi1 == 1.0 and 0.6 < lo1 < 1.0


def test_collect_approval_best_metrics_sign_tests_and_validation(tmp_path: Path):
    audit_dir = _make_fake_audit_dir(tmp_path)
    sandy_dir = _make_fake_sandy_audition_dir(tmp_path)
    out_site = tmp_path / "site"
    key_path = tmp_path / "secret" / "key.json"
    key_doc = builder.build_site(
        audit_dir=audit_dir,
        out_dir=out_site,
        key_out=key_path,
        replace_pieces={"FF3_Third_Phase_Final_(Piano)": sandy_dir},
        seed=20261212,
    )

    H = "human_ref"
    F = "ft_pop909_t18_aug6"
    S = "scratch_t18_aug6"

    # 4 valid unique listeners -> 4 * 4 = 16 total judgments:
    # Listener 1 (dup older version dropped, newer kept):
    #   Approvals: H=4, F=3, S=0; Best: H=3, F=1, S=0 (F > S on both approval & best)
    l1_old = _approval_submission(
        key_doc,
        listener="L1",
        sid="sid-001",
        submitted_at="2026-12-12T10:00:00Z",
        per_trial_choices=[([S], False, S)] * 4,
    )
    l1_new = _approval_submission(
        key_doc,
        listener="L1",
        sid="sid-001",
        submitted_at="2026-12-12T10:05:00Z",
        per_trial_choices=[
            ([H, F], False, H),
            ([H, F], False, F),
            ([H, F], False, H),
            ([H], False, H),
        ],
    )
    # Listener 2:
    #   Approvals: H=3, F=4, S=1; Best: H=1, F=3, S=0 (F > S on both)
    l2 = _approval_submission(
        key_doc,
        listener="L2",
        sid="sid-002",
        submitted_at="2026-12-12T10:10:00Z",
        per_trial_choices=[
            ([H, F], False, F),
            ([F], False, F),
            ([H, F, S], False, H),
            ([H, F], False, F),
        ],
    )
    # Listener 3 (local export without sid; includes one "都不太行" trial):
    #   Approvals: H=2, F=2, S=0; Best: H=2, F=1, S=1 (F > S on approval; F == S tie on best)
    l3 = _approval_submission(
        key_doc,
        listener="L3",
        sid=None,
        submitted_at="2026-12-12T10:15:00Z",
        per_trial_choices=[
            ([H, F], False, H),
            ([F], False, F),
            ([], True, S),
            ([H], False, H),
        ],
    )
    # Listener 4:
    #   Approvals: H=3, F=3, S=1; Best: H=2, F=2, S=0 (F > S on both)
    l4 = _approval_submission(
        key_doc,
        listener="L4",
        sid="sid-004",
        submitted_at="2026-12-12T10:20:00Z",
        per_trial_choices=[
            ([H, F], False, H),
            ([H, F], False, F),
            ([F, S], False, F),
            ([H], False, H),
        ],
    )

    # Invalid submissions that must all be rejected into issues:
    bad_empty_good_not_none = _approval_submission(
        key_doc,
        listener="BadEmpty",
        sid="sid-bad-1",
        submitted_at="2026-12-12T10:25:00Z",
        per_trial_choices=[([], False, H), ([H], False, H), ([H], False, H), ([H], False, H)],
    )
    bad_contradictory_none = _approval_submission(
        key_doc,
        listener="BadNoneConflict",
        sid="sid-bad-2",
        submitted_at="2026-12-12T10:26:00Z",
        per_trial_choices=[([H], True, H), ([H], False, H), ([H], False, H), ([H], False, H)],
    )
    bad_dup_good = _approval_submission(
        key_doc,
        listener="BadDupGood",
        sid="sid-bad-3",
        submitted_at="2026-12-12T10:27:00Z",
        per_trial_choices=[([H], False, H)] * 4,
    )
    bad_dup_good["trials"][0]["good"] = ["X", "X"]
    bad_wrong_build = _approval_submission(
        key_doc,
        listener="BadBuild",
        sid="sid-bad-4",
        submitted_at="2026-12-12T10:28:00Z",
        per_trial_choices=[([H], False, H)] * 4,
        build="wrong-build",
    )
    bad_wrong_protocol = _approval_submission(
        key_doc,
        listener="BadProto",
        sid="sid-bad-5",
        submitted_at="2026-12-12T10:29:00Z",
        per_trial_choices=[([H], False, H)] * 4,
        protocol="3-track-bws-turing",
    )

    sub_dir = tmp_path / "submissions"
    sub_dir.mkdir()
    (sub_dir / "01_l1_old.json").write_text(json.dumps(l1_old), encoding="utf-8")
    (sub_dir / "02_l1_new.json").write_text(json.dumps(l1_new), encoding="utf-8")
    (sub_dir / "03_l2.json").write_text(json.dumps(l2), encoding="utf-8")
    (sub_dir / "04_l3.json").write_text(json.dumps(l3), encoding="utf-8")
    (sub_dir / "05_l4.json").write_text(json.dumps(l4), encoding="utf-8")
    (sub_dir / "06_bad_empty.json").write_text(json.dumps(bad_empty_good_not_none), encoding="utf-8")
    (sub_dir / "07_bad_conflict.json").write_text(json.dumps(bad_contradictory_none), encoding="utf-8")
    (sub_dir / "08_bad_dup.json").write_text(json.dumps(bad_dup_good), encoding="utf-8")
    (sub_dir / "09_bad_build.json").write_text(json.dumps(bad_wrong_build), encoding="utf-8")
    (sub_dir / "10_bad_proto.json").write_text(json.dumps(bad_wrong_protocol), encoding="utf-8")
    (sub_dir / "11_corrupt.json").write_text("{corrupt json", encoding="utf-8")

    out_dir = tmp_path / "analysis"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/collect_bws_submissions.py"),
            "--submissions",
            str(sub_dir),
            "--key",
            str(key_path),
            "--out",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    md_text = (out_dir / "summary.md").read_text(encoding="utf-8")

    assert summary["protocol"] == "3-track-approval-best"
    assert summary["num_listeners"] == 4
    assert summary["total_judgments"] == 16
    assert summary["listeners"] == ["L1", "L2", "L3", "L4"]
    assert len(summary["duplicates"]) == 1
    assert summary["duplicates"][0]["key"] == "sid-001"
    assert len(summary["issues"]) == 6

    # Exact approval counts across 16 judgments:
    # H: 4 + 3 + 2 + 3 = 12/16 = 0.75
    # F: 3 + 4 + 2 + 3 = 12/16 = 0.75
    # S: 0 + 1 + 0 + 1 = 2/16 = 0.125
    # Exact best counts across 16 judgments:
    # H: 3 + 1 + 2 + 2 = 8/16 = 0.50
    # F: 1 + 3 + 1 + 2 = 7/16 = 0.4375
    # S: 0 + 0 + 1 + 0 = 1/16 = 0.0625
    sys_s = summary["systems"]
    assert sys_s[H]["approval_count"] == 12
    assert sys_s[H]["approval_rate"] == pytest.approx(12 / 16)
    assert sys_s[H]["best_count"] == 8
    assert sys_s[H]["best_rate"] == pytest.approx(8 / 16)

    assert sys_s[F]["approval_count"] == 12
    assert sys_s[F]["approval_rate"] == pytest.approx(12 / 16)
    assert sys_s[F]["best_count"] == 7
    assert sys_s[F]["best_rate"] == pytest.approx(7 / 16)

    assert sys_s[S]["approval_count"] == 2
    assert sys_s[S]["approval_rate"] == pytest.approx(2 / 16)
    assert sys_s[S]["best_count"] == 1
    assert sys_s[S]["best_rate"] == pytest.approx(1 / 16)

    assert summary["approval_overview"]["none_approval_count"] == 1
    assert summary["approval_overview"]["none_approval_rate"] == pytest.approx(1 / 16)
    assert summary["approval_overview"]["mean_approved_per_trial"] == pytest.approx(26 / 16)

    # Listener-level exact sign tests (NO cross-trial pseudo-replication):
    # Approval ft vs scratch: L1(3>0), L2(4>1), L3(2>0), L4(3>1) -> 4W/0L/0T, p = 2/16 = 0.125
    app_fs = summary["listener_sign_tests"]["approval"]["ft_pop909_vs_scratch"]
    assert app_fs["listener_wins_a"] == 4
    assert app_fs["listener_losses_a"] == 0
    assert app_fs["listener_ties"] == 0
    assert app_fs["listener_sign_test_p_value"] == pytest.approx(2 / 16)

    # Best ft vs scratch: L1(1>0), L2(3>0), L3(1==1 tie), L4(2>0) -> 3W/0L/1T, p = 2/8 = 0.25
    best_fs = summary["listener_sign_tests"]["best"]["ft_pop909_vs_scratch"]
    assert best_fs["listener_wins_a"] == 3
    assert best_fs["listener_losses_a"] == 0
    assert best_fs["listener_ties"] == 1
    assert best_fs["listener_sign_test_p_value"] == pytest.approx(2 / 8)

    # ft vs human_ref summary
    fvh = summary["ft_vs_human"]
    assert fvh["approval_rate_gap"] == pytest.approx(0.0)
    assert fvh["ft_best_rate_overall"] == pytest.approx(7 / 16)
    assert fvh["ft_best_fooling_share_vs_human"] == pytest.approx(7 / 15, abs=1e-6)

    # Per-piece breakdown checks (including sandy at index 3)
    assert [r["piece"] for r in summary["per_piece"]] == [
        "ff4-fight1",
        "ff8-lfp",
        "sandy",
        "waltz_de_choco",
    ]
    t03 = summary["per_piece"][2]
    assert t03["trial"] == "t03"
    assert t03["piece"] == "sandy"
    assert t03["seam_sec"] == pytest.approx(9.0)
    assert t03["judgments"] == 4
    assert t03["none_approval_count"] == 1
    assert t03["systems"][F]["approval_count"] == 3
    assert t03["systems"][S]["approval_count"] == 2

    # Markdown report checks
    assert "多选认可 + 单选最佳" in md_text
    assert "听者级独立精确符号检验" in md_text
    assert "ft_pop909 vs scratch" in md_text
    assert "sandy" in md_text
    assert "waltz_de_choco" in md_text


def test_collect_legacy_bws_backward_compatibility(tmp_path: Path):
    audit_dir = _make_fake_audit_dir(tmp_path)
    out_site = tmp_path / "site_legacy"
    key_path = tmp_path / "secret" / "legacy_key.json"
    key_doc = builder.build_site(
        audit_dir=audit_dir,
        out_dir=out_site,
        key_out=key_path,
        seed=20261212,
    )
    key_doc["protocol"] = "3-track-bws-turing"
    key_path.write_text(json.dumps(key_doc, indent=2), encoding="utf-8")

    H = "human_ref"
    F = "ft_pop909_t18_aug6"
    S = "scratch_t18_aug6"

    sub_dir = tmp_path / "legacy_subs"
    sub_dir.mkdir()
    l1 = _legacy_bws_submission(
        key_doc,
        listener="Legacy1",
        sid="leg-1",
        submitted_at="2026-12-12T10:00:00Z",
        per_trial_choices=[(H, S, H), (F, S, F), (H, S, "?"), (F, S, F)],
    )
    (sub_dir / "l1.json").write_text(json.dumps(l1), encoding="utf-8")

    summary = collector.analyze_submissions(submissions_dir=sub_dir, key_path=key_path)
    assert summary["protocol"] == "3-track-bws-turing"
    assert summary["num_listeners"] == 1
    assert summary["bws"][S]["worst_count"] == 4
    assert summary["pairwise"]["ft_pop909_vs_scratch"]["wins_a"] == 4
    assert summary["turing"]["counts"][F] == 2
    md = collector.render_summary_markdown(summary)
    assert "Best-Worst Scaling (BWS)" in md
