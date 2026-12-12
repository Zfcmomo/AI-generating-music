"""Tests for Plan A 3-Track BWS + Turing blind listening site builder and collector."""

from __future__ import annotations

import json
import math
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


def _write_silent_wav(path: Path, *, sample_rate: int = 22050, duration_sec: float = 0.2, marker_byte: int = 0) -> None:
    n_frames = int(sample_rate * duration_sec)
    # Minimal 16-bit mono PCM; embed distinct low-amplitude sample byte per track to verify copy fidelity.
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


def test_build_site_zero_leak_and_structure(tmp_path: Path):
    audit_dir = _make_fake_audit_dir(tmp_path)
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

    # Explicitly verify every required forbidden token from specification
    for token in ("scratch", "ft_pop909", "human_ref", "pop909", "maestro", "节奏骨架"):
        for pub_file in out_dir.rglob("*"):
            assert token not in pub_file.name.lower()
            if pub_file.is_file():
                assert token.encode("utf-8") not in pub_file.read_bytes().lower(), (
                    f"Forbidden token '{token}' leaked in {pub_file}"
                )

    # Check HTML UI requirements
    html_text = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "#fcfbf9" in html_text
    assert "AI 钢琴续写匿名盲听测评（v5 三轨对比）" in html_text
    assert "从接缝处听" in html_text
    assert 'id="listener"' in html_text
    assert 'id="submit-results"' in html_text
    assert 'id="export-json"' in html_text
    assert "v5-bws-" in html_text
    assert "20261212" not in html_text  # Build ID must NEVER expose the shuffle seed!
    assert html_text.count("<audio ") == 12

    # Check submission.js enforces BWS schema & OBS-only transport
    sub_js = (out_dir / "submission.js").read_text(encoding="utf-8")
    assert "row.best !== row.worst" in sub_js
    assert "VALID_TURING.includes(row.human_guess)" in sub_js
    assert "mode === 'api'" not in sub_js

    # Check public trials.json has no answer key or raw seed
    trials_doc = json.loads((out_dir / "trials.json").read_text(encoding="utf-8"))
    assert trials_doc["build"].startswith("v5-bws-")
    assert "20261212" not in trials_doc["build"]
    assert len(trials_doc["trials"]) == 4
    assert "seed" not in trials_doc
    for t in trials_doc["trials"]:
        assert "slot_to_system" not in t
        assert set(t["clips"].keys()) == {"X", "Y", "Z"}

    # Check private answer key is complete, bijective, and deterministic
    key_doc = json.loads(key_out.read_text(encoding="utf-8"))
    assert key_doc["build"] == trials_doc["build"]
    assert key_doc["seed"] == 20261212
    assert len(key_doc["trials"]) == 4
    for t in key_doc["trials"]:
        assert set(t["slot_to_system"].keys()) == {"X", "Y", "Z"}
        assert set(t["slot_to_system"].values()) == {
            "scratch_t18_aug6",
            "ft_pop909_t18_aug6",
            "human_ref",
        }
        # Verify audio PCM frames match source prefix while salted file bytes differ (prevents hash matching)
        for slot, src_name in t["source_files"].items():
            dst_wav = out_dir / "clips" / f"{t['trial']}_{slot}.wav"
            src_wav = audit_dir / src_name
            assert dst_wav.read_bytes() != src_wav.read_bytes()
            with wave.open(str(src_wav), "rb") as sf, wave.open(str(dst_wav), "rb") as df:
                src_pcm = sf.readframes(sf.getnframes())
                dst_pcm = df.readframes(df.getnframes())
                assert dst_pcm.startswith(src_pcm)
                extra = dst_pcm[len(src_pcm):]
                assert len(extra) >= 2 and set(extra) == {0}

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


def _submission_from_system_rankings(
    key_doc: dict,
    *,
    listener: str,
    sid: str | None,
    submitted_at: str,
    per_trial_choices: list[tuple[str, str, str]],
    build: str | None = None,
) -> dict:
    """Build a submission payload by specifying (best_sys, worst_sys, human_guess_sys_or_q) per trial."""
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
        "build": build if build is not None else key_doc["build"],
        "listener": listener,
        "exported_at": submitted_at,
        "trials": rows,
    }
    if sid is not None:
        payload["submission_id"] = sid
        payload["submitted_at"] = submitted_at
    return payload


def test_exact_binomial_sign_test():
    assert collector.exact_binomial_sign_test_pvalue(6, 12) == pytest.approx(1.0)
    assert collector.exact_binomial_sign_test_pvalue(4, 4) == pytest.approx(2 / 16)
    assert collector.exact_binomial_sign_test_pvalue(0, 4) == pytest.approx(2 / 16)
    # k=10, n=12 -> tail = (C(12,0)+C(12,1)+C(12,2)) = 1 + 12 + 66 = 79; 2*79/4096 = 158/4096
    assert collector.exact_binomial_sign_test_pvalue(10, 12) == pytest.approx(158 / 4096)
    assert collector.exact_binomial_sign_test_pvalue(2, 12) == pytest.approx(158 / 4096)
    assert collector.exact_binomial_sign_test_pvalue(0, 0) == pytest.approx(1.0)


def test_collect_bws_metrics_dedupe_and_validation(tmp_path: Path):
    audit_dir = _make_fake_audit_dir(tmp_path)
    out_site = tmp_path / "site"
    key_path = tmp_path / "secret" / "key.json"
    key_doc = builder.build_site(
        audit_dir=audit_dir,
        out_dir=out_site,
        key_out=key_path,
        seed=20261212,
    )

    H = "human_ref"
    F = "ft_pop909_t18_aug6"
    S = "scratch_t18_aug6"

    # 3 valid unique listeners -> 3 * 4 = 12 total judgments:
    # Listener 1 (dup submitted earlier + updated later -> keep updated!):
    #   All 4 trials: Best=H, Middle=F, Worst=S; Turing: [H, F, H, ?]
    l1_old = _submission_from_system_rankings(
        key_doc,
        listener="L1",
        sid="sid-001",
        submitted_at="2026-12-12T10:00:00Z",
        per_trial_choices=[(S, H, S)] * 4,  # Old version should be discarded!
    )
    l1_new = _submission_from_system_rankings(
        key_doc,
        listener="L1",
        sid="sid-001",
        submitted_at="2026-12-12T10:05:00Z",
        per_trial_choices=[
            (H, S, H),
            (H, S, F),
            (H, S, H),
            (H, S, "?"),
        ],
    )
    # Listener 2:
    #   t01: Best=F, Middle=H, Worst=S; Turing=F
    #   t02: Best=F, Middle=H, Worst=S; Turing=F
    #   t03: Best=H, Middle=F, Worst=S; Turing=H
    #   t04: Best=F, Middle=S, Worst=H; Turing=F
    l2 = _submission_from_system_rankings(
        key_doc,
        listener="L2",
        sid="sid-002",
        submitted_at="2026-12-12T10:10:00Z",
        per_trial_choices=[
            (F, S, F),
            (F, S, F),
            (H, S, H),
            (F, H, F),
        ],
    )
    # Listener 3 (local export without submission_id):
    #   t01: Best=H, Middle=F, Worst=S; Turing=H
    #   t02: Best=F, Middle=S, Worst=H; Turing=F
    #   t03: Best=S, Middle=F, Worst=H; Turing=S
    #   t04: Best=H, Middle=S, Worst=F; Turing=?
    l3 = _submission_from_system_rankings(
        key_doc,
        listener="L3",
        sid=None,
        submitted_at="2026-12-12T10:15:00Z",
        per_trial_choices=[
            (H, S, H),
            (F, H, F),
            (S, H, S),
            (H, F, "?"),
        ],
    )

    # Invalid submissions that must be logged in issues and excluded:
    bad_same_best_worst = _submission_from_system_rankings(
        key_doc,
        listener="BadSame",
        sid="sid-bad-1",
        submitted_at="2026-12-12T10:20:00Z",
        per_trial_choices=[(H, H, H), (H, S, H), (H, S, H), (H, S, H)],
    )
    bad_wrong_build = _submission_from_system_rankings(
        key_doc,
        listener="BadBuild",
        sid="sid-bad-2",
        submitted_at="2026-12-12T10:21:00Z",
        per_trial_choices=[(H, S, H)] * 4,
        build="wrong-build",
    )

    sub_dir = tmp_path / "submissions"
    sub_dir.mkdir()
    (sub_dir / "01_l1_old.json").write_text(json.dumps(l1_old), encoding="utf-8")
    (sub_dir / "02_l1_new.json").write_text(json.dumps(l1_new), encoding="utf-8")
    (sub_dir / "03_l2.json").write_text(json.dumps(l2), encoding="utf-8")
    (sub_dir / "04_l3.json").write_text(json.dumps(l3), encoding="utf-8")
    (sub_dir / "05_bad_same.json").write_text(json.dumps(bad_same_best_worst), encoding="utf-8")
    (sub_dir / "06_bad_build.json").write_text(json.dumps(bad_wrong_build), encoding="utf-8")
    (sub_dir / "07_corrupt.json").write_text("{not valid json", encoding="utf-8")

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

    # Counts & dedupe
    assert summary["num_listeners"] == 3
    assert summary["total_judgments"] == 12
    assert summary["listeners"] == ["L1", "L2", "L3"]
    assert len(summary["duplicates"]) == 1
    assert summary["duplicates"][0]["key"] == "sid-001"
    assert len(summary["issues"]) == 3

    # Exact Best / Middle / Worst counts across 12 judgments:
    # H: Best=7 (L1x4, L2:t03, L3:t01,t04), Middle=2 (L2:t01,t02), Worst=3 (L2:t04, L3:t02,t03) -> BWS=(7-3)/12 = +1/3
    # F: Best=4 (L2:t01,t02,t04, L3:t02), Middle=7 (L1x4, L2:t03, L3:t01,t03), Worst=1 (L3:t04) -> BWS=(4-1)/12 = +3/12 = +0.25
    # S: Best=1 (L3:t03), Middle=3 (L2:t04, L3:t02,t04), Worst=8 (L1x4, L2:t01,t02,t03, L3:t01) -> BWS=(1-8)/12 = -7/12
    assert summary["bws"][H]["best_count"] == 7
    assert summary["bws"][H]["middle_count"] == 2
    assert summary["bws"][H]["worst_count"] == 3
    assert summary["bws"][H]["bws_score"] == pytest.approx(4 / 12, abs=1e-6)

    assert summary["bws"][F]["best_count"] == 4
    assert summary["bws"][F]["middle_count"] == 7
    assert summary["bws"][F]["worst_count"] == 1
    assert summary["bws"][F]["bws_score"] == pytest.approx(3 / 12, abs=1e-6)

    assert summary["bws"][S]["best_count"] == 1
    assert summary["bws"][S]["middle_count"] == 3
    assert summary["bws"][S]["worst_count"] == 8
    assert summary["bws"][S]["bws_score"] == pytest.approx(-7 / 12, abs=1e-6)

    # Sum of BWS scores across all 3 tracks is always exactly 0
    assert sum(v["bws_score"] for v in summary["bws"].values()) == pytest.approx(0.0, abs=1e-5)

    # Exact implied pairwise wins out of 12:
    # F vs S: F beats S in L1(4), L2(4), L3(t01,t02) = 10/12; loses in L3(t03: S>F>H, t04: H>S>F) = 2/12
    #   exact p = 2*(1+12+66)/4096 = 158/4096
    p_fs = summary["pairwise"]["ft_pop909_vs_scratch"]
    assert p_fs["wins_a"] == 10
    assert p_fs["wins_b"] == 2
    assert p_fs["win_rate_a"] == pytest.approx(10 / 12, abs=1e-6)
    assert p_fs["sign_test_p_value"] == pytest.approx(158 / 4096, abs=1e-7)

    # F vs H: F beats H in L2(t01,t02,t04), L3(t02,t03: S>F>H) = 5/12; H beats F in 7/12
    #   exact p = 2 * sum_{i=0}^5 C(12,i) / 4096 = 2 * (1+12+66+220+495+792)/4096 = 3172/4096
    p_fh = summary["pairwise"]["ft_pop909_vs_human_ref"]
    assert p_fh["wins_a"] == 5
    assert p_fh["wins_b"] == 7
    assert p_fh["win_rate_a"] == pytest.approx(5 / 12, abs=1e-6)
    expected_p_fh = 2 * sum(math.comb(12, i) for i in range(6)) / (2 ** 12)
    assert p_fh["sign_test_p_value"] == pytest.approx(expected_p_fh, abs=1e-7)

    # H vs S: H beats S in L1(4), L2(t01,t02,t03), L3(t01,t04) = 9/12; S beats H in L2(t04), L3(t02,t03) = 3/12
    p_hs = summary["pairwise"]["human_ref_vs_scratch"]
    assert p_hs["wins_a"] == 9
    assert p_hs["wins_b"] == 3
    expected_p_hs = 2 * sum(math.comb(12, i) for i in range(4)) / (2 ** 12)
    assert p_hs["sign_test_p_value"] == pytest.approx(expected_p_hs, abs=1e-7)

    # Exact Turing counts across 12 judgments:
    # H: L1(t01,t03), L2(t03), L3(t01) -> 4
    # F: L1(t02), L2(t01,t02,t04), L3(t02) -> 5 (FT Turing Fooling Rate = 5/12)
    # S: L3(t03) -> 1
    # unsure: L1(t04), L3(t04) -> 2
    tc = summary["turing"]["counts"]
    tr = summary["turing"]["rates"]
    assert tc == {H: 4, F: 5, S: 1, "unsure": 2}
    assert tr["human_accuracy"] == pytest.approx(4 / 12, abs=1e-6)
    assert tr["ft_turing_fooling_rate"] == pytest.approx(5 / 12, abs=1e-6)
    assert tr["scratch_turing_fooling_rate"] == pytest.approx(1 / 12, abs=1e-6)
    assert tr["unsure_rate"] == pytest.approx(2 / 12, abs=1e-6)
    assert summary["turing"]["conditional_on_decided"]["ft_turing_fooling_rate"] == pytest.approx(
        5 / 10, abs=1e-6
    )

    # Per-piece breakdown checks
    assert len(summary["per_piece"]) == 4
    t01 = summary["per_piece"][0]
    assert t01["trial"] == "t01"
    assert t01["piece"] == "ff4-fight1"
    assert t01["judgments"] == 3
    assert t01["pairwise"]["ft_pop909_vs_scratch"]["wins_a"] == 3

    # Markdown report contains key sections and metrics
    assert "Best-Worst Scaling (BWS)" in md_text
    assert "ft_pop909 vs scratch" in md_text
    assert "图灵判断" in md_text
    assert "ff4-fight1" in md_text
    assert "waltz_de_choco" in md_text
