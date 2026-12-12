"""`scripts/eval_multiseed.py` 的单元测试与端到端冒烟测试（零外部依赖，CPU 秒级通过）。"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch

from musicgen.config import Config, ModelConfig
from musicgen.dataset import ProcessedData
from musicgen.midi_io import Note, Piece, TempoChange, TimeSignature
from musicgen.model import TransformerLM
from musicgen.tokenizer import REMITokenizer

ROOT = Path(__file__).resolve().parents[1]


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_multiseed", ROOT / "scripts" / "eval_multiseed.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


em = _load_eval_module()


# ---------------------------------------------------------------------------
# 1. 精确双侧符号检验 / 配对置换检验 / Bootstrap 95% CI
# ---------------------------------------------------------------------------
def test_exact_sign_test_known_values():
    # 6W 0L 3T -> 2 * C(6,0) / 2^6 = 0.03125
    assert math.isclose(em.exact_sign_test_pvalue(6, 0), 0.03125, rel_tol=0.0, abs_tol=1e-12)
    cand = [2, 2, 2, 2, 2, 2, 1, 1, 1]
    base = [1, 1, 1, 1, 1, 1, 1, 1, 1]
    res = em.paired_sign_test(cand, base, higher_is_better=True)
    assert (res["wins"], res["losses"], res["ties"]) == (6, 0, 3)
    assert math.isclose(res["p_sign"], 0.03125, rel_tol=0.0, abs_tol=1e-12)

    # 4W 1L 4T -> 2 * (C(5,0) + C(5,1)) / 2^5 = 12 / 32 = 0.375
    assert math.isclose(em.exact_sign_test_pvalue(4, 1), 0.375, rel_tol=0.0, abs_tol=1e-12)
    cand2 = [2, 2, 2, 2, 0, 1, 1, 1, 1]
    base2 = [1, 1, 1, 1, 1, 1, 1, 1, 1]
    res2 = em.paired_sign_test(cand2, base2, higher_is_better=True)
    assert (res2["wins"], res2["losses"], res2["ties"]) == (4, 1, 4)
    assert math.isclose(res2["p_sign"], 0.375, rel_tol=0.0, abs_tol=1e-12)

    # lower is better：胜负反转，双侧 p 值不变
    res2_low = em.paired_sign_test(cand2, base2, higher_is_better=False)
    assert (res2_low["wins"], res2_low["losses"], res2_low["ties"]) == (1, 4, 4)
    assert math.isclose(res2_low["p_sign"], 0.375, rel_tol=0.0, abs_tol=1e-12)

    # 全平局 / 极小容差
    res_tie = em.paired_sign_test([1.0, 1.0 + 1e-11], [1.0, 1.0], tol=1e-9)
    assert (res_tie["wins"], res_tie["losses"], res_tie["ties"]) == (0, 0, 2)
    assert res_tie["p_sign"] == 1.0


def test_paired_permutation_exact_and_monte_carlo():
    # n=9 (<=13) -> 精确 2^9 = 512 枚举；9 个严格相等正差值 -> 2 / 512 = 0.00390625
    cand = [2.0] * 9
    base = [1.0] * 9
    exact = em.paired_permutation_test(cand, base, n_resamples=10_000, seed=1337)
    assert exact["method"] == "exact"
    assert exact["n_resamples"] == 512
    assert math.isclose(exact["mean_diff"], 1.0, abs_tol=1e-12)
    assert math.isclose(exact["p_perm"], 2.0 / 512.0, abs_tol=1e-12)

    # n=18 (>13) -> 蒙特卡洛 10,000 次，固定种子可完全复现
    rng = np.random.default_rng(7)
    base18 = rng.normal(10.0, 1.0, size=18)
    cand18_strong = base18 + 2.5
    mc1 = em.paired_permutation_test(cand18_strong, base18, n_resamples=10_000, seed=42)
    mc2 = em.paired_permutation_test(cand18_strong, base18, n_resamples=10_000, seed=42)
    assert mc1["method"] == "monte_carlo"
    assert mc1["n_resamples"] == 10_000
    assert mc1["p_perm"] == mc2["p_perm"]
    assert mc1["p_perm"] < 0.001

    # 对称零均值差值 -> 不显著
    diffs = [1.0, -1.0] * 9
    mc_null = em.paired_permutation_test(diffs, [0.0] * 18, n_resamples=10_000, seed=42)
    assert mc_null["p_perm"] > 0.5


def test_paired_bootstrap_ci_and_nan_handling():
    cand = [3.0, 4.0, 5.0, 6.0, 7.0, float("nan")]
    base = [1.0, 2.0, 2.0, 3.0, 4.0, 1.0]
    b1 = em.paired_bootstrap_ci(cand, base, n_boot=2000, seed=1337)
    b2 = em.paired_bootstrap_ci(cand, base, n_boot=2000, seed=1337)
    assert b1 == b2
    assert b1["n"] == 5
    assert b1["ci_low"] <= b1["mean_diff"] <= b1["ci_high"]
    assert b1["ci_low"] > 0.0
    assert b1["significant"] is True

    # 跨零差值 -> 不显著
    b_zero = em.paired_bootstrap_ci([2.0, 0.0, 2.0, 0.0, 2.0, 0.0], [1.0] * 6, n_boot=2000, seed=1337)
    assert b_zero["ci_low"] <= 0.0 <= b_zero["ci_high"]
    assert b_zero["significant"] is False


# ---------------------------------------------------------------------------
# 2. 原曲节奏延续性审计：合成曲目（规则循环 vs 稀疏前奏突然变密）
# ---------------------------------------------------------------------------
def _make_piece_from_bar_patterns(
    name: str,
    bar_patterns: List[List[int]],
    *,
    bpm: float = 120.0,
    pitch_base: int = 60,
    duration_steps: int = 1,
) -> Piece:
    ppq = 480
    step = ppq // 4
    us_per_beat = int(round(60_000_000.0 / bpm))
    notes: List[Note] = []
    scale = [0, 2, 4, 5, 7, 9, 11, 12]
    for bar_idx, positions in enumerate(bar_patterns):
        bar_start = bar_idx * 16 * step
        for k, pos in enumerate(positions):
            pitch = pitch_base + scale[(bar_idx + k) % len(scale)]
            notes.append(
                Note(
                    pitch=pitch,
                    start=bar_start + pos * step,
                    duration=duration_steps * step,
                    velocity=80,
                )
            )
    return Piece(
        notes=notes,
        ppq=ppq,
        tempos=[TempoChange(0, us_per_beat)],
        time_signatures=[TimeSignature(0, 4, 4)],
        name=name,
    )


def _build_processed_data(pieces_by_split: Dict[str, List[Piece]]) -> ProcessedData:
    tokenizer = REMITokenizer()
    pieces: Dict[str, Piece] = {}
    tokens: Dict[str, List[int]] = {}
    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for split_name, plist in pieces_by_split.items():
        for p in plist:
            pieces[p.name] = p
            tokens[p.name] = tokenizer.encode(p)
            splits.setdefault(split_name, []).append(p.name)
    return ProcessedData(
        pieces=pieces,
        tokens=tokens,
        vocab=tokenizer.vocab,
        tokenizer_config=tokenizer.config(),
        splits=splits,
        manifest={"synthetic": True},
    )


def test_continuity_audit_regular_loop_vs_sparse_intro_surge(tmp_path: Path):
    # 120 BPM, 4/4 -> 每小节 2 秒；prefix_seconds=8.0 -> 4 小节前奏；seconds=12.0 -> 6 小节续写
    # 曲目 A：严格 2 小节循环（每小节 8 个八分音符，偶数/奇数小节不同节奏但每 2 小节精确循环）
    pat_even = [0, 2, 4, 6, 8, 10, 12, 14]
    pat_odd = [0, 3, 4, 7, 8, 11, 12, 15]
    regular = _make_piece_from_bar_patterns(
        "regular_loop", [pat_even if i % 2 == 0 else pat_odd for i in range(12)], duration_steps=1
    )

    # 曲目 B：前 4 小节稀疏前奏（每小节仅 2 音），后 8 小节突然加密（每小节 16 音全十六分音符）
    sparse_bar = [0, 8]
    dense_bar = list(range(16))
    surge = _make_piece_from_bar_patterns(
        "sparse_intro_surge", [sparse_bar] * 4 + [dense_bar] * 8, duration_steps=1
    )

    data = _build_processed_data({"train": [regular], "test": [surge], "val": []})
    data_dir = tmp_path / "data"
    data.save(data_dir)
    out_dir = tmp_path / "audit_out"

    # 通过 CLI 独立模式验证（不需要 --models）
    rc = em.main(
        [
            "--audit-continuity",
            "--data",
            str(data_dir),
            "--out",
            str(out_dir),
            "--prefix-seconds",
            "8.0",
            "--seconds",
            "12.0",
            "--prompt-tokens",
            "400",
        ]
    )
    assert rc == 0
    json_path = out_dir / "continuity_audit.json"
    md_path = out_dir / "continuity_audit.md"
    assert json_path.exists()
    assert md_path.exists()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    by_name = {p["name"]: p for p in report["pieces"]}

    reg = by_name["regular_loop"]
    assert reg["prompt_bars"] == 4
    assert reg["window_bars"] == 6
    assert math.isclose(reg["pre_density"], 8.0, abs_tol=1e-6)
    assert math.isclose(reg["post_density"], 8.0, abs_tol=1e-6)
    assert math.isclose(reg["seam_abs_log2_density"], 0.0, abs_tol=1e-9)
    assert math.isclose(reg["template_onset_recall"], 1.0, abs_tol=1e-9)
    assert math.isclose(reg["template_onset_jaccard"], 1.0, abs_tol=1e-9)
    assert math.isclose(reg["template_exact_bar_match_rate"], 1.0, abs_tol=1e-9)
    assert reg["pre_is_sparse"] is False
    assert reg["major_jump_2x"] is False
    assert reg["sparse_intro_surge"] is False

    srg = by_name["sparse_intro_surge"]
    assert srg["prompt_bars"] == 4
    assert srg["window_bars"] == 6
    assert math.isclose(srg["pre_density"], 2.0, abs_tol=1e-6)
    assert math.isclose(srg["post_density"], 16.0, abs_tol=1e-6)
    assert math.isclose(srg["seam_abs_log2_density"], 3.0, abs_tol=1e-9)
    assert math.isclose(srg["template_onset_recall"], 2.0 / 16.0, abs_tol=1e-9)
    assert math.isclose(srg["template_onset_jaccard"], 2.0 / 16.0, abs_tol=1e-9)
    assert math.isclose(srg["template_exact_bar_match_rate"], 0.0, abs_tol=1e-9)
    assert srg["pre_is_sparse"] is True
    assert srg["major_jump_2x"] is True
    assert srg["sparse_intro_surge"] is True

    # 全体汇总应反映 2 首中 1 首稀疏前奏、1 首 >=2x 跳变
    all_s = report["splits"]["all"]
    assert all_s["n_pieces"] == 2
    assert all_s["pre_sparse_count"] == 1
    assert all_s["major_jump_2x_count"] == 1
    assert all_s["sparse_intro_surge_count"] == 1
    assert math.isclose(all_s["seam_abs_log2_density"]["median"], 1.5, abs_tol=1e-6)
    assert "原曲节奏延续性实证诊断" in md_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. 端到端冒烟测试：极小模型权重 + 临时 ProcessedData 跑 2 曲 × 2 种子
# ---------------------------------------------------------------------------
def _save_tiny_checkpoint(
    path: Path,
    tokenizer: REMITokenizer,
    *,
    seed: int,
    max_seq_len: int = 384,
    bar_logit: float = 2.4,
) -> Path:
    torch.manual_seed(seed)
    model_cfg = ModelConfig(
        n_layers=1,
        n_heads=2,
        d_model=32,
        d_ff=64,
        dropout=0.0,
        max_seq_len=max_seq_len,
        tie_embeddings=False,
    )
    cfg = Config()
    cfg.model = model_cfg
    cfg.data.steps_per_beat = 4
    cfg.sampling.constrained = True
    model = TransformerLM(vocab_size=len(tokenizer.vocab), cfg=model_cfg)
    # 沿第 0 维构造简单稳定的先验偏置：让极小随机模型在 BAR 后优先选 Pos（避免连续空小节），
    # 随后在 SLOT 状态稳步推进 Pos 与 Bar，稳定覆盖续写窗口同时保留模型与种子间随机差异。
    with torch.no_grad():
        vocab = tokenizer.vocab
        model.tok_emb.weight[:, 0] = 1.0
        model.lm_head.weight[:, 0] = 0.0
        model.lm_head.weight[vocab.id("Bar"), 0] = bar_logit
        for pos in (0, 4, 8, 12):
            model.lm_head.weight[vocab.id(f"Pos_{pos}"), 0] = 3.6
        for pitch in (60, 62, 64, 65, 67, 69, 71, 72):
            model.lm_head.weight[vocab.id(f"Pitch_{pitch}"), 0] = 2.0
        model.lm_head.weight[vocab.id("Dur_4"), 0] = 3.0
    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": cfg.to_dict(),
            "tokenizer": tokenizer.config(),
            "vocab": tokenizer.vocab.to_dict(),
        },
        path,
    )
    return path


def test_multiseed_end_to_end_smoke(tmp_path: Path):
    # 2 首 test 曲目 + 1 首 train 曲目（每首 8 小节 @ 120 BPM = 16 秒）
    pat_a = [0, 4, 8, 12]
    pat_b = [0, 2, 4, 8, 10, 12]
    p_train = _make_piece_from_bar_patterns("piece_train", [pat_a] * 8, pitch_base=60, duration_steps=2)
    p_test_1 = _make_piece_from_bar_patterns("piece_test_1", [pat_a] * 8, pitch_base=60, duration_steps=2)
    p_test_2 = _make_piece_from_bar_patterns("piece_test_2", [pat_b] * 8, pitch_base=62, duration_steps=2)

    data = _build_processed_data({"train": [p_train], "val": [], "test": [p_test_1, p_test_2]})
    data_dir = tmp_path / "processed"
    data.save(data_dir)

    tokenizer = data.tokenizer()
    ckpt_a = _save_tiny_checkpoint(tmp_path / "model_a.pt", tokenizer, seed=101, max_seq_len=384)
    ckpt_b = _save_tiny_checkpoint(tmp_path / "model_b.pt", tokenizer, seed=202, max_seq_len=384)
    out_dir = tmp_path / "eval_out"

    rc = em.main(
        [
            "--models",
            f"scratch={ckpt_a}",
            f"ft_pop909={ckpt_b}",
            "--data",
            str(data_dir),
            "--split",
            "test",
            "--seeds",
            "42,777",
            "--prefix-seconds",
            "4.0",
            "--seconds",
            "4.0",
            "--prompt-tokens",
            "160",
            "--device",
            "cpu",
            "--save-midis",
            "--out",
            str(out_dir),
            "--n-perm",
            "500",
            "--n-boot",
            "200",
        ]
    )
    assert rc == 0

    for fname in (
        "per_trial.csv",
        "per_piece.csv",
        "summary.json",
        "summary.md",
        "continuity_audit.json",
        "continuity_audit.md",
    ):
        assert (out_dir / fname).exists(), f"缺少输出文件 {fname}"

    # 校验 per_trial.csv：2 模型 × 2 曲 × 2 种子 = 8 行
    with (out_dir / "per_trial.csv").open("r", encoding="utf-8") as fh:
        trials = list(csv.DictReader(fh))
    assert len(trials) == 8
    assert all(r["merged_ok"] == "True" for r in trials)
    assert all(r["covered_window"] == "True" for r in trials)

    # 校验 per_piece.csv：human_ref + 2 模型 × 2 曲 = 6 行
    with (out_dir / "per_piece.csv").open("r", encoding="utf-8") as fh:
        per_piece = list(csv.DictReader(fh))
    assert len(per_piece) == 6
    assert {r["model"] for r in per_piece} == {"human_ref", "scratch", "ft_pop909"}

    # 校验 summary.json 结构与配对检验字段
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["meta"]["n_pieces"] == 2
    assert summary["meta"]["seeds"] == [42, 777]
    assert summary["meta"]["reference_baseline"] == "scratch"
    assert summary["models"]["scratch"]["coverage"]["n_covered"] == 4
    assert summary["models"]["ft_pop909"]["coverage"]["n_covered"] == 4
    assert "ft_pop909_vs_scratch" in summary["paired_comparisons"]

    cmp_metrics = summary["paired_comparisons"]["ft_pop909_vs_scratch"]["metrics"]
    for key in (
        "notes_per_bar",
        "mean_duration_steps",
        "in_key_ratio",
        "pitch_class_entropy",
        "clash_rate",
        "groove_consistency",
        "seam_abs_log2_density",
        "prompt_cont_pc_js",
        "abs_err_notes_per_bar",
    ):
        assert key in cmp_metrics
        entry = cmp_metrics[key]
        assert entry["n_paired"] == 2
        assert 0.0 <= entry["p_sign"] <= 1.0
        assert 0.0 <= entry["p_perm"] <= 1.0
        assert entry["ci_low"] <= entry["ci_high"]
    assert cmp_metrics["prompt_cont_pc_js"]["higher_is_better"] is False

    # 校验 prompt_cont_pc_js 写入 per_trial.csv 与 per_piece.csv（含 human_ref）
    assert any(int(r["notes_in_window"]) > 0 for r in trials)
    for r in trials:
        if int(r["notes_in_window"]) > 0:
            assert r["prompt_cont_pc_js"] != "" and 0.0 <= float(r["prompt_cont_pc_js"]) <= 1.0
        else:
            assert r["prompt_cont_pc_js"] == ""
    assert all(r["prompt_cont_pc_js"] != "" and 0.0 <= float(r["prompt_cont_pc_js"]) <= 1.0 for r in per_piece)

    # 校验 summary.md 与 --save-midis
    md_text = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "human_ref" in md_text
    assert "ft_pop909 vs scratch" in md_text
    assert "prompt_cont_pc_js" in md_text
    assert len(list((out_dir / "midis" / "scratch").glob("*.mid"))) == 2 * 2
    assert len(list((out_dir / "midis" / "ft_pop909").glob("*.mid"))) == 2 * 2


def test_pitch_class_js_divergence_properties():
    from musicgen.metrics import pitch_class_js_divergence

    ppq = 480
    step = ppq // 4
    c_maj = Piece(
        notes=[Note(p, i * step, 2 * step, 80) for i, p in enumerate([60, 64, 67, 72])],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    c_maj_oct = Piece(
        notes=[Note(p + 12, i * step, 2 * step, 80) for i, p in enumerate([60, 64, 67, 72])],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    g_maj = Piece(
        notes=[Note(p + 7, i * step, 2 * step, 80) for i, p in enumerate([60, 64, 67, 72])],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    cs_maj = Piece(
        notes=[Note(p + 1, i * step, 2 * step, 80) for i, p in enumerate([60, 64, 67, 72])],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    empty = Piece(notes=[], ppq=ppq, tempos=[TempoChange(0, 500_000)], time_signatures=[TimeSignature(0, 4, 4)])

    assert pitch_class_js_divergence(c_maj, c_maj) == pytest.approx(0.0, abs=1e-9)
    assert pitch_class_js_divergence(c_maj, c_maj_oct) == pytest.approx(0.0, abs=1e-9)
    d_fifth = pitch_class_js_divergence(c_maj, g_maj)
    d_semi = pitch_class_js_divergence(c_maj, cs_maj)
    assert 0.0 < d_fifth < d_semi <= 1.0
    assert pitch_class_js_divergence(c_maj, g_maj) == pytest.approx(
        pitch_class_js_divergence(g_maj, c_maj), abs=1e-12
    )
    assert math.isnan(pitch_class_js_divergence(c_maj, empty))
