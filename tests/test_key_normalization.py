"""无损调性归一化、零泄漏评测、5 种子解码扫描与 ModelArts T4 脚本单元测试。"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from musicgen.config import Config, ModelConfig  # noqa: E402
from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.midi_io import Note, Piece, TempoChange, TimeSignature  # noqa: E402
from musicgen.model import TransformerLM  # noqa: E402
from musicgen.tokenizer import REMITokenizer  # noqa: E402

import normalize_key_dataset as nkd  # noqa: E402
import eval_keynorm_multiseed as ekm  # noqa: E402
import run_v5_decoding_sweep as rds  # noqa: E402

RUN_T4_EXTRA_SH = ROOT / "deploy" / "run_t4_extra.sh"
MAKE_BUNDLE_PY = ROOT / "deploy" / "make_bundle.py"


def _make_tokenizer() -> REMITokenizer:
    return REMITokenizer(
        steps_per_beat=4,
        ppq=480,
        use_velocity=True,
        max_duration=64,
        pitch_lo=21,
        pitch_hi=108,
        use_tempo=False,
        use_timesig=True,
        max_positions=32,
    )


def _make_tonal_piece(
    name: str,
    tonic_midi: int,
    intervals: List[int],
    *,
    n_bars: int = 12,
    extra_pitches: List[int] | None = None,
) -> Piece:
    """构造明确调性（强主音/属音/导音权重）的合成钢琴曲。"""
    ppq = 480
    step = ppq // 4
    bar_steps = 16
    notes: List[Note] = []
    # 主和弦与音阶交替，使 Krumhansl-Schmuckler 调性估计明确无歧义
    pattern = [
        (0, intervals[0], 4),   # tonic long
        (0, intervals[2], 4),   # mediant
        (0, intervals[4], 4),   # dominant
        (4, intervals[1], 2),
        (6, intervals[2], 2),
        (8, intervals[4], 4),   # dominant long
        (12, intervals[3], 2),
        (14, intervals[0], 2),  # tonic
    ]
    for bar in range(n_bars):
        base_step = bar * bar_steps
        for pos, iv, dur in pattern:
            p = tonic_midi + iv
            if 21 <= p <= 108:
                notes.append(
                    Note(
                        pitch=p,
                        start=(base_step + pos) * step,
                        duration=dur * step,
                        velocity=84,
                    )
                )
    if extra_pitches:
        for idx, p in enumerate(extra_pitches):
            notes.append(
                Note(
                    pitch=p,
                    start=(idx * 4) * step,
                    duration=step,
                    velocity=80,
                )
            )
    return Piece(
        notes=notes,
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
        name=name,
    )


def _save_tiny_checkpoint(path: Path, tok: REMITokenizer, seed: int = 1337) -> Path:
    torch.manual_seed(seed)
    cfg = Config()
    cfg.data.steps_per_beat = 4
    cfg.tokenizer.use_tempo = False
    cfg.model = ModelConfig(
        arch="transformer",
        n_layers=1,
        n_heads=2,
        d_model=32,
        dropout=0.0,
        max_seq_len=512,
        tie_embeddings=True,
    )
    model = TransformerLM(len(tok.vocab), cfg.model)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg.to_dict(),
            "vocab": tok.vocab.to_dict(),
            "tokenizer": tok.config(),
        },
        path,
    )
    return path


# ---------------------------------------------------------------------------
# 1. Krumhansl-Schmuckler 调性估计与最小半音移位
# ---------------------------------------------------------------------------
def test_estimate_key_shift_g_major_and_d_minor():
    tok = _make_tokenizer()
    vocab = tok.vocab
    assert len(vocab) == 206

    # G major (tonic=7 -> C major target=0 -> minimal shift +5 in [-5, +6])
    g_major_piece = _make_tonal_piece("g_maj", tonic_midi=67, intervals=[0, 2, 4, 5, 7, 9, 11])
    g_tokens = tok.encode(g_major_piece)
    key_g, corr_g, delta_g = nkd.estimate_key_shift_from_tokens(g_tokens, vocab)
    assert key_g == "G major"
    assert corr_g > 0.7
    assert delta_g == 5  # (7 + 5) % 12 == 0 (C)
    assert -5 <= delta_g <= 6

    # D minor (tonic=2 -> A minor target=9 -> minimal shift -5 in [-5, +6])
    d_minor_piece = _make_tonal_piece("d_min", tonic_midi=62, intervals=[0, 2, 3, 5, 7, 8, 10])
    d_tokens = tok.encode(d_minor_piece)
    key_d, corr_d, delta_d = nkd.estimate_key_shift_from_tokens(d_tokens, vocab)
    assert key_d == "D minor"
    assert corr_d > 0.7
    assert delta_d == -5  # (2 - 5) % 12 == 9 (A)
    assert -5 <= delta_d <= 6

    # Already in C major / A minor -> delta == 0
    c_major_piece = _make_tonal_piece("c_maj", tonic_midi=60, intervals=[0, 2, 4, 5, 7, 9, 11])
    key_c, _, delta_c = nkd.estimate_key_shift_from_tokens(tok.encode(c_major_piece), vocab)
    assert key_c == "C major"
    assert delta_c == 0

    a_minor_piece = _make_tonal_piece("a_min", tonic_midi=57, intervals=[0, 2, 3, 5, 7, 8, 10])
    key_a, _, delta_a = nkd.estimate_key_shift_from_tokens(tok.encode(a_minor_piece), vocab)
    assert key_a == "A minor"
    assert delta_a == 0


# ---------------------------------------------------------------------------
# 2. shift_tokens_pitch 精确可逆性与非 Pitch token 不变性
# ---------------------------------------------------------------------------
def test_shift_tokens_pitch_roundtrip_and_non_pitch_untouched():
    tok = _make_tokenizer()
    vocab = tok.vocab
    piece = _make_tonal_piece("g_maj", tonic_midi=67, intervals=[0, 2, 4, 5, 7, 9, 11])
    tokens = tok.encode(piece)

    _, _, delta = nkd.estimate_key_shift_from_tokens(tokens, vocab)
    assert delta == 5

    shifted = nkd.shift_tokens_pitch(tokens, vocab, delta, clamp=False)
    assert len(shifted) == len(tokens)
    pitch_ids = set(vocab.ids_of_type("pitch"))
    for orig_t, new_t in zip(tokens, shifted):
        if orig_t in pitch_ids:
            orig_p = int(vocab.token(orig_t).split("_")[1])
            new_p = int(vocab.token(new_t).split("_")[1])
            assert new_p == orig_p + delta
        else:
            assert new_t == orig_t

    # 逆移调后逐 token 完全还原
    restored = nkd.shift_tokens_pitch(shifted, vocab, -delta, clamp=False)
    assert restored == tokens

    # 移调后的序列应被估计为 C major 且 delta == 0
    shifted_key, _, shifted_delta = nkd.estimate_key_shift_from_tokens(shifted, vocab)
    assert shifted_key == "C major"
    assert shifted_delta == 0


# ---------------------------------------------------------------------------
# 3. 音域安全边界保护：永不越界 (<21 或 >108)，永不丢音/截断
# ---------------------------------------------------------------------------
def test_range_safety_octave_adjust_and_skip_and_clamp():
    tok = _make_tokenizer()
    vocab = tok.vocab

    # 情况 A：G major 含高音 106，直接 +5 -> 111 越界，应自动八度折返为 delta=-7（仍映射到 C major）
    high_g = _make_tonal_piece(
        "high_g", tonic_midi=67, intervals=[0, 2, 4, 5, 7, 9, 11], extra_pitches=[106]
    )
    high_tokens = tok.encode(high_g)
    key_h, _, delta_h = nkd.estimate_key_shift_from_tokens(high_tokens, vocab)
    assert key_h == "G major"
    assert delta_h == -7
    shifted_high = nkd.shift_tokens_pitch(high_tokens, vocab, delta_h, clamp=False)
    high_pitches = [
        int(vocab.token(t).split("_")[1])
        for t in shifted_high
        if vocab.token_types[t] == "pitch"
    ]
    assert min(high_pitches) >= 21 and max(high_pitches) <= 108

    # 情况 B：同时触碰上下边界（22 与 107），+5 越上界、-7 越下界 -> 安全回退 delta=0
    extreme_g = _make_tonal_piece(
        "extreme_g", tonic_midi=67, intervals=[0, 2, 4, 5, 7, 9, 11], extra_pitches=[22, 107]
    )
    extreme_tokens = tok.encode(extreme_g)
    key_e, _, delta_e = nkd.estimate_key_shift_from_tokens(extreme_tokens, vocab)
    assert key_e == "G major"
    assert delta_e == 0
    assert nkd.shift_tokens_pitch(extreme_tokens, vocab, delta_e, clamp=False) == extreme_tokens

    # 情况 C：逆移调极端生成音高时 clamp=True 安全钳位在 [21, 108]，clamp=False 抛出异常
    edge_tokens = [vocab.id("Pitch_21"), vocab.id("Pitch_108"), vocab.id("Bar")]
    clamped_up = nkd.shift_tokens_pitch(edge_tokens, vocab, +5, clamp=True)
    assert clamped_up == [vocab.id("Pitch_26"), vocab.id("Pitch_108"), vocab.id("Bar")]
    clamped_dn = nkd.shift_tokens_pitch(edge_tokens, vocab, -5, clamp=True)
    assert clamped_dn == [vocab.id("Pitch_21"), vocab.id("Pitch_103"), vocab.id("Bar")]

    with pytest.raises(ValueError):
        nkd.shift_tokens_pitch(edge_tokens, vocab, +5, clamp=False)


# ---------------------------------------------------------------------------
# 4. normalize_key_dataset 端到端测试（含 pieces.json 与不含 pieces.json 两种模式）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_pieces", [True, False])
def test_normalize_key_dataset_preserves_vocab_and_splits(tmp_path: Path, with_pieces: bool):
    tok = _make_tokenizer()
    p1 = _make_tonal_piece("piece_g_major", tonic_midi=67, intervals=[0, 2, 4, 5, 7, 9, 11])
    p2 = _make_tonal_piece("piece_d_minor", tonic_midi=62, intervals=[0, 2, 3, 5, 7, 8, 10])
    splits = {"train": ["piece_g_major"], "val": [], "test": ["piece_d_minor"]}

    in_dir = tmp_path / "in_data"
    out_dir = tmp_path / "out_data"
    data = ProcessedData(
        pieces={"piece_g_major": p1, "piece_d_minor": p2} if with_pieces else {},
        tokens={"piece_g_major": tok.encode(p1), "piece_d_minor": tok.encode(p2)},
        vocab=tok.vocab,
        tokenizer_config=tok.config(),
        splits=splits,
        manifest={"n_pieces": 2},
    )
    data.save(in_dir)
    if not with_pieces:
        (in_dir / "pieces.json").unlink()

    summary = nkd.normalize_key_dataset(in_dir, out_dir)
    assert (out_dir / "key_shifts.json").is_file()
    assert (out_dir / "pieces.json").exists() is with_pieces

    reloaded = ProcessedData.load(out_dir)
    assert list(reloaded.vocab.tokens) == list(tok.vocab.tokens)
    assert len(reloaded.vocab) == 206
    assert reloaded.splits == splits
    assert summary["pieces"]["piece_g_major"]["delta"] == 5
    assert summary["pieces"]["piece_d_minor"]["delta"] == -5
    assert summary["meta"]["n_shifted"] == 2
    assert summary["meta"]["n_skipped_for_range"] == 0

    if with_pieces:
        orig_pitches = [n.pitch for n in p1.notes]
        new_pitches = [n.pitch for n in reloaded.pieces["piece_g_major"].notes]
        assert new_pitches == [p + 5 for p in orig_pitches]


# ---------------------------------------------------------------------------
# 5. 零泄漏 Prompt-Only 评测与 5 种子解码扫描端到端 CPU 冒烟测试
# ---------------------------------------------------------------------------
def test_keynorm_eval_zero_leakage_and_decoding_sweep_smoke(tmp_path: Path):
    tok = _make_tokenizer()
    # 构造 16 小节乐曲：前 4 小节（8s @ 120 BPM）为 G major，后 12 小节故意改为 F# minor
    # 若存在泄漏则整体调性会漂移；严格 prompt-only 必须只看前 8s 估计出 G major (delta=+5)
    prompt_part = _make_tonal_piece("p_leak_check", tonic_midi=67, intervals=[0, 2, 4, 5, 7, 9, 11], n_bars=4)
    cont_part = _make_tonal_piece("cont_tmp", tonic_midi=66, intervals=[0, 2, 3, 5, 7, 8, 10], n_bars=12)
    bar_ticks = 16 * (480 // 4)
    combined_notes = list(prompt_part.notes) + [
        Note(n.pitch, n.start + 4 * bar_ticks, n.duration, n.velocity, n.channel)
        for n in cont_part.notes
    ]
    piece1 = Piece(
        notes=combined_notes,
        ppq=480,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
        name="p_leak_check",
    )
    piece2 = _make_tonal_piece("p_d_minor", tonic_midi=62, intervals=[0, 2, 3, 5, 7, 8, 10], n_bars=16)

    data_dir = tmp_path / "processed"
    data = ProcessedData(
        pieces={piece1.name: piece1, piece2.name: piece2},
        tokens={piece1.name: tok.encode(piece1), piece2.name: tok.encode(piece2)},
        vocab=tok.vocab,
        tokenizer_config=tok.config(),
        splits={"train": [], "val": [], "test": [piece1.name, piece2.name]},
        manifest={"n_pieces": 2},
    )
    data.save(data_dir)

    ckpt = _save_tiny_checkpoint(tmp_path / "runs" / "tiny" / "checkpoints" / "best.pt", tok)

    # A. Key-Norm 零泄漏评测冒烟
    kn_out = tmp_path / "keynorm_eval"
    kn_summary = ekm.run_keynorm_multiseed_eval(
        keynorm_specs=[("tiny_kn", ckpt)],
        unshifted_specs=[("tiny_raw", ckpt)],
        data_dir=data_dir,
        split="test",
        seeds=[1337, 2024],
        out_dir=kn_out,
        prefix_seconds=8.0,
        seconds=4.0,
        prompt_tokens=200,
        device="cpu",
        n_perm=200,
        n_boot=200,
    )
    assert (kn_out / "per_trial.csv").is_file()
    assert (kn_out / "per_piece.csv").is_file()
    assert (kn_out / "summary.json").is_file()
    assert (kn_out / "summary.md").is_file()
    # 严格零泄漏验证：p_leak_check 必须仅据前 8s 估出 G major (+5)，不受后 12 小节 F# minor 影响
    assert kn_summary["keynorm_audit"]["prompt_shifts"]["p_leak_check"]["estimated_key"] == "G major"
    assert kn_summary["keynorm_audit"]["prompt_shifts"]["p_leak_check"]["delta"] == 5
    assert kn_summary["keynorm_audit"]["prompt_shifts"]["p_d_minor"]["estimated_key"] == "D minor"
    assert kn_summary["keynorm_audit"]["prompt_shifts"]["p_d_minor"]["delta"] == -5

    # B. 解码扫描冒烟（测 3 个代表配置含 graceful_stop）
    sweep_out = tmp_path / "sweep_eval"
    sweep_cfgs = (
        rds.SweepConfig("uniform_T1.0", "global_temp", temperature=1.0),
        rds.SweepConfig("struct0.85_note1.0", "token_type_temp", temperature=1.0, struct_temperature=0.85),
        rds.SweepConfig(
            "struct0.85_note1.0_graceful",
            "token_type_temp",
            temperature=1.0,
            struct_temperature=0.85,
            graceful_stop=True,
        ),
    )
    sweep_report = rds.run_decoding_sweep(
        ckpt_path=ckpt,
        data_dir=data_dir,
        split="test",
        seeds=[1337, 2024],
        out_dir=sweep_out,
        configs=sweep_cfgs,
        prefix_seconds=8.0,
        seconds=4.0,
        prompt_tokens=200,
        device="cpu",
        n_perm=200,
        n_boot=200,
    )
    assert (sweep_out / "multiseed_decoding_sweep.json").is_file()
    assert (sweep_out / "multiseed_decoding_sweep.md").is_file()
    assert (sweep_out / "per_trial.csv").is_file()
    assert (sweep_out / "per_piece.csv").is_file()
    assert len(sweep_report["configs"]) == 3


# ---------------------------------------------------------------------------
# 6. deploy/run_t4_extra.sh LF 换行、bash 语法与 make_bundle --t4-extra 自检
# ---------------------------------------------------------------------------
def test_run_t4_extra_script_lf_and_bash_syntax_and_bundle_spec():
    raw = RUN_T4_EXTRA_SH.read_bytes()
    assert b"\r" not in raw, "deploy/run_t4_extra.sh 必须严格使用 LF 换行，不能含 CR"
    text = raw.decode("utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text

    # 验证所有引用的 YAML 配置与关键脚本都存在
    referenced_cfgs = sorted(set(re.findall(r"configs/[A-Za-z0-9_.-]+\.ya?ml", text)))
    assert referenced_cfgs
    for rel in referenced_cfgs:
        assert (ROOT / rel).is_file(), f"脚本引用的配置文件不存在: {rel}"
    for script_name in (
        "scripts/train.py",
        "scripts/eval_multiseed.py",
        "scripts/normalize_key_dataset.py",
        "scripts/eval_keynorm_multiseed.py",
        "scripts/run_v5_decoding_sweep.py",
        "scripts/plot_curves.py",
    ):
        assert script_name in text
        assert (ROOT / script_name).is_file()

    assert "results_t4_extra_" in text

    # 使用 bash -n 校验脚本语法（Windows 优先 Git Bash，避开 WSL C:\Windows\system32\bash.exe 路径不兼容）
    bash_bin = None
    if sys.platform == "win32":
        for cand in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
            if Path(cand).is_file():
                bash_bin = cand
                break
    if bash_bin is None:
        found = shutil.which("bash")
        if found and not (sys.platform == "win32" and "system32" in found.lower()):
            bash_bin = found
    if bash_bin is not None:
        proc = subprocess.run(
            [bash_bin, "-n", str(RUN_T4_EXTRA_SH)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.returncode == 0, f"bash -n 语法校验失败 ({bash_bin}):\n{proc.stderr}"

    # 校验 deploy/make_bundle.py 包含 T4_EXTRA_ITEMS
    spec = importlib.util.spec_from_file_location("make_bundle_t4", MAKE_BUNDLE_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "deploy/run_t4_extra.sh" in mod.T4_EXTRA_ITEMS
    assert "runs/ft_pop909_t18_aug6/checkpoints/best.pt" in mod.T4_EXTRA_ITEMS
    for item in mod.POP909_ITEMS:
        assert item in mod.T4_EXTRA_ITEMS
