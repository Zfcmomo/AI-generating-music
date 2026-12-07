"""数据集与评估指标：划分不泄漏、指标可复算。"""

from __future__ import annotations

import numpy as np
import pytest

from musicgen.dataset import ProcessedData, WindowDataset, make_windows, piece_split
from musicgen.events import normalize_piece
from musicgen.metrics import PieceFeatures, compute_metrics, js_divergence, summarize
from musicgen.midi_io import Note, Piece, read_smf, TempoChange, TimeSignature


def test_split_is_deterministic_and_disjoint():
    names = [f"piece_{i}" for i in range(50)]
    first = piece_split(names, 0.1, 0.2, seed=1)
    second = piece_split(list(reversed(names)), 0.1, 0.2, seed=1)
    assert first == second
    assert not (set(first["train"]) & set(first["val"]))
    assert not (set(first["train"]) & set(first["test"]))
    assert not (set(first["val"]) & set(first["test"]))
    assert sum(len(v) for v in first.values()) == len(names)


def test_windows_never_cross_pieces(normalized_pieces):
    data = ProcessedData(
        pieces={p.name: p for p in normalized_pieces},
        tokens={p.name: [hash(p.name) % 50 + 1 for _ in range(300)] for p in normalized_pieces},
        vocab=None,
        splits={"train": [p.name for p in normalized_pieces]},
    )
    windows = make_windows(300, 64, 32, drop_tail=False)
    assert all(end - start == 65 for start, end in windows)
    assert windows[-1][1] == 300


def test_transpose_augmentation_keeps_types(normalized_pieces):
    from musicgen.dataset import PitchTransposer
    from musicgen.tokenizer import REMITokenizer

    tokenizer = REMITokenizer()
    piece = normalized_pieces[0]
    tokens = tokenizer.encode(piece)
    transposer = PitchTransposer(tokenizer.vocab)
    shifted = transposer.table(3)
    mapped = [int(shifted[min(t, len(shifted) - 1)]) for t in tokens]
    assert len(mapped) == len(tokens)
    types_before = [tokenizer.vocab.token_types[t] for t in tokens]
    types_after = [tokenizer.vocab.token_types[t] for t in mapped]
    assert types_before == types_after


def test_js_divergence_properties():
    p = np.array([0.5, 0.5, 0.0])
    assert js_divergence(p, p) < 1e-6
    q = np.array([0.0, 0.5, 0.5])
    assert 0 < js_divergence(p, q) <= 1.0


def test_metrics_on_known_piece(simple_piece):
    features = PieceFeatures(simple_piece)
    metrics = compute_metrics(features)
    assert metrics["empty"] == 0.0
    assert 0.0 < metrics["pitch_class_entropy"] <= 1.0
    assert metrics["chord_rate"] > 0  # 有一个三和弦
    assert metrics["mean_polyphony"] > 1
    assert metrics["notes_per_bar"] > 0
    assert 0.0 <= metrics["scale_consistency"] <= 1.0
    assert metrics["_key"].startswith("C")


def test_metrics_of_single_note_piece_are_degenerate():
    piece = Piece(
        notes=[Note(60, 0, 480, 80)],
        ppq=480,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    metrics = compute_metrics(PieceFeatures(piece))
    assert metrics["pitch_class_entropy"] == 0.0
    assert metrics["duration_entropy"] == 0.0
    assert metrics["pitch_range"] == 0.0


def test_empty_piece_does_not_crash():
    piece = Piece(notes=[], ppq=480, tempos=[TempoChange(0, 500_000)])
    metrics = compute_metrics(PieceFeatures(piece))
    assert metrics["empty"] == 1.0


def test_summarize_aggregates(normalized_pieces):
    report = summarize(normalized_pieces[:3], "sample")
    assert report.n == 3
    assert 0.0 <= report.mean("pitch_class_entropy") <= 1.0
    assert report.std("pitch_class_entropy") >= 0.0


def test_repetition_detects_repeated_motif():
    """回归测试：n-gram 曾把绝对起点算进原子，16 小节完全重复也判成「不重复」。"""
    step = 120
    motif = [(60, 0), (64, 1), (67, 2), (65, 3)]
    repeated = Piece(
        notes=[
            Note(pitch=p, start=(bar * 16 + offset) * step, duration=step, velocity=80)
            for bar in range(16)
            for p, offset in motif
        ],
        ppq=480,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    metrics = compute_metrics(PieceFeatures(repeated))
    assert metrics["repetition_rate"] > 0.5, metrics["repetition_rate"]
    assert metrics["novelty"] < 0.5

    unique = Piece(
        notes=[Note(pitch=60 + i, start=i * step, duration=step, velocity=80) for i in range(60)],
        ppq=480,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    assert compute_metrics(PieceFeatures(unique))["repetition_rate"] < 0.1


def test_compression_ratio_lower_for_repetitive():
    step = 120
    repeated = Piece(
        notes=[Note(pitch=60 + (i % 3), start=i * step, duration=step, velocity=80) for i in range(200)],
        ppq=480,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    noisy = Piece(
        notes=[
            Note(pitch=60 + int((i * 37) % 12), start=i * step, duration=step, velocity=80)
            for i in range(200)
        ],
        ppq=480,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    a = compute_metrics(PieceFeatures(repeated))["compression_ratio"]
    b = compute_metrics(PieceFeatures(noisy))["compression_ratio"]
    assert a < b, (a, b)
    assert 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0


def test_short_piece_windowing_and_padding():
    """短曲（2 <= len < seq_len + 1）在 WindowDataset 中不被静默丢弃，而是右填 PAD。"""
    from musicgen.tokenizer import REMITokenizer

    tokenizer = REMITokenizer()
    short_seq = [tokenizer.vocab.bos_id, tokenizer.vocab.id("Bar"), tokenizer.vocab.id("Pos_0"), tokenizer.vocab.eos_id]
    assert make_windows(len(short_seq), seq_len=16, stride=8, allow_short=False) == []
    assert make_windows(len(short_seq), seq_len=16, stride=8, allow_short=True) == [(0, 4)]

    data = ProcessedData(
        tokens={"short_piece": short_seq},
        vocab=tokenizer.vocab,
        tokenizer_config=tokenizer.config(),
        splits={"train": ["short_piece"]},
    )
    ds = WindowDataset(data, "train", seq_len=16, stride=8)
    assert len(ds) == 1
    x, y = ds[0]
    assert x.shape == (16,) and y.shape == (16,)
    assert x[:4].tolist() == short_seq
    assert all(t == tokenizer.vocab.pad_id for t in x[4:].tolist())
    assert y[:3].tolist() == short_seq[1:]
    assert all(t == tokenizer.vocab.pad_id for t in y[3:].tolist())


def test_safe_transposition_prevents_pitch_clamping_collision():
    """靠近 pitch_lo / pitch_hi 边缘的音符移调时不会截断碰撞成重复音高。"""
    from musicgen.tokenizer import REMITokenizer

    tokenizer = REMITokenizer(pitch_lo=40, pitch_hi=80)
    v = tokenizer.vocab
    # 含最低边界附近的两个相邻音高 40, 41
    seq = [v.bos_id, v.id("Pos_0"), v.id("Pitch_40"), v.id("Dur_2"), v.id("Pitch_41"), v.id("Dur_2"), v.eos_id]
    data = ProcessedData(
        tokens={"edge": seq},
        vocab=v,
        tokenizer_config=tokenizer.config(),
        splits={"train": ["edge"]},
    )
    ds = WindowDataset(data, "train", seq_len=16, stride=8, transpose_aug=6, seed=123)
    assert ds.transposer is not None
    assert (ds.transposer.pitch_lo, ds.transposer.pitch_hi) == (40, 80)
    for _ in range(30):
        x, _ = ds[0]
        pitches = [
            int(v.token(int(t)).split("_")[1])
            for t in x.tolist()
            if 0 <= int(t) < len(v) and v.token_types[int(t)] == "pitch"
        ]
        assert len(pitches) == 2
        assert pitches[1] - pitches[0] == 1  # 音程保持，未发生边缘截断碰撞
        assert 40 <= pitches[0] < pitches[1] <= 80


def test_cpu_train_amp_pad_mask_and_validation(tmp_path):
    """回归：CPU + amp=True 不崩溃、PAD 屏蔽、配置/词表不匹配直接报 ValueError。"""
    import torch
    from musicgen.config import Config
    from musicgen.tokenizer import REMITokenizer
    from musicgen.train import train

    tokenizer = REMITokenizer(use_velocity=True, use_tempo=True, use_timesig=True)
    v = tokenizer.vocab
    # 构造一首短于 seq_len 的曲子 + 一首正常曲子，验证 PAD 屏蔽与 CPU AMP
    short_seq = [v.bos_id, v.id("Bar"), v.id("Pos_0"), v.id("Pitch_60"), v.id("Vel_4"), v.id("Dur_4"), v.eos_id]
    long_seq = [v.bos_id] + [v.id("Bar"), v.id("Pos_0"), v.id("Pitch_60"), v.id("Vel_4"), v.id("Dur_4")] * 8 + [v.eos_id]
    data = ProcessedData(
        tokens={"p_train": short_seq, "p_val": long_seq},
        vocab=v,
        tokenizer_config=tokenizer.config(),
        splits={"train": ["p_train"], "val": ["p_val"]},
    )

    cfg = Config()
    cfg.run.device = "cpu"
    cfg.run.out_dir = str(tmp_path / "run_ok")
    cfg.data.seq_len = 32
    cfg.data.stride = 16
    cfg.model.n_layers = 1
    cfg.model.n_heads = 2
    cfg.model.d_model = 32
    cfg.model.max_seq_len = 32
    cfg.train.batch_size = 1
    cfg.train.max_steps = 2
    cfg.train.eval_every = 2
    cfg.train.amp = True  # 必须自动在 CPU 上禁用 autocast 而不崩

    out_dir = train(cfg, data=data, verbose=False)
    ckpt = out_dir / "checkpoints" / "last.pt"
    assert ckpt.exists()

    # 1) 配置与数据不匹配必须抛 ValueError（以前对比 tokenizer 与 data.tokenizer_config 恒相等）
    bad_cfg = Config.from_dict(cfg.to_dict())
    bad_cfg.run.out_dir = str(tmp_path / "run_bad_cfg")
    bad_cfg.tokenizer.use_velocity = False
    with pytest.raises(ValueError, match="use_velocity"):
        train(bad_cfg, data=data, verbose=False)

    # 2) init_from 词表不匹配必须抛 ValueError
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    blob["vocab"]["tokens"] = list(blob["vocab"]["tokens"])[:-1] + ["Extra_Token"]
    bad_ckpt = tmp_path / "bad_vocab.pt"
    torch.save(blob, bad_ckpt)
    cfg_init = Config.from_dict(cfg.to_dict())
    cfg_init.run.out_dir = str(tmp_path / "run_bad_init")
    with pytest.raises(ValueError, match="词表"):
        train(cfg_init, init_from=bad_ckpt, data=data, verbose=False)


def test_total_bars_and_duration_entropy_bounds():
    """满小节结束不 off-by-one；64 档时值均匀分布时 duration_entropy <= 1.0。"""
    ppq = 480
    step = ppq // 4
    # 恰好占满 1 个 4/4 小节（16 格）
    one_bar = Piece(
        notes=[Note(60, 0, 16 * step, 80)],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    feat = PieceFeatures(one_bar)
    assert feat.total_bars == 1
    assert feat.total_beats == 4

    # 64 种时值均匀分布，归一化熵应精确等于 1.0（之前除以 log2(32) 会达到 1.2）
    all_durs = Piece(
        notes=[Note(60, i * 64 * step, d * step, 80) for i, d in enumerate(range(1, 65))],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    m = compute_metrics(PieceFeatures(all_durs))
    assert 0.999 <= m["duration_entropy"] <= 1.0 + 1e-9


def test_sounding_harsh_interval_and_prompt_key_consistency():
    from musicgen.metrics.core import prompt_key_scale_consistency, sounding_harsh_interval_rate

    ppq = 480
    step = ppq // 4
    # C4 延音 4 格，C#4 在第 2 格起音：同起音 harsh=0，但同时发声 harsh=1.0
    clash = Piece(
        notes=[Note(60, 0, 4 * step, 80), Note(61, 2 * step, 2 * step, 80)],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    f_clash = PieceFeatures(clash)
    assert compute_metrics(f_clash)["harsh_interval_rate"] == 0.0
    assert sounding_harsh_interval_rate(f_clash) == pytest.approx(1.0)

    # prompt 在 C 大调；续写 1 在 C 大调（1.0），续写 2 全在黑键（0.0）
    prompt = Piece(
        notes=[Note(p, i * step, 2 * step, 80) for i, p in enumerate([60, 64, 67, 60, 65, 67, 72])],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    cont_in_key = Piece(
        notes=[Note(p, i * step, 2 * step, 80) for i, p in enumerate([60, 62, 64, 67])],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    cont_out_key = Piece(
        notes=[Note(p, i * step, 2 * step, 80) for i, p in enumerate([61, 63, 66, 68, 70])],
        ppq=ppq,
        tempos=[TempoChange(0, 500_000)],
        time_signatures=[TimeSignature(0, 4, 4)],
    )
    assert prompt_key_scale_consistency(PieceFeatures(cont_in_key), PieceFeatures(prompt)) == pytest.approx(1.0)
    assert prompt_key_scale_consistency(PieceFeatures(cont_out_key), PieceFeatures(prompt)) == pytest.approx(0.0)


def test_paired_bootstrap_and_duration_alert_threshold():
    from musicgen.metrics.report import ALERTS, SetReport, check_alerts, compare

    # paired bootstrap 在配对样本有大曲间方差、小恒定差值时应显著，而 unpaired 不显著
    base = [0.1 * i for i in range(1, 11)]
    ref = SetReport("ref", per_piece=[{"scale_consistency": v} for v in base])
    gen = SetReport("gen", per_piece=[{"scale_consistency": v + 0.05} for v in base])

    paired_row = compare(gen, ref, bootstrap=500, seed=0, metrics=["scale_consistency"], paired=True)[0]
    unpaired_row = compare(gen, ref, bootstrap=500, seed=0, metrics=["scale_consistency"], paired=False)[0]
    assert paired_row["significant"] is True
    assert paired_row["ci_high"] - paired_row["ci_low"] < unpaired_row["ci_high"] - unpaired_row["ci_low"]

    # duration_entropy 告警阈值已调整为 0.15，正常人声/钢琴 ~0.25 不应触发
    dur_thresh = dict((m, t) for m, _, t, _ in ALERTS)["duration_entropy"]
    assert dur_thresh == 0.15
    normal_report = SetReport("human", per_piece=[{"duration_entropy": 0.25}])
    assert not any("duration_entropy" in w for w in check_alerts(normal_report))
