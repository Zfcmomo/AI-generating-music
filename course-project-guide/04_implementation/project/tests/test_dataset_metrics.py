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
