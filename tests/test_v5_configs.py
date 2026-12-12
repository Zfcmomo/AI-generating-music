"""v5 POP909 预训练与双切分微调配置、云端脚本与打包逻辑自检。"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from musicgen.config import load_config
from musicgen.dataset import piece_split
from musicgen.model import build_model, count_parameters
from musicgen.tokenizer import REMITokenizer

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "base": ROOT / "configs" / "remi_small.yaml",
    "pop909_pretrain": ROOT / "configs" / "remi_pop909_pretrain.yaml",
    "pop909_pretrain_keynorm": ROOT / "configs" / "remi_pop909_pretrain_keynorm.yaml",
    "ft_pop909": ROOT / "configs" / "remi_ft_pop909.yaml",
    "ft_pop909_t18": ROOT / "configs" / "remi_ft_pop909_t18.yaml",
    "ft_pop909_t18_keynorm": ROOT / "configs" / "remi_ft_pop909_t18_keynorm.yaml",
    "test18": ROOT / "configs" / "remi_small_test18.yaml",
    "scratch_t18_aug0": ROOT / "configs" / "remi_scratch_t18_aug0.yaml",
}
RUN_POP909_SH = ROOT / "deploy" / "run_pop909.sh"
MAKE_BUNDLE_PY = ROOT / "deploy" / "make_bundle.py"


def _build_remi_tokenizer(cfg) -> REMITokenizer:
    return REMITokenizer(
        steps_per_beat=cfg.data.steps_per_beat,
        ppq=cfg.data.ppq,
        use_velocity=cfg.tokenizer.use_velocity,
        max_duration=cfg.tokenizer.max_duration,
        pitch_lo=cfg.data.pitch_lo,
        pitch_hi=cfg.data.pitch_hi,
        use_tempo=cfg.tokenizer.use_tempo,
        use_timesig=cfg.tokenizer.use_timesig,
        max_positions=cfg.tokenizer.max_positions,
    )


@pytest.mark.parametrize(
    "key",
    [
        "pop909_pretrain",
        "pop909_pretrain_keynorm",
        "ft_pop909",
        "ft_pop909_t18",
        "ft_pop909_t18_keynorm",
        "test18",
        "scratch_t18_aug0",
    ],
)
def test_v5_yaml_loads_and_matches_206_vocab_and_model(key: str):
    base_cfg = load_config(CONFIGS["base"])
    cfg = load_config(CONFIGS[key])

    base_tok = _build_remi_tokenizer(base_cfg)
    tok = _build_remi_tokenizer(cfg)

    assert len(tok.vocab) == 206
    assert list(tok.vocab.tokens) == list(base_tok.vocab.tokens)

    assert cfg.model.arch == "transformer"
    assert cfg.model.n_layers == 6
    assert cfg.model.n_heads == 6
    assert cfg.model.d_model == 192
    assert cfg.model.max_seq_len == 1024
    assert cfg.model.tie_embeddings is True
    assert cfg.model == base_cfg.model

    model = build_model(len(tok.vocab), cfg.model)
    assert count_parameters(model) == 2_696_256


def test_pop909_pretrain_config_values():
    cfg = load_config(CONFIGS["pop909_pretrain"])
    assert cfg.run.out_dir == "runs/pop909_pretrain"
    assert cfg.data.midi_dir == "data/raw/pop909/POP909"
    assert cfg.data.processed_dir == "data/processed_pop909"
    assert cfg.data.seq_len == 1024
    assert cfg.data.stride == 512
    assert cfg.data.transpose_aug == 0

    assert cfg.train.mask_token_types == []
    assert cfg.train.batch_size == 16
    assert cfg.train.lr == pytest.approx(3.0e-4)
    assert cfg.train.min_lr == pytest.approx(3.0e-5)
    assert cfg.train.warmup_steps == 200
    assert cfg.train.max_steps == 4000
    assert cfg.train.eval_every == 250
    assert cfg.train.eval_batches == 30
    assert cfg.train.save_every == 1000
    assert cfg.train.patience == 6
    assert cfg.train.amp is True


def test_ft_pop909_config_values_and_overrides():
    cfg = load_config(CONFIGS["ft_pop909"])
    assert cfg.run.out_dir == "runs/ft_pop909_lr1e4_aug0"
    assert cfg.data.processed_dir == "data/processed"
    assert cfg.data.transpose_aug == 0

    assert cfg.train.lr == pytest.approx(1.0e-4)
    assert cfg.train.min_lr == pytest.approx(1.0e-5)
    assert cfg.train.warmup_steps == 40
    assert cfg.train.max_steps == 600
    assert cfg.train.eval_every == 25
    assert cfg.train.eval_batches == 20
    assert cfg.train.save_every == 300
    assert cfg.train.patience == 10
    assert cfg.train.amp is True
    assert cfg.train.mask_token_types == []

    overridden = load_config(
        CONFIGS["ft_pop909"],
        overrides=[
            "data.processed_dir=data/processed_v5_test18",
            "data.transpose_aug=6",
        ],
    )
    assert overridden.data.processed_dir == "data/processed_v5_test18"
    assert overridden.data.transpose_aug == 6


def test_small_test18_exact_64_10_18_split():
    base_cfg = load_config(CONFIGS["base"])
    cfg = load_config(CONFIGS["test18"])

    assert cfg.data.processed_dir == "data/processed_v5_test18"
    assert cfg.tokenizer == base_cfg.tokenizer
    assert cfg.model == base_cfg.model
    assert cfg.train == base_cfg.train
    assert cfg.sampling == base_cfg.sampling
    assert cfg.eval == base_cfg.eval

    names = [f"vgm_piece_{i:03d}" for i in range(92)]
    splits = piece_split(names, cfg.data.val_ratio, cfg.data.test_ratio, seed=cfg.run.seed)
    assert len(splits["train"]) == 64
    assert len(splits["val"]) == 10
    assert len(splits["test"]) == 18
    assert len(set(splits["train"]) | set(splits["val"]) | set(splits["test"])) == 92


def test_run_pop909_script_lf_and_referenced_configs_exist():
    raw = RUN_POP909_SH.read_bytes()
    assert b"\r" not in raw, "deploy/run_pop909.sh 必须严格使用 LF 换行，不能含 CR"
    text = raw.decode("utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")

    referenced = sorted(set(re.findall(r"configs/[A-Za-z0-9_.-]+\.ya?ml", text)))
    assert referenced, "deploy/run_pop909.sh 应引用至少一个 YAML 配置文件"
    for rel in referenced:
        assert (ROOT / rel).is_file(), f"脚本引用的配置文件不存在: {rel}"

    assert "configs/remi_pop909_pretrain.yaml" in referenced
    assert "configs/remi_ft_pop909.yaml" in referenced
    assert "configs/remi_small.yaml" in referenced
    assert "configs/remi_small_test18.yaml" in referenced
    assert "SKIP_PRETRAIN" in text
    assert "eval_multiseed.py" in text
    assert "--audit-continuity" in text
    assert "results_pop909_" in text


def test_make_bundle_pop909_mode_and_backward_compat():
    spec = importlib.util.spec_from_file_location("make_bundle", MAKE_BUNDLE_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert "data/processed_pop909/pieces.json" in mod.SKIP_RELATIVE

    expected_pop909 = {
        "src",
        "scripts",
        "configs",
        "tests",
        "requirements.txt",
        "Classical Piano Midi Music/midi_songs",
        "data/processed",
        "data/processed_v5_test18",
        "data/processed_pop909",
        "deploy/run_pop909.sh",
        "deploy/README.md",
    }
    assert expected_pop909.issubset(set(mod.POP909_ITEMS))
    assert "data/processed_maestro" not in mod.POP909_ITEMS
    assert "data/processed_maestro" not in mod.ITEMS
    assert "data/processed_maestro" not in mod.BASE_ITEMS


def test_stage12_standalone_yaml_configs_match_t4_extra():
    scr0 = load_config(CONFIGS["scratch_t18_aug0"])
    assert scr0.run.out_dir == "runs/scratch_t18_aug0"
    assert scr0.data.processed_dir == "data/processed_v5_test18"
    assert scr0.data.transpose_aug == 0
    assert scr0.train.max_steps == 800
    assert scr0.train.eval_every == 25
    assert scr0.train.patience == 12

    kn_pre = load_config(CONFIGS["pop909_pretrain_keynorm"])
    assert kn_pre.run.out_dir == "runs/pop909_pretrain_keynorm"
    assert kn_pre.data.processed_dir == "data/processed_pop909_keynorm"
    assert kn_pre.data.transpose_aug == 0
    assert kn_pre.train.max_steps == 4000

    kn_ft = load_config(CONFIGS["ft_pop909_t18_keynorm"])
    assert kn_ft.run.out_dir == "runs/ft_pop909_t18_keynorm"
    assert kn_ft.data.processed_dir == "data/processed_v5_test18_keynorm"
    assert kn_ft.data.val_ratio == pytest.approx(0.11)
    assert kn_ft.data.test_ratio == pytest.approx(0.2)
    assert kn_ft.data.transpose_aug == 0
    assert kn_ft.train.lr == pytest.approx(1.0e-4)
    assert kn_ft.train.eval_every == 25
    assert kn_ft.train.patience == 10
