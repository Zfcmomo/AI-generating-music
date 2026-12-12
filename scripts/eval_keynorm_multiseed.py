"""调性归一化模型 5 种子纯自由解码零泄漏评测器。

核心零泄漏协议（Prompt-Only Key Normalization）：
1. 仅从原曲的 8s 前奏 token（``cut.tokens``）单独估计 ``(prompt_key, corr, delta_prompt)``，
   绝不偷看任何真实续写（ground-truth continuation）token；
2. 将 ``cut.tokens`` 无损移调 ``+delta_prompt`` 到 C major / A minor 空间，由调性归一化模型自由续写；
3. 将模型生成的续写 token 严格逆移调 ``-delta_prompt`` 回到原曲调性空间（仅在极端越界时安全钳位至 ``[21, 108]``）；
4. 用原始未移调的 ``cut.tokens`` 与逆移调后的续写拼接，在完全一致的 12s 固定窗口与未移调 ``human_ref``
   基线上调用 ``eval_multiseed.compute_window_metrics`` 计算全部核心指标并写出
   ``per_trial.csv``、``per_piece.csv``、``summary.json``、``summary.md``。

用法：
    python scripts/eval_keynorm_multiseed.py \\
        --model ft_pop909_t18_keynorm=runs/ft_pop909_t18_keynorm/checkpoints/best.pt \\
        --compare-unshifted ft_pop909_t18_aug6=runs/ft_pop909_t18_aug6/checkpoints/best.pt \\
        --data data/processed_v5_test18 --split test \\
        --seeds 1337,2024,3407,42,777 \\
        --out reports/multiseed_v5_t18_keynorm
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_multiseed as em  # noqa: E402
from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.generate import load_generator  # noqa: E402
from musicgen.midi_io import write_smf  # noqa: E402
from normalize_key_dataset import (  # noqa: E402
    _vocab_pitch_maps,
    estimate_key_shift_from_tokens,
    shift_tokens_pitch,
)


def _count_clamped_pitches(
    tokens: Sequence[int],
    id_to_pitch: Dict[int, int],
    delta: int,
    lo: int,
    hi: int,
) -> int:
    if delta == 0:
        return 0
    clamped = 0
    for raw_tid in tokens:
        p = id_to_pitch.get(int(raw_tid))
        if p is not None and (p + delta < lo or p + delta > hi):
            clamped += 1
    return clamped


def render_keynorm_markdown(summary: Dict[str, Any]) -> str:
    """在标准 eval_multiseed Markdown 报告基础上附加零泄漏调性归一化审计段落。"""
    base_md = em.render_eval_markdown(summary)
    kn = summary.get("keynorm_audit", {})
    if not kn:
        return base_md

    lines = [
        "",
        "## 零泄漏 Prompt-Only 调性归一化审计",
        "",
        f"- 调性归一化评测模型：`{kn.get('keynorm_models', [])}`",
        f"- 未移调对照模型：`{kn.get('unshifted_models', [])}`",
        f"- 音域安全边界：`[{kn.get('pitch_lo', 21)}, {kn.get('pitch_hi', 108)}]`",
        f"- 逆移调触发边界钳位的生成音符总数：**{kn.get('total_clamped_notes', 0)}** / {kn.get('total_generated_pitch_tokens', 0)}",
        "",
        "| 曲目 | 仅由 8s Prompt 估计调性 | 相关系数 | `delta_prompt` |",
        "|---|---|---:|---:|",
    ]
    for pname, info in sorted(kn.get("prompt_shifts", {}).items()):
        lines.append(
            f"| {pname} | {info['estimated_key']} | {em._fmt(info['corr'], 4)} | {info['delta']:+d} |"
        )
    return base_md + "\n".join(lines) + "\n"


def run_keynorm_multiseed_eval(
    *,
    keynorm_specs: Sequence[Tuple[str, Path]],
    unshifted_specs: Sequence[Tuple[str, Path]] = (),
    data_dir: str | Path = "data/processed_v5_test18",
    split: str = "test",
    seeds: Sequence[int] = (1337, 2024, 3407, 42, 777),
    out_dir: str | Path = "reports/multiseed_v5_t18_keynorm",
    n_limit: int = 0,
    prefix_seconds: float = 8.0,
    seconds: float = 12.0,
    prompt_tokens: int = 320,
    temperature: float = 1.0,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.05,
    repetition_window: int = 64,
    device: str = "auto",
    save_midis: bool = False,
    reference_baseline: Optional[str] = None,
    n_perm: int = 10_000,
    n_boot: int = 2000,
    stat_seed: int = 1337,
) -> Dict[str, Any]:
    if not keynorm_specs:
        raise ValueError("至少需要提供一个 --model keynorm_label=checkpoint_path")

    all_specs: List[Tuple[str, Path, bool]] = []
    seen_labels = set()
    for label, path in unshifted_specs:
        if label in seen_labels:
            raise ValueError(f"模型标签重复：{label!r}")
        seen_labels.add(label)
        all_specs.append((label, path, False))
    for label, path in keynorm_specs:
        if label in seen_labels:
            raise ValueError(f"模型标签重复：{label!r}")
        seen_labels.add(label)
        all_specs.append((label, path, True))

    labels = [label for label, _, _ in all_specs]
    baseline_label = reference_baseline or labels[0]
    if baseline_label not in labels:
        raise ValueError(f"--reference-baseline={baseline_label!r} 不在模型标签 {labels} 中")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = ProcessedData.load(data_dir)
    data_tokenizer = data.tokenizer()
    data_vocab = data_tokenizer.vocab
    steps_per_beat = int(data.tokenizer_config.get("steps_per_beat", 4))
    pitch_lo = int(data.tokenizer_config.get("pitch_lo", 21))
    pitch_hi = int(data.tokenizer_config.get("pitch_hi", 108))
    id_to_pitch, _ = _vocab_pitch_maps(data_vocab)
    eff_lo = max(pitch_lo, min(id_to_pitch.values()))
    eff_hi = min(pitch_hi, max(id_to_pitch.values()))

    prepared = em._prepare_eval_pieces(
        data,
        split=split,
        n_limit=n_limit,
        prefix_seconds=prefix_seconds,
        seconds=seconds,
        prompt_tokens=prompt_tokens,
        steps_per_beat=steps_per_beat,
    )
    if not prepared:
        raise RuntimeError(f"split={split!r} 中没有可用曲目（需包含 pieces.json 与 tokens.npz）")

    # 严格仅由 8s prompt tokens 估计每首曲目的 delta_prompt（绝不触碰 ground-truth continuation）
    prompt_shifts: Dict[str, Dict[str, Any]] = {}
    for item in prepared:
        name = item["name"]
        cut = item["cut"]
        p_key, p_corr, p_delta = estimate_key_shift_from_tokens(
            cut.tokens, data_vocab, pitch_lo=eff_lo, pitch_hi=eff_hi
        )
        shifted_prompt = shift_tokens_pitch(
            cut.tokens, data_vocab, p_delta, pitch_lo=eff_lo, pitch_hi=eff_hi, clamp=False
        )
        item["prompt_estimated_key"] = p_key
        item["prompt_key_corr"] = float(p_corr)
        item["prompt_delta"] = int(p_delta)
        item["shifted_prompt"] = shifted_prompt
        prompt_shifts[name] = {
            "estimated_key": p_key,
            "corr": round(float(p_corr), 6),
            "delta": int(p_delta),
        }

    human_by_piece: Dict[str, Dict[str, Any]] = {p["name"]: p["human_metrics"] for p in prepared}

    trial_rows: List[Dict[str, Any]] = []
    model_meta: Dict[str, Any] = {}
    sampling_snapshot: Optional[Dict[str, Any]] = None
    actual_device = str(device)
    total_clamped_notes = 0
    total_generated_pitch_tokens = 0

    for label, ckpt_path, is_keynorm in all_specs:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"找不到 checkpoint：{ckpt_path}")
        generator = load_generator(ckpt_path, device)
        if list(data_vocab.tokens) != list(generator.vocab.tokens):
            raise SystemExit(
                f"模型 {label!r} 的词表（{len(generator.vocab)}）与数据词表（{len(data_vocab)}）不一致"
            )
        if int(generator.cfg.data.steps_per_beat) != steps_per_beat:
            raise SystemExit(
                f"模型 {label!r} 的 steps_per_beat={generator.cfg.data.steps_per_beat} "
                f"与数据 steps_per_beat={steps_per_beat} 不一致"
            )

        sampling = generator.cfg.sampling
        sampling.temperature = float(temperature)
        sampling.struct_temperature = None
        sampling.top_k = int(top_k)
        sampling.top_p = float(top_p)
        sampling.repetition_penalty = float(repetition_penalty)
        sampling.repetition_window = int(repetition_window)
        sampling.constrained = True
        if sampling_snapshot is None:
            sampling_snapshot = {
                "temperature": sampling.temperature,
                "top_k": sampling.top_k,
                "top_p": sampling.top_p,
                "repetition_penalty": sampling.repetition_penalty,
                "repetition_window": sampling.repetition_window,
                "constrained": sampling.constrained,
            }

        max_len = int(generator.cfg.model.max_seq_len)
        gen_device = next(generator.model.parameters()).device
        actual_device = str(gen_device)
        n_params = sum(p.numel() for p in generator.model.parameters())
        model_meta[label] = {
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256_12": em._sha12(ckpt_path),
            "params": int(n_params),
            "max_seq_len": max_len,
            "vocab_size": len(generator.vocab),
            "key_normalized_eval": bool(is_keynorm),
        }

        if save_midis:
            (out / "midis" / label).mkdir(parents=True, exist_ok=True)

        bar_id = data_vocab.id("Bar")
        for p_idx, item in enumerate(prepared):
            name = item["name"]
            cut = item["cut"]
            signature = item["signature"]
            bpm = item["bpm"]
            source = item["source"]
            tick_seconds = 60.0 / (max(1e-6, bpm) * max(1, source.ppq))
            human_m = item["human_metrics"]
            budget_tokens = max_len - len(cut.tokens) - 2

            delta_prompt = int(item["prompt_delta"]) if is_keynorm else 0
            prompt_for_model = item["shifted_prompt"] if is_keynorm else cut.tokens

            for seed in seeds:
                row: Dict[str, Any] = {
                    "model": label,
                    "piece": name,
                    "seed": int(seed),
                    "split": split,
                    "key_normalized_eval": bool(is_keynorm),
                    "prompt_estimated_key": item["prompt_estimated_key"],
                    "prompt_key_corr": round(float(item["prompt_key_corr"]), 6),
                    "prompt_delta": delta_prompt,
                    "n_clamped_notes": 0,
                    "bpm": round(bpm, 2),
                    "time_signature": f"{signature[0]}/{signature[1]}",
                    "prompt_bars": cut.bars,
                    "prompt_tokens": len(cut.tokens),
                    "seam_bar": item["seam_bar"],
                    "seam_tick": item["seam_tick"],
                    "window_bars": item["window_bars"],
                    "window_ticks": item["window_ticks"],
                    "generated_tokens": 0,
                    "elapsed_seconds": 0.0,
                    "merged_ok": False,
                    "covered_window": False,
                    "cover_seconds": 0.0,
                    "window_seconds": round(item["window_seconds"], 3),
                    "notes_in_window": 0,
                    "notes_per_bar": float("nan"),
                    "mean_duration_steps": float("nan"),
                    "in_key_ratio": float("nan"),
                    "pitch_class_entropy": float("nan"),
                    "clash_rate": float("nan"),
                    "groove_consistency": float("nan"),
                    "onset_polyphony": float("nan"),
                    "pre_density": float("nan"),
                    "seam_abs_log2_density": float("nan"),
                    "seam_2bar_abs_log2_density": float("nan"),
                    "prompt_cont_pc_js": float("nan"),
                    "abs_err_notes_per_bar": float("nan"),
                    "abs_err_seam_abs_log2_density": float("nan"),
                    "failure_reason": "",
                }

                if budget_tokens < 64:
                    row["failure_reason"] = f"prompt_too_long(budget={budget_tokens})"
                    trial_rows.append(row)
                    continue

                t0 = time.time()
                generated_raw = generator.generate_continuation(
                    prompt=prompt_for_model,
                    n_tokens=budget_tokens,
                    sampling=sampling,
                    seed=int(seed),
                    eos=False,
                    first_token=bar_id,
                )
                elapsed = time.time() - t0
                row["generated_tokens"] = len(generated_raw)
                row["elapsed_seconds"] = round(elapsed, 3)

                if is_keynorm and delta_prompt != 0:
                    n_pitches = sum(1 for t in generated_raw if int(t) in id_to_pitch)
                    n_clamped = _count_clamped_pitches(
                        generated_raw, id_to_pitch, -delta_prompt, eff_lo, eff_hi
                    )
                    total_generated_pitch_tokens += n_pitches
                    total_clamped_notes += n_clamped
                    row["n_clamped_notes"] = n_clamped
                    generated_orig = shift_tokens_pitch(
                        generated_raw,
                        data_vocab,
                        -delta_prompt,
                        pitch_lo=eff_lo,
                        pitch_hi=eff_hi,
                        clamp=True,
                    )
                else:
                    if is_keynorm:
                        total_generated_pitch_tokens += sum(
                            1 for t in generated_raw if int(t) in id_to_pitch
                        )
                    generated_orig = list(generated_raw)

                full = generator.full_piece(
                    cut.tokens,
                    generated_orig,
                    name=f"{name}_{label}_s{seed}",
                    time_signature=signature,
                    bpm=bpm,
                )
                cont = generator.continuation_piece(
                    generated_orig,
                    prompt_bars=cut.bars,
                    name=f"{name}_{label}_s{seed}_cont",
                    time_signature=signature,
                    bpm=bpm,
                )
                merged_ok = em._note_keys(full) == sorted(
                    (n.start, n.pitch, n.duration, n.velocity)
                    for n in list(cut.piece.notes) + list(cont.notes)
                )
                row["merged_ok"] = merged_ok
                if not merged_ok:
                    row["failure_reason"] = "full_decode_mismatch"
                    trial_rows.append(row)
                    continue

                cont_end = max((n.start + n.duration for n in cont.notes), default=cut.end_tick)
                cover_ticks = max(0, cont_end - cut.end_tick)
                covered = bool(cover_ticks >= item["window_ticks"] - 1 and bool(cont.notes))
                row["covered_window"] = covered
                row["cover_seconds"] = round(cover_ticks * tick_seconds, 3)
                if not covered:
                    row["failure_reason"] = "short_continuation"

                if save_midis:
                    write_smf(full, out / "midis" / label / f"{name}_seed{seed}.mid")

                metrics = em.compute_window_metrics(
                    full.notes,
                    seam_tick=item["seam_tick"],
                    window_ticks=item["window_ticks"],
                    window_bars=item["window_bars"],
                    bar_ticks=item["bar_ticks"],
                    pre_bars=item["pre_bars"],
                    step_ticks=cut.step_ticks,
                    ppq=source.ppq,
                    signature=signature,
                    bpm=bpm,
                    steps_per_beat=steps_per_beat,
                    pre_notes=cut.piece.notes,
                )
                row.update(metrics)
                row["abs_err_notes_per_bar"] = abs(
                    float(metrics["notes_per_bar"]) - float(human_m["notes_per_bar"])
                )
                if not math.isnan(float(metrics["seam_abs_log2_density"])) and not math.isnan(
                    float(human_m["seam_abs_log2_density"])
                ):
                    row["abs_err_seam_abs_log2_density"] = abs(
                        float(metrics["seam_abs_log2_density"]) - float(human_m["seam_abs_log2_density"])
                    )
                trial_rows.append(row)

            mode_tag = f"delta={delta_prompt:+d}" if is_keynorm else "unshifted"
            print(
                f"[{label}] ({p_idx + 1:02d}/{len(prepared):02d}) {name[:30]:30s} ({mode_tag:>9s}) "
                f"covered={sum(1 for r in trial_rows if r['model']==label and r['piece']==name and r['covered_window'])}/{len(seeds)}"
            )

        del generator
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 逐曲跨成功种子聚合（消除伪重复）
    # -----------------------------------------------------------------------
    piece_names = [p["name"] for p in prepared]
    per_piece_rows: List[Dict[str, Any]] = []
    model_piece_map: Dict[str, Dict[str, Dict[str, Any]]] = {label: {} for label in labels}

    for item in prepared:
        name = item["name"]
        hm = item["human_metrics"]
        per_piece_rows.append(
            {
                "model": "human_ref",
                "piece": name,
                "prompt_estimated_key": item["prompt_estimated_key"],
                "prompt_delta": item["prompt_delta"],
                "n_seeds_total": 1,
                "n_seeds_covered": 1 if item["human_covered"] else 0,
                "coverage_rate": 1.0 if item["human_covered"] else 0.0,
                **{m: hm[m] for m in em.CORE_METRICS},
                "onset_polyphony": hm["onset_polyphony"],
                "pre_density": hm["pre_density"],
                "seam_2bar_abs_log2_density": hm["seam_2bar_abs_log2_density"],
                "abs_err_notes_per_bar": 0.0,
                "abs_err_seam_abs_log2_density": 0.0,
                "abs_err_groove_consistency": 0.0,
                "abs_err_mean_duration_steps": 0.0,
                "abs_err_pitch_class_entropy": 0.0,
            }
        )

    for label in labels:
        for item in prepared:
            name = item["name"]
            sub_all = [r for r in trial_rows if r["model"] == label and r["piece"] == name]
            sub_ok = [r for r in sub_all if r["covered_window"]]
            hm = human_by_piece[name]

            def _mean_col(col: str) -> float:
                vals = [float(r[col]) for r in sub_ok if r[col] is not None and not math.isnan(float(r[col]))]
                return float(np.mean(vals)) if vals else float("nan")

            agg: Dict[str, Any] = {
                "model": label,
                "piece": name,
                "prompt_estimated_key": item["prompt_estimated_key"],
                "prompt_delta": sub_all[0]["prompt_delta"] if sub_all else 0,
                "n_seeds_total": len(sub_all),
                "n_seeds_covered": len(sub_ok),
                "coverage_rate": float(len(sub_ok) / max(1, len(sub_all))),
            }
            for col in list(em.CORE_METRICS) + ["onset_polyphony", "pre_density", "seam_2bar_abs_log2_density"]:
                agg[col] = _mean_col(col)

            def _abs_err(m_key: str) -> float:
                mv, hv = agg[m_key], hm[m_key]
                if math.isnan(float(mv)) or math.isnan(float(hv)):
                    return float("nan")
                return abs(float(mv) - float(hv))

            agg["abs_err_notes_per_bar"] = _abs_err("notes_per_bar")
            agg["abs_err_seam_abs_log2_density"] = _abs_err("seam_abs_log2_density")
            agg["abs_err_groove_consistency"] = _abs_err("groove_consistency")
            agg["abs_err_mean_duration_steps"] = _abs_err("mean_duration_steps")
            agg["abs_err_pitch_class_entropy"] = _abs_err("pitch_class_entropy")

            per_piece_rows.append(agg)
            model_piece_map[label][name] = agg

    human_summary = {
        m: em.summarize_distribution([human_by_piece[name][m] for name in piece_names])
        for m in list(em.CORE_METRICS) + ["onset_polyphony", "pre_density", "seam_2bar_abs_log2_density"]
    }

    models_summary: Dict[str, Any] = {}
    for label in labels:
        m_trials = [r for r in trial_rows if r["model"] == label]
        m_ok = [r for r in m_trials if r["covered_window"]]
        m_pieces = [model_piece_map[label][name] for name in piece_names]
        n_pieces_covered = sum(1 for row in m_pieces if row["n_seeds_covered"] > 0)

        per_piece_summary = {
            m: em.summarize_distribution([row[m] for row in m_pieces])
            for m in list(em.CORE_METRICS) + list(em.HUMAN_DIST_METRICS) + ["onset_polyphony"]
        }
        pooled_summary = {
            m: em.summarize_distribution([row[m] for row in m_ok])
            for m in list(em.CORE_METRICS) + ["onset_polyphony"]
        }
        vs_human: Dict[str, Any] = {}
        for m in em.CORE_METRICS:
            m_vals = np.asarray([model_piece_map[label][name][m] for name in piece_names], dtype=np.float64)
            h_vals = np.asarray([human_by_piece[name][m] for name in piece_names], dtype=np.float64)
            mask = np.isfinite(m_vals) & np.isfinite(h_vals)
            if np.any(mask):
                mv, hv = m_vals[mask], h_vals[mask]
                abs_e = np.abs(mv - hv)
                vs_human[m] = {
                    "n_paired": int(mask.sum()),
                    "model_mean": round(float(mv.mean()), 6),
                    "human_mean": round(float(hv.mean()), 6),
                    "delta_vs_human": round(float((mv - hv).mean()), 6),
                    "mae_vs_human": round(float(abs_e.mean()), 6),
                    "median_abs_err_vs_human": round(float(np.median(abs_e)), 6),
                }
            else:
                vs_human[m] = {
                    "n_paired": 0,
                    "model_mean": None,
                    "human_mean": None,
                    "delta_vs_human": None,
                    "mae_vs_human": None,
                    "median_abs_err_vs_human": None,
                }

        models_summary[label] = {
            "coverage": {
                "n_trials": len(m_trials),
                "n_covered": len(m_ok),
                "coverage_rate": round(float(len(m_ok) / max(1, len(m_trials))), 6),
                "n_pieces_covered": n_pieces_covered,
            },
            "per_piece_summary": per_piece_summary,
            "pooled_trial_summary": pooled_summary,
            "vs_human_ref": vs_human,
        }

    paired_comparisons: Dict[str, Any] = {}
    for cand_idx, label in enumerate(labels):
        if label == baseline_label:
            continue
        metrics_cmp: Dict[str, Any] = {}
        for m_idx, metric in enumerate(em.CORE_METRICS + em.HUMAN_DIST_METRICS):
            cand_vec = [model_piece_map[label][name][metric] for name in piece_names]
            base_vec = [model_piece_map[baseline_label][name][metric] for name in piece_names]
            metrics_cmp[metric] = em.paired_compare_vectors(
                cand_vec,
                base_vec,
                higher_is_better=em.METRIC_DIRECTIONS.get(metric),
                n_perm=n_perm,
                n_boot=n_boot,
                seed=stat_seed + cand_idx * 1000 + m_idx,
            )
        paired_comparisons[f"{label}_vs_{baseline_label}"] = {
            "candidate": label,
            "baseline": baseline_label,
            "metrics": metrics_cmp,
        }

    summary = em._clean_json(
        {
            "meta": {
                "data": str(data_dir),
                "split": split,
                "n_pieces": len(prepared),
                "piece_names": piece_names,
                "seeds": [int(s) for s in seeds],
                "prefix_seconds": float(prefix_seconds),
                "seconds": float(seconds),
                "prompt_tokens": int(prompt_tokens),
                "steps_per_beat": steps_per_beat,
                "sampling": sampling_snapshot or {},
                "device": actual_device,
                "torch": torch.__version__,
                "code_hash": em._code_hash(),
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "reference_baseline": baseline_label,
                "n_perm": int(n_perm),
                "n_boot": int(n_boot),
                "models": model_meta,
            },
            "keynorm_audit": {
                "protocol": "prompt_only_zero_leakage",
                "keynorm_models": [lbl for lbl, _ in keynorm_specs],
                "unshifted_models": [lbl for lbl, _ in unshifted_specs],
                "pitch_lo": eff_lo,
                "pitch_hi": eff_hi,
                "total_generated_pitch_tokens": total_generated_pitch_tokens,
                "total_clamped_notes": total_clamped_notes,
                "prompt_shifts": prompt_shifts,
            },
            "human_ref": human_summary,
            "models": models_summary,
            "paired_comparisons": paired_comparisons,
            "continuity_audit_summary": None,
        }
    )

    trial_fields = [
        "model",
        "piece",
        "seed",
        "split",
        "key_normalized_eval",
        "prompt_estimated_key",
        "prompt_key_corr",
        "prompt_delta",
        "n_clamped_notes",
        "bpm",
        "time_signature",
        "prompt_bars",
        "prompt_tokens",
        "seam_bar",
        "seam_tick",
        "window_bars",
        "window_ticks",
        "generated_tokens",
        "elapsed_seconds",
        "merged_ok",
        "covered_window",
        "cover_seconds",
        "window_seconds",
        "notes_in_window",
        "notes_per_bar",
        "mean_duration_steps",
        "in_key_ratio",
        "pitch_class_entropy",
        "clash_rate",
        "groove_consistency",
        "onset_polyphony",
        "pre_density",
        "seam_abs_log2_density",
        "seam_2bar_abs_log2_density",
        "prompt_cont_pc_js",
        "abs_err_notes_per_bar",
        "abs_err_seam_abs_log2_density",
        "failure_reason",
    ]
    with (out / "per_trial.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=trial_fields)
        writer.writeheader()
        for row in trial_rows:
            writer.writerow({k: em._csv_val(row.get(k)) for k in trial_fields})

    piece_fields = [
        "model",
        "piece",
        "prompt_estimated_key",
        "prompt_delta",
        "n_seeds_total",
        "n_seeds_covered",
        "coverage_rate",
        "notes_per_bar",
        "mean_duration_steps",
        "in_key_ratio",
        "pitch_class_entropy",
        "clash_rate",
        "groove_consistency",
        "onset_polyphony",
        "pre_density",
        "seam_abs_log2_density",
        "seam_2bar_abs_log2_density",
        "prompt_cont_pc_js",
        "abs_err_notes_per_bar",
        "abs_err_seam_abs_log2_density",
        "abs_err_groove_consistency",
        "abs_err_mean_duration_steps",
        "abs_err_pitch_class_entropy",
    ]
    with (out / "per_piece.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=piece_fields)
        writer.writeheader()
        for row in per_piece_rows:
            writer.writerow({k: em._csv_val(row.get(k)) for k in piece_fields})

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    (out / "summary.md").write_text(render_keynorm_markdown(summary), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="调性归一化模型 5 种子零泄漏自由解码评测（仅由 8s prompt 估计移调并逆移调回原调）。"
    )
    parser.add_argument(
        "--model",
        "--models",
        dest="models",
        nargs="+",
        action="extend",
        required=True,
        help="调性归一化模型，格式 label=checkpoint_path（支持一个或多个）",
    )
    parser.add_argument(
        "--compare-unshifted",
        nargs="+",
        action="extend",
        default=None,
        help="可选：未移调对照模型 label=checkpoint_path，用于直接配对检验",
    )
    parser.add_argument("--data", default="data/processed_v5_test18", help="未移调的 ProcessedData 目录")
    parser.add_argument("--split", default="test", help="评测划分（默认 test）")
    parser.add_argument("--seeds", default="1337,2024,3407,42,777", help="逗号分隔随机种子")
    parser.add_argument("--out", default="reports/multiseed_v5_t18_keynorm", help="输出目录")
    parser.add_argument("--n", type=int, default=0, help="0=全量；>0 截断前 N 首用于调试")
    parser.add_argument("--prefix-seconds", type=float, default=8.0)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--prompt-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--repetition-window", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-midis", action="store_true")
    parser.add_argument("--reference-baseline", default=None)
    parser.add_argument("--n-perm", type=int, default=10_000)
    parser.add_argument("--n-boot", type=int, default=2000)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    keynorm_specs = em.parse_model_specs(args.models)
    unshifted_specs = em.parse_model_specs(args.compare_unshifted) if args.compare_unshifted else []
    seeds = em.parse_seeds(args.seeds)
    summary = run_keynorm_multiseed_eval(
        keynorm_specs=keynorm_specs,
        unshifted_specs=unshifted_specs,
        data_dir=args.data,
        split=args.split,
        seeds=seeds,
        out_dir=args.out,
        n_limit=args.n,
        prefix_seconds=args.prefix_seconds,
        seconds=args.seconds,
        prompt_tokens=args.prompt_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        repetition_window=args.repetition_window,
        device=args.device,
        save_midis=args.save_midis,
        reference_baseline=args.reference_baseline,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
    )
    print(
        f"[ok] Key-Norm 零泄漏多随机种子评测完成：{summary['meta']['n_pieces']} 曲 × "
        f"{len(seeds)} 种子 × {len(summary['meta']['models'])} 模型 -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
