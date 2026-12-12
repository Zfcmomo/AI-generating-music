"""5 随机种子温度扫描与 Token 类型解耦温度 + 优雅小节停机消融评测。

在冻结的单个 checkpoint（如 ``runs/ft_pop909_t18_aug6/checkpoints/best.pt``）上，
在 ``data/processed_v5_test18`` 的 test 集全量曲目 × 5 随机种子（``1337,2024,3407,42,777``）上评测：
1. 全局温度扫描：``T in [0.8, 0.9, 1.0, 1.1, 1.2]``（``struct_temperature=None``）；
2. Token 类型解耦温度 + 优雅小节停机消融：
   - ``(T=1.0, T_struct=0.85)``
   - ``(T=1.05, T_struct=0.85)``
   - ``(T=0.95, T_struct=0.85)``
   - ``(T=1.0, T_struct=0.85, graceful_stop=True)``

统计口径与 ``scripts/eval_multiseed.py`` 严格一致：先按曲目聚合跨 5 个成功种子的逐曲均值（消除伪重复），
再跨曲汇报均值与相对 ``uniform_T1.0`` 的非参数配对检验（精确符号检验 ``p_sign``、置换检验 ``p_perm``、
Bootstrap 95% CI），同时给出与 ``human_ref`` 真曲基线的贴近度。

用法：
    python scripts/run_v5_decoding_sweep.py \\
        --ckpt runs/ft_pop909_t18_aug6/checkpoints/best.pt \\
        --data data/processed_v5_test18 --split test \\
        --seeds 1337,2024,3407,42,777 \\
        --out reports/v5_decoding_sweep_5seed
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_multiseed as em  # noqa: E402
from musicgen.config import SamplingConfig  # noqa: E402
from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.generate import load_generator  # noqa: E402
from musicgen.metrics.core import PieceFeatures, compute_metrics  # noqa: E402
from musicgen.midi_io import Note, Piece, TempoChange, TimeSignature  # noqa: E402


@dataclass(frozen=True)
class SweepConfig:
    label: str
    group: str
    temperature: float
    struct_temperature: Optional[float] = None
    graceful_stop: bool = False


DEFAULT_SWEEP_CONFIGS: Tuple[SweepConfig, ...] = (
    SweepConfig("uniform_T0.8", "global_temp", temperature=0.8),
    SweepConfig("uniform_T0.9", "global_temp", temperature=0.9),
    SweepConfig("uniform_T1.0", "global_temp", temperature=1.0),
    SweepConfig("uniform_T1.1", "global_temp", temperature=1.1),
    SweepConfig("uniform_T1.2", "global_temp", temperature=1.2),
    SweepConfig("struct0.85_note1.0", "token_type_temp", temperature=1.0, struct_temperature=0.85),
    SweepConfig("struct0.85_note1.05", "token_type_temp", temperature=1.05, struct_temperature=0.85),
    SweepConfig("struct0.85_note0.95", "token_type_temp", temperature=0.95, struct_temperature=0.85),
    SweepConfig(
        "struct0.85_note1.0_graceful",
        "token_type_temp",
        temperature=1.0,
        struct_temperature=0.85,
        graceful_stop=True,
    ),
)

SWEEP_METRICS: Tuple[str, ...] = em.CORE_METRICS + ("repetition_rate",)
SWEEP_METRIC_DIRECTIONS: Dict[str, Optional[bool]] = {
    **em.METRIC_DIRECTIONS,
    "repetition_rate": None,
}


def _window_repetition_rate(
    notes: Sequence[Note],
    *,
    seam_tick: int,
    window_ticks: int,
    ppq: int,
    signature: Tuple[int, int],
    bpm: float,
    steps_per_beat: int,
) -> float:
    picked = [n for n in notes if seam_tick <= n.start < seam_tick + window_ticks]
    if not picked:
        return float("nan")
    shifted = [
        Note(
            pitch=n.pitch,
            start=n.start - seam_tick,
            duration=max(1, min(n.duration, seam_tick + window_ticks - n.start)),
            velocity=n.velocity,
            channel=n.channel,
        )
        for n in picked
    ]
    us_per_beat = max(1, int(round(60_000_000.0 / max(1e-6, float(bpm)))))
    win_piece = Piece(
        notes=shifted,
        ppq=ppq,
        tempos=[TempoChange(0, us_per_beat)],
        time_signatures=[TimeSignature(0, int(signature[0]), int(signature[1]))],
    )
    core = compute_metrics(PieceFeatures(win_piece, steps_per_beat=steps_per_beat))
    return float(core["repetition_rate"])


def _read_best_val_nll(ckpt_path: Path) -> Optional[float]:
    summary_path = ckpt_path.resolve().parents[1] / "run_summary.json"
    if not summary_path.is_file():
        return None
    try:
        blob = json.loads(summary_path.read_text(encoding="utf-8"))
        val = blob.get("best_val_nll")
        return float(val) if val is not None else None
    except Exception:
        return None


def render_sweep_markdown(report: Dict[str, Any]) -> str:
    meta = report["meta"]
    human = report["human_ref"]
    configs = report["configs"]
    baseline = meta["reference_config"]

    lines = [
        "# v5 冻结权重 5 种子解码温度与 Token-Type 温度消融报告",
        "",
        "## 实验配置",
        "",
        f"- Checkpoint：`{meta['checkpoint']}`（SHA256-12=`{meta['checkpoint_sha256_12']}`，"
        f"参数量=`{meta['params']:,}`"
        + (f"，冻结 `best_val_nll={meta['best_val_nll']:.4f}`" if meta.get("best_val_nll") is not None else "")
        + "）",
        f"- 数据目录：`{meta['data']}`（split=`{meta['split']}`，曲目数=`{meta['n_pieces']}`）",
        f"- 随机种子：`{meta['seeds']}`（每组配置 `{meta['n_pieces'] * len(meta['seeds'])}` 次自由解码，统计均按**逐曲跨种子均值**聚合，消除伪重复）",
        f"- 公共采样超参：`top_k={meta['sampling_base']['top_k']}`, `top_p={meta['sampling_base']['top_p']}`, "
        f"`rep_pen={meta['sampling_base']['repetition_penalty']}` (win={meta['sampling_base']['repetition_window']}), "
        f"`constrained=True`, `graceful_ratio={meta['graceful_ratio']}`",
        "",
        "## 汇总表（逐曲 5 种子均值 → 跨曲均值）",
        "",
        "| 配置 | 分组 | T | T_struct | graceful | 覆盖率 | 完整小节收尾 | notes/bar | in_key ↑ | clash ↓ | pc_ent | groove | rep_rate | seam \\|log2\\| ↓ | pc_js ↓ |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **human_ref (真曲)** | ref | - | - | - | - | - "
        f"| {em._fmt(human['notes_per_bar']['mean'], 3)} "
        f"| {em._fmt(human['in_key_ratio']['mean'], 3)} "
        f"| {em._fmt(human['clash_rate']['mean'], 4)} "
        f"| {em._fmt(human['pitch_class_entropy']['mean'], 3)} "
        f"| {em._fmt(human['groove_consistency']['mean'], 3)} "
        f"| {em._fmt(human['repetition_rate']['mean'], 4)} "
        f"| {em._fmt(human['seam_abs_log2_density']['mean'], 3)} "
        f"| {em._fmt(human['prompt_cont_pc_js']['mean'], 3)} |",
    ]

    for entry in configs:
        pps = entry["per_piece_summary"]
        cov = entry["coverage"]
        end = entry["endings"]
        ts_str = "-" if entry["struct_temperature"] is None else f"{entry['struct_temperature']:.2f}"
        g_str = "yes" if entry["graceful_stop"] else "no"
        lines.append(
            f"| {entry['label']} | {entry['group']} | {entry['temperature']:.2f} | {ts_str} | {g_str} "
            f"| {cov['n_covered']}/{cov['n_trials']} ({cov['coverage_rate']*100:.1f}%) "
            f"| {end['clean_bar_endings']}/{end['n_trials']} ({end['clean_bar_ending_rate']*100:.1f}%) "
            f"| {em._fmt(pps['notes_per_bar']['mean'], 3)} "
            f"| {em._fmt(pps['in_key_ratio']['mean'], 3)} "
            f"| {em._fmt(pps['clash_rate']['mean'], 4)} "
            f"| {em._fmt(pps['pitch_class_entropy']['mean'], 3)} "
            f"| {em._fmt(pps['groove_consistency']['mean'], 3)} "
            f"| {em._fmt(pps['repetition_rate']['mean'], 4)} "
            f"| {em._fmt(pps['seam_abs_log2_density']['mean'], 3)} "
            f"| {em._fmt(pps['prompt_cont_pc_js']['mean'], 3)} |"
        )

    paired = report.get("paired_vs_baseline", {})
    if paired:
        lines += [
            "",
            f"## 逐曲配对检验（各解码配置 vs `{baseline}`，N={meta['n_pieces']} 曲）",
            "",
            "| 配置 | Δ in_key (p_perm / W-L-T) | Δ clash (p_perm / W-L-T) | Δ pc_ent (p_perm) | Δ groove (p_perm) | Δ notes/bar (p_perm) | Δ pc_js (p_perm) |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, comp in paired.items():
            m = comp["metrics"]

            def _cell(key: str, digits: int = 4, show_wlt: bool = False) -> str:
                r = m[key]
                base = f"{em._fmt(r['mean_diff'], digits, signed=True)} (p={em._fmt(r['p_perm'], 4)}"
                if show_wlt:
                    return f"{base}, {r['wins']}/{r['losses']}/{r['ties']})"
                return f"{base})"

            lines.append(
                f"| {label} "
                f"| {_cell('in_key_ratio', 4, True)} "
                f"| {_cell('clash_rate', 4, True)} "
                f"| {_cell('pitch_class_entropy', 4)} "
                f"| {_cell('groove_consistency', 4)} "
                f"| {_cell('notes_per_bar', 3)} "
                f"| {_cell('prompt_cont_pc_js', 4)} |"
            )

    return "\n".join(lines) + "\n"


def run_decoding_sweep(
    *,
    ckpt_path: str | Path,
    data_dir: str | Path = "data/processed_v5_test18",
    split: str = "test",
    seeds: Sequence[int] = (1337, 2024, 3407, 42, 777),
    out_dir: str | Path = "reports/v5_decoding_sweep_5seed",
    configs: Sequence[SweepConfig] = DEFAULT_SWEEP_CONFIGS,
    n_limit: int = 0,
    prefix_seconds: float = 8.0,
    seconds: float = 12.0,
    prompt_tokens: int = 320,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.05,
    repetition_window: int = 64,
    graceful_ratio: float = 0.80,
    device: str = "auto",
    n_perm: int = 10_000,
    n_boot: int = 2000,
    stat_seed: int = 1337,
) -> Dict[str, Any]:
    ckpt = Path(ckpt_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"找不到 checkpoint：{ckpt}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = ProcessedData.load(data_dir)
    data_tokenizer = data.tokenizer()
    data_vocab = data_tokenizer.vocab
    steps_per_beat = int(data.tokenizer_config.get("steps_per_beat", 4))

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
        raise RuntimeError(f"split={split!r} 中没有可用曲目")

    # 补充 human_ref 的 repetition_rate
    for item in prepared:
        item["human_metrics"]["repetition_rate"] = _window_repetition_rate(
            item["source"].notes,
            seam_tick=item["seam_tick"],
            window_ticks=item["window_ticks"],
            ppq=item["source"].ppq,
            signature=item["signature"],
            bpm=item["bpm"],
            steps_per_beat=steps_per_beat,
        )

    generator = load_generator(ckpt, device)
    if list(data_vocab.tokens) != list(generator.vocab.tokens):
        raise SystemExit(
            f"模型词表（{len(generator.vocab)}）与数据词表（{len(data_vocab)}）不一致"
        )
    if int(generator.cfg.data.steps_per_beat) != steps_per_beat:
        raise SystemExit(
            f"模型 steps_per_beat={generator.cfg.data.steps_per_beat} "
            f"与数据 steps_per_beat={steps_per_beat} 不一致"
        )

    max_len = int(generator.cfg.model.max_seq_len)
    gen_device = next(generator.model.parameters()).device
    n_params = sum(p.numel() for p in generator.model.parameters())
    bar_id = data_vocab.id("Bar")
    piece_names = [p["name"] for p in prepared]
    human_by_piece = {p["name"]: p["human_metrics"] for p in prepared}

    trial_rows: List[Dict[str, Any]] = []
    per_piece_rows: List[Dict[str, Any]] = []
    config_piece_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
    config_summaries: List[Dict[str, Any]] = []

    for cfg_idx, scfg in enumerate(configs):
        cfg_t0 = time.time()
        sampling = SamplingConfig(
            temperature=float(scfg.temperature),
            struct_temperature=(
                None if scfg.struct_temperature is None else float(scfg.struct_temperature)
            ),
            top_k=int(top_k),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
            repetition_window=int(repetition_window),
            max_new_tokens=int(generator.cfg.sampling.max_new_tokens),
            constrained=True,
        )

        cfg_trials: List[Dict[str, Any]] = []
        for item in prepared:
            name = item["name"]
            cut = item["cut"]
            signature = item["signature"]
            bpm = item["bpm"]
            source = item["source"]
            tick_seconds = 60.0 / (max(1e-6, bpm) * max(1, source.ppq))
            human_m = item["human_metrics"]
            budget_tokens = max_len - len(cut.tokens) - 2
            stop_after = (
                min(budget_tokens - 1, max(64, int(round(budget_tokens * float(graceful_ratio)))))
                if (scfg.graceful_stop and budget_tokens > 65)
                else None
            )

            for seed in seeds:
                row: Dict[str, Any] = {
                    "config": scfg.label,
                    "group": scfg.group,
                    "temperature": float(scfg.temperature),
                    "struct_temperature": scfg.struct_temperature,
                    "graceful_stop": bool(scfg.graceful_stop),
                    "piece": name,
                    "seed": int(seed),
                    "generated_tokens": 0,
                    "elapsed_seconds": 0.0,
                    "merged_ok": False,
                    "covered_window": False,
                    "stopped_at_bar": False,
                    "clean_bar_ending": False,
                    "complete_note_ending": False,
                    "last_token_type": "",
                    "cover_seconds": 0.0,
                    "notes_in_window": 0,
                    "notes_per_bar": float("nan"),
                    "mean_duration_steps": float("nan"),
                    "in_key_ratio": float("nan"),
                    "pitch_class_entropy": float("nan"),
                    "clash_rate": float("nan"),
                    "groove_consistency": float("nan"),
                    "onset_polyphony": float("nan"),
                    "seam_abs_log2_density": float("nan"),
                    "prompt_cont_pc_js": float("nan"),
                    "repetition_rate": float("nan"),
                    "failure_reason": "",
                }

                if budget_tokens < 64:
                    row["failure_reason"] = f"prompt_too_long(budget={budget_tokens})"
                    cfg_trials.append(row)
                    continue

                t0 = time.time()
                generated = generator.generate_continuation(
                    prompt=cut.tokens,
                    n_tokens=budget_tokens,
                    sampling=sampling,
                    seed=int(seed),
                    eos=False,
                    first_token=bar_id,
                    stop_at_bar_after=stop_after,
                )
                elapsed = time.time() - t0
                max_possible_len = 1 + int(generator.last_run.get("n_tokens", budget_tokens))
                last_kind = data_vocab.token_types[int(generated[-1])] if generated else "empty"
                stopped_at_bar = bool(stop_after is not None and len(generated) < max_possible_len)
                clean_bar_ending = bool(stopped_at_bar or last_kind in ("bar", "eos"))
                complete_note_ending = bool(stopped_at_bar or last_kind in ("duration", "bar", "eos"))

                row["generated_tokens"] = len(generated)
                row["elapsed_seconds"] = round(elapsed, 3)
                row["stopped_at_bar"] = stopped_at_bar
                row["clean_bar_ending"] = clean_bar_ending
                row["complete_note_ending"] = complete_note_ending
                row["last_token_type"] = last_kind

                full = generator.full_piece(
                    cut.tokens,
                    generated,
                    name=f"{name}_{scfg.label}_s{seed}",
                    time_signature=signature,
                    bpm=bpm,
                )
                cont = generator.continuation_piece(
                    generated,
                    prompt_bars=cut.bars,
                    name=f"{name}_{scfg.label}_s{seed}_cont",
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
                    cfg_trials.append(row)
                    continue

                cont_end = max((n.start + n.duration for n in cont.notes), default=cut.end_tick)
                cover_ticks = max(0, cont_end - cut.end_tick)
                covered = bool(cover_ticks >= item["window_ticks"] - 1 and bool(cont.notes))
                row["covered_window"] = covered
                row["cover_seconds"] = round(cover_ticks * tick_seconds, 3)
                if not covered:
                    row["failure_reason"] = "short_continuation"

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
                metrics["repetition_rate"] = _window_repetition_rate(
                    full.notes,
                    seam_tick=item["seam_tick"],
                    window_ticks=item["window_ticks"],
                    ppq=source.ppq,
                    signature=signature,
                    bpm=bpm,
                    steps_per_beat=steps_per_beat,
                )
                row.update(metrics)
                cfg_trials.append(row)

        trial_rows.extend(cfg_trials)

        # 按曲目聚合跨 5 个成功种子的逐曲均值（消除伪重复）
        piece_map: Dict[str, Dict[str, Any]] = {}
        for name in piece_names:
            sub_all = [r for r in cfg_trials if r["piece"] == name]
            sub_ok = [r for r in sub_all if r["covered_window"]]
            hm = human_by_piece[name]

            def _mean_col(col: str) -> float:
                vals = [float(r[col]) for r in sub_ok if r[col] is not None and not math.isnan(float(r[col]))]
                return float(np.mean(vals)) if vals else float("nan")

            agg: Dict[str, Any] = {
                "config": scfg.label,
                "group": scfg.group,
                "temperature": float(scfg.temperature),
                "struct_temperature": scfg.struct_temperature,
                "graceful_stop": bool(scfg.graceful_stop),
                "piece": name,
                "n_seeds_total": len(sub_all),
                "n_seeds_covered": len(sub_ok),
                "coverage_rate": float(len(sub_ok) / max(1, len(sub_all))),
                "clean_bar_ending_rate": float(
                    sum(1 for r in sub_all if r["clean_bar_ending"]) / max(1, len(sub_all))
                ),
                "complete_note_ending_rate": float(
                    sum(1 for r in sub_all if r["complete_note_ending"]) / max(1, len(sub_all))
                ),
            }
            for col in list(SWEEP_METRICS) + ["onset_polyphony"]:
                agg[col] = _mean_col(col)
            for err_m in ("notes_per_bar", "seam_abs_log2_density", "groove_consistency", "mean_duration_steps", "pitch_class_entropy"):
                mv, hv = agg[err_m], hm[err_m]
                agg[f"abs_err_{err_m}"] = (
                    float("nan") if (math.isnan(float(mv)) or math.isnan(float(hv))) else abs(float(mv) - float(hv))
                )
            piece_map[name] = agg
            per_piece_rows.append(agg)

        config_piece_map[scfg.label] = piece_map
        cfg_ok = [r for r in cfg_trials if r["covered_window"]]
        m_pieces = [piece_map[name] for name in piece_names]
        clean_bar_count = sum(1 for r in cfg_trials if r["clean_bar_ending"])
        complete_note_count = sum(1 for r in cfg_trials if r["complete_note_ending"])
        cfg_elapsed = time.time() - cfg_t0

        per_piece_summary = {
            m: em.summarize_distribution([row[m] for row in m_pieces])
            for m in list(SWEEP_METRICS) + list(em.HUMAN_DIST_METRICS) + ["onset_polyphony"]
        }
        pooled_summary = {
            m: em.summarize_distribution([row[m] for row in cfg_ok])
            for m in list(SWEEP_METRICS) + ["onset_polyphony"]
        }

        config_summaries.append(
            {
                "label": scfg.label,
                "group": scfg.group,
                "temperature": float(scfg.temperature),
                "struct_temperature": scfg.struct_temperature,
                "graceful_stop": bool(scfg.graceful_stop),
                "elapsed_seconds": round(cfg_elapsed, 2),
                "coverage": {
                    "n_trials": len(cfg_trials),
                    "n_covered": len(cfg_ok),
                    "coverage_rate": round(float(len(cfg_ok) / max(1, len(cfg_trials))), 6),
                    "n_pieces_covered": sum(1 for row in m_pieces if row["n_seeds_covered"] > 0),
                },
                "endings": {
                    "n_trials": len(cfg_trials),
                    "clean_bar_endings": clean_bar_count,
                    "clean_bar_ending_rate": round(float(clean_bar_count / max(1, len(cfg_trials))), 6),
                    "complete_note_endings": complete_note_count,
                    "complete_note_ending_rate": round(float(complete_note_count / max(1, len(cfg_trials))), 6),
                },
                "per_piece_summary": per_piece_summary,
                "pooled_trial_summary": pooled_summary,
            }
        )

        print(
            f"[sweep {cfg_idx + 1}/{len(configs)}] {scfg.label:<28s} "
            f"cov={len(cfg_ok)}/{len(cfg_trials)} "
            f"clean_bar={clean_bar_count}/{len(cfg_trials)} "
            f"in_key={em._fmt(per_piece_summary['in_key_ratio']['mean'], 4)} "
            f"clash={em._fmt(per_piece_summary['clash_rate']['mean'], 4)} "
            f"groove={em._fmt(per_piece_summary['groove_consistency']['mean'], 4)} "
            f"npb={em._fmt(per_piece_summary['notes_per_bar']['mean'], 2)} "
            f"({cfg_elapsed:.1f}s)"
        )

    del generator
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    human_summary = {
        m: em.summarize_distribution([human_by_piece[name][m] for name in piece_names])
        for m in list(SWEEP_METRICS) + ["onset_polyphony"]
    }

    labels = [c.label for c in configs]
    ref_label = "uniform_T1.0" if "uniform_T1.0" in labels else labels[0]
    paired_vs_baseline: Dict[str, Any] = {}
    for c_idx, label in enumerate(labels):
        if label == ref_label:
            continue
        metrics_cmp: Dict[str, Any] = {}
        for m_idx, metric in enumerate(SWEEP_METRICS + em.HUMAN_DIST_METRICS):
            cand_vec = [config_piece_map[label][name][metric] for name in piece_names]
            base_vec = [config_piece_map[ref_label][name][metric] for name in piece_names]
            metrics_cmp[metric] = em.paired_compare_vectors(
                cand_vec,
                base_vec,
                higher_is_better=SWEEP_METRIC_DIRECTIONS.get(metric),
                n_perm=n_perm,
                n_boot=n_boot,
                seed=stat_seed + c_idx * 1000 + m_idx,
            )
        paired_vs_baseline[label] = {
            "candidate": label,
            "baseline": ref_label,
            "metrics": metrics_cmp,
        }

    report = em._clean_json(
        {
            "meta": {
                "checkpoint": str(ckpt),
                "checkpoint_sha256_12": em._sha12(ckpt),
                "params": int(n_params),
                "best_val_nll": _read_best_val_nll(ckpt),
                "data": str(data_dir),
                "split": split,
                "n_pieces": len(prepared),
                "piece_names": piece_names,
                "seeds": [int(s) for s in seeds],
                "prefix_seconds": float(prefix_seconds),
                "seconds": float(seconds),
                "prompt_tokens": int(prompt_tokens),
                "steps_per_beat": steps_per_beat,
                "graceful_ratio": float(graceful_ratio),
                "sampling_base": {
                    "top_k": int(top_k),
                    "top_p": float(top_p),
                    "repetition_penalty": float(repetition_penalty),
                    "repetition_window": int(repetition_window),
                    "constrained": True,
                },
                "reference_config": ref_label,
                "device": str(gen_device),
                "torch": torch.__version__,
                "code_hash": em._code_hash(),
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
            "human_ref": human_summary,
            "configs": config_summaries,
            "paired_vs_baseline": paired_vs_baseline,
        }
    )

    trial_fields = [
        "config",
        "group",
        "temperature",
        "struct_temperature",
        "graceful_stop",
        "piece",
        "seed",
        "generated_tokens",
        "elapsed_seconds",
        "merged_ok",
        "covered_window",
        "stopped_at_bar",
        "clean_bar_ending",
        "complete_note_ending",
        "last_token_type",
        "cover_seconds",
        "notes_in_window",
        "notes_per_bar",
        "mean_duration_steps",
        "in_key_ratio",
        "pitch_class_entropy",
        "clash_rate",
        "groove_consistency",
        "onset_polyphony",
        "seam_abs_log2_density",
        "prompt_cont_pc_js",
        "repetition_rate",
        "failure_reason",
    ]
    with (out / "per_trial.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=trial_fields)
        writer.writeheader()
        for row in trial_rows:
            writer.writerow({k: em._csv_val(row.get(k)) for k in trial_fields})

    piece_fields = [
        "config",
        "group",
        "temperature",
        "struct_temperature",
        "graceful_stop",
        "piece",
        "n_seeds_total",
        "n_seeds_covered",
        "coverage_rate",
        "clean_bar_ending_rate",
        "complete_note_ending_rate",
        "notes_per_bar",
        "mean_duration_steps",
        "in_key_ratio",
        "pitch_class_entropy",
        "clash_rate",
        "groove_consistency",
        "onset_polyphony",
        "seam_abs_log2_density",
        "prompt_cont_pc_js",
        "repetition_rate",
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

    (out / "multiseed_decoding_sweep.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    (out / "multiseed_decoding_sweep.md").write_text(render_sweep_markdown(report), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="5 种子温度扫描 + Token 类型温度解耦 + 优雅小节停机消融评测。"
    )
    parser.add_argument(
        "--ckpt",
        default="runs/ft_pop909_t18_aug6/checkpoints/best.pt",
        help="冻结模型 checkpoint 路径",
    )
    parser.add_argument("--data", default="data/processed_v5_test18", help="ProcessedData 目录")
    parser.add_argument("--split", default="test", help="评测划分（默认 test）")
    parser.add_argument("--seeds", default="1337,2024,3407,42,777", help="逗号分隔随机种子")
    parser.add_argument("--out", default="reports/v5_decoding_sweep_5seed", help="输出目录")
    parser.add_argument("--n", type=int, default=0, help="0=全量；>0 截断前 N 首用于调试")
    parser.add_argument("--prefix-seconds", type=float, default=8.0)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--prompt-tokens", type=int, default=320)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--repetition-window", type=int, default=64)
    parser.add_argument("--graceful-ratio", type=float, default=0.80)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-perm", type=int, default=10_000)
    parser.add_argument("--n-boot", type=int, default=2000)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    seeds = em.parse_seeds(args.seeds)
    report = run_decoding_sweep(
        ckpt_path=args.ckpt,
        data_dir=args.data,
        split=args.split,
        seeds=seeds,
        out_dir=args.out,
        n_limit=args.n,
        prefix_seconds=args.prefix_seconds,
        seconds=args.seconds,
        prompt_tokens=args.prompt_tokens,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        repetition_window=args.repetition_window,
        graceful_ratio=args.graceful_ratio,
        device=args.device,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
    )
    print(
        f"[ok] 5 种子解码消融完成：{len(report['configs'])} 配置 × "
        f"{report['meta']['n_pieces']} 曲 × {len(seeds)} 种子 -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
