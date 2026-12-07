"""评估入口：生成 → 指标 → 与参考集/基线对比 → 报告。

    python scripts/evaluate.py --checkpoint runs/remi_small/checkpoints/best.pt --out reports/remi

对比口径（重要，写进报告里）：
从上位（test 集）每首曲子的第 ``--prompt`` 个 token 处切开，模型与基线都续写
``--tokens`` 个 token；参考集是同一首曲子的**同长度后续片段**。
因此三者长度、风格、音域都可比，差值才有意义。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.baselines import make_baseline  # noqa: E402
from musicgen.config import SamplingConfig  # noqa: E402
from musicgen.dataset import ProcessedData, build_dataloaders  # noqa: E402
from musicgen.generate import load_generator  # noqa: E402
from musicgen.metrics import (  # noqa: E402
    check_alerts,
    compare,
    distribution_comparison,
    summarize,
    to_markdown,
)
from musicgen.midi_io import write_smf  # noqa: E402
from musicgen.plots import metric_bars, piano_roll_compare  # noqa: E402
from musicgen.train import evaluate_loss  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--n", type=int, default=0, help="评估曲目数（默认全部 test 曲目）")
    parser.add_argument("--tokens", type=int, default=896)
    parser.add_argument("--prompt", type=int, default=128)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--baselines", default="random,unigram,markov")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    generator = load_generator(args.checkpoint)
    cfg = generator.cfg
    out_dir = Path(args.out or Path(cfg.run.out_dir) / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = out_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    data = ProcessedData.load(args.data or cfg.data.processed_dir)
    test_names = data.splits.get("test") or data.splits.get("val") or list(data.tokens)
    if args.n:
        test_names = test_names[: args.n]
    tokenizer = data.tokenizer()

    sampling = cfg.sampling
    if args.temperature is not None:
        sampling.temperature = args.temperature
    if args.top_k is not None:
        sampling.top_k = args.top_k
    if args.top_p is not None:
        sampling.top_p = args.top_p
    sampling.constrained = True if sampling.constrained is None else sampling.constrained

    print(f"[eval] checkpoint={args.checkpoint}")
    print(f"[eval] {len(test_names)} 首 test 曲目，prompt={args.prompt} tokens，续写={args.tokens} tokens")
    device = next(generator.model.parameters()).device

    # ---- 参考集与生成集 -------------------------------------------------
    # 片段解码必须带上原曲的拍号与速度，否则 2/4、12/8、3/4 的曲子会被当成 4/4，
    # 小节长度与所有按小节的指标都会错。
    def piece_meter(name: str) -> tuple:
        piece = data.pieces.get(name)
        if piece is None or not piece.time_signatures:
            return (4, 4), 120.0
        sig = piece.time_signatures[0]
        bpm = piece.tempo_bpm_at(0)
        return (sig.numerator, sig.denominator), bpm

    references = []
    prompts: List[Tuple[str, List[int]]] = []
    for name in test_names:
        tokens = data.tokens[name]
        signature, bpm = piece_meter(name)
        prompts.append((name, tokens[: args.prompt]))
        excerpt = tokens[args.prompt : args.prompt + args.tokens]
        references.append(
            tokenizer.decode(
                excerpt, name=f"ref_{name}", time_signature=signature, default_bpm=bpm
            )
        )
    write_ref = sample_dir / "reference"
    write_ref.mkdir(exist_ok=True)
    for name, piece in zip(test_names, references):
        write_smf(piece, write_ref / f"{name}.mid")

    sets: Dict[str, List] = {}
    token_sets: Dict[str, List[List[int]]] = {}

    started = time.time()
    model_pieces = []
    model_tokens = []
    for index, (name, prompt) in enumerate(prompts):
        tokens = generator.generate_continuation(
            prompt=prompt, n_tokens=args.tokens, sampling=sampling, seed=args.seed + index
        )
        model_tokens.append(tokens)
        signature, bpm = piece_meter(name)
        model_pieces.append(
            generator.to_piece(
                tokens, name=f"model_{name}", time_signature=signature, bpm=bpm
            )
        )
    sets["model"] = model_pieces
    token_sets["model"] = model_tokens
    gen_seconds = time.time() - started
    print(f"[eval] model: {len(model_pieces)} 段，{gen_seconds:.1f}s，"
          f"{sum(len(t) for t in model_tokens)} tokens")

    baseline_names = [b for b in (args.baselines or "").split(",") if b]
    for baseline_name in baseline_names:
        baseline = make_baseline(baseline_name)
        if baseline.needs_training:
            baseline.fit([data.tokens[n] for n in data.splits.get("train", [])])
        pieces = []
        tokens_list = []
        for index, (name, prompt) in enumerate(prompts):
            tokens = baseline.generate(
                tokenizer.vocab,
                n_tokens=args.tokens,
                sampling=sampling,
                device=device,
                prompt=prompt,
                seed=args.seed + index,
            )
            tokens_list.append(tokens[len(prompt) + 1 :])
            signature, bpm = piece_meter(name)
            pieces.append(
                tokenizer.decode(
                    tokens_list[-1],
                    name=f"{baseline_name}_{name}",
                    time_signature=signature,
                    default_bpm=bpm,
                )
            )
        sets[baseline_name] = pieces
        token_sets[baseline_name] = tokens_list
        print(f"[eval] baseline {baseline_name}: {sum(len(t) for t in tokens_list)} tokens")

    for method, pieces in sets.items():
        folder = sample_dir / method
        folder.mkdir(exist_ok=True)
        for name, piece in zip(test_names, pieces):
            write_smf(piece, folder / f"{name}.mid")

    # ---- 指标 -----------------------------------------------------------
    reports = {"reference": summarize(references, "reference", cfg.eval.n_gram)}
    for method, pieces in sets.items():
        reports[method] = summarize(pieces, method, cfg.eval.n_gram)

    comparisons = {
        method: compare(reports[method], reports["reference"], bootstrap=args.bootstrap, seed=args.seed)
        for method in sets
    }
    distribution = distribution_comparison(sets["model"], references)
    alerts = check_alerts(reports["model"])

    # ---- 测试集似然 -----------------------------------------------------
    test_metrics = {}
    try:
        loaders = build_dataloaders(cfg, data)
        if "test" in loaders:
            test_metrics = evaluate_loss(
                generator.model,
                loaders["test"],
                device=device,
                amp=cfg.train.amp,
                max_batches=cfg.train.eval_batches,
            )
            test_metrics = {k: round(v, 4) for k, v in test_metrics.items()}
    except Exception as exc:  # 评估似然失败不应让整份报告失败
        test_metrics = {"error": repr(exc)}

    head = {
        "checkpoint": str(args.checkpoint),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_pieces": len(test_names),
        "prompt_tokens": args.prompt,
        "generated_tokens": args.tokens,
        "sampling": {
            "temperature": sampling.temperature,
            "top_k": sampling.top_k,
            "top_p": sampling.top_p,
            "repetition_penalty": sampling.repetition_penalty,
            "constrained": sampling.constrained,
        },
        "model": {
            "arch": cfg.model.arch,
            "params": sum(p.numel() for p in generator.model.parameters()),
            "layers": cfg.model.n_layers,
            "d_model": cfg.model.d_model,
            "tokenizer": tokenizer.name,
            "vocab_size": len(tokenizer.vocab),
        },
        "test_likelihood": test_metrics,
        "generation_seconds": round(gen_seconds, 1),
    }

    def metric_map(report):
        return {name: round(report.mean(name), 4) for name in report.metric_names()}

    payload = {
        "head": head,
        "sets": {name: metric_map(report) for name, report in reports.items()},
        "keys": {name: report.keys for name, report in reports.items()},
        "comparison": comparisons,
        "distribution": distribution,
        "alerts": alerts,
        "per_piece": {
            name: [{k: round(v, 4) for k, v in row.items()} for row in report.per_piece]
            for name, report in reports.items()
        },
    }
    (out_dir / "report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- Markdown 报告 --------------------------------------------------
    lines = ["# 评估报告\n"]
    lines.append(f"- checkpoint: `{args.checkpoint}`")
    lines.append(
        f"- 模型: {head['model']['arch']} / {head['model']['params'] / 1e6:.2f}M 参数 / "
        f"{head['model']['layers']} 层 / d={head['model']['d_model']} / "
        f"{head['model']['tokenizer']} 词表 {head['model']['vocab_size']}"
    )
    if "nll" in test_metrics:
        lines.append(
            f"- test 集似然: NLL {test_metrics['nll']} / PPL {test_metrics['perplexity']}"
        )
    lines.append(
        f"- 评估规模: {len(test_names)} 首 test 曲目，prompt={args.prompt} tokens，"
        f"续写 {args.tokens} tokens，采样 {head['sampling']}"
    )
    lines.append("\n## 1. 与参考集对比（95% bootstrap CI）\n")
    lines.append(to_markdown(comparisons["model"], "model vs reference"))
    lines.append("\n## 2. 基线对比（均值）\n")
    methods = list(sets)
    header = "| 指标 | 参考 | " + " | ".join(methods) + " |"
    sep = "|---" * (len(methods) + 2) + "|"
    lines.append(header)
    lines.append(sep)
    for metric in reports["reference"].metric_names():
        cells = [f"{reports['reference'].mean(metric):.3f}"]
        for method in methods:
            cells.append(f"{reports[method].mean(metric):.3f}")
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    lines.append("\n## 3. 分布距离（生成集 vs 参考集）\n")
    lines.append("| 指标 | 值 |\n|---|---|")
    for key, value in distribution.items():
        lines.append(f"| {key} | {value} |")
    lines.append("\n## 4. 调性分布\n")
    for name, keys in payload["keys"].items():
        top = list(keys.items())[:5]
        lines.append(f"- {name}: " + ", ".join(f"{k}×{v}" for k, v in top))
    lines.append("\n## 5. 失效告警\n")
    lines.append("\n".join(f"- ⚠️ {a}" for a in alerts) if alerts else "- 无")
    lines.append("\n## 6. 复现\n")
    lines.append("```bash")
    lines.append(f"python scripts/evaluate.py --checkpoint {args.checkpoint} --out {out_dir}")
    lines.append("```")

    if not args.no_plots:
        try:
            figure = piano_roll_compare(
                [
                    (f"reference: {test_names[0]}", references[0]),
                    (f"model: {test_names[0]}", sets["model"][0]),
                ],
                out_dir / "pianoroll_compare.png",
                max_bars=24,
            )
            metric_bars(
                {name: metric_map(report) for name, report in reports.items()},
                out_dir / "metric_bars.png",
            )
            lines.append(f"\n## 7. 图\n")
            lines.append(f"![piano roll]({figure.name})")
            lines.append(f"![metrics](metric_bars.png)")
        except Exception as exc:
            lines.append(f"\n（绘图失败：{exc}）")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[ok] 报告 → {out_dir / 'report.md'}")
    if alerts:
        print("[!] 告警：")
        for alert in alerts:
            print("   -", alert)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
