"""生成入口：从一个 checkpoint 采样并写出 MIDI。

    # 从 test 集某首曲子的开头续写（默认）
    python scripts/generate.py --checkpoint runs/remi_small/checkpoints/best.pt --n 4 --tokens 768

    # 无条件生成
    python scripts/generate.py --checkpoint ... --no-prompt

    # 调参对比：更热的采样
    python scripts/generate.py --checkpoint ... --temperature 1.2 --top-k 20 --rep-penalty 1.1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from musicgen.config import load_config  # noqa: E402
from musicgen.dataset import ProcessedData  # noqa: E402
from musicgen.generate import load_generator  # noqa: E402
from musicgen.midi_io import write_smf  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None, help="默认写到 run 目录下 samples/")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=None, help="新生成 token 数")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--no-prompt", action="store_true", help="无条件生成")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--rep-penalty", type=float, default=None)
    parser.add_argument("--no-constraint", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default=None, help="processed 数据目录（用于取 prompt）")
    args = parser.parse_args()

    generator = load_generator(args.checkpoint)
    cfg = generator.cfg
    out_dir = Path(args.out or Path(cfg.run.out_dir) / "samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    sampling = cfg.sampling
    if args.temperature is not None:
        sampling.temperature = args.temperature
    if args.top_k is not None:
        sampling.top_k = args.top_k
    if args.top_p is not None:
        sampling.top_p = args.top_p
    if args.rep_penalty is not None:
        sampling.repetition_penalty = args.rep_penalty
    if args.no_constraint:
        sampling.constrained = False
    n_tokens = args.tokens or sampling.max_new_tokens

    prompts = []
    if not args.no_prompt:
        data_dir = args.data or cfg.data.processed_dir
        data = ProcessedData.load(data_dir)
        names = data.splits.get("test") or data.splits.get("val") or list(data.tokens)
        for i in range(args.n):
            name = names[i % len(names)]
            prompts.append((name, data.tokens[name][: args.prompt_tokens]))
    else:
        prompts = [("unconditioned", []) for _ in range(args.n)]

    manifest = []
    for index, (name, prompt) in enumerate(prompts):
        tokens = generator.generate(
            prompt=prompt, n_tokens=n_tokens, sampling=sampling, seed=args.seed + index
        )
        piece = generator.to_piece(tokens, name=f"{name}_seed{args.seed + index}")
        path = write_smf(piece, out_dir / f"{index:02d}_{name}.mid")
        manifest.append(
            {
                "file": path.name,
                "prompt_from": name,
                "tokens": len(tokens),
                "notes": len(piece.notes),
                "duration_sec": round(
                    piece.duration_ticks / piece.ppq * 60 / (60_000_000 / piece.tempos[0].us_per_quarter), 1
                ),
                "sampling": {
                    "temperature": sampling.temperature,
                    "top_k": sampling.top_k,
                    "top_p": sampling.top_p,
                    "repetition_penalty": sampling.repetition_penalty,
                    "constrained": sampling.constrained,
                },
            }
        )
        print(f"[{index:02d}] {path}  notes={len(piece.notes)} tokens={len(tokens)}")
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[ok] {len(manifest)} 个样本 → {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
