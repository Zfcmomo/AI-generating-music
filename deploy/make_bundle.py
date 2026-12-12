"""打包上传 ModelArts 的 bundle（zip）。

为什么不用 PowerShell 的 Compress-Archive：
    Windows PowerShell 5.1 写出的 zip 条目用反斜杠分隔（``deploy\\run_all.sh``），
    Linux 上 unzip 会解出一个文件名里带反斜杠的怪文件，脚本根本跑不起来。
    Python 的 zipfile 始终写 ``/``，同时能顺手把 .sh 转成 LF 并剔除 __pycache__。

用法：
    python deploy/make_bundle.py
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "deploy" / "ai-music-pop909-bundle.zip"

BASE_ITEMS = [
    "src",
    "scripts",
    "configs",
    "tests",
    "requirements.txt",
    "Classical Piano Midi Music/midi_songs",
    "data/processed",
    "data/processed_v5_test18",
    "deploy/run_pop909.sh",
    "deploy/README.md",
]

POP909_ITEMS = [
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
]

T4_EXTRA_ITEMS = [
    *POP909_ITEMS,
    "deploy/run_t4_extra.sh",
    "runs/ft_pop909_t18_aug6/checkpoints/best.pt",
]

ITEMS = POP909_ITEMS

SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", "musicgen.egg-info"}
SKIP_SUFFIX = {".pyc", ".pyo"}
# POP909 的 pieces.json 体积较大，预训练阶段用不到（预训练不导出参考 MIDI）
SKIP_RELATIVE = {
    "data/processed_pop909/pieces.json",
}


def iter_files(path: Path):
    if path.is_file():
        yield path
        return
    for child in sorted(path.rglob("*")):
        if child.is_dir():
            continue
        if SKIP_DIRS & set(child.parts):
            continue
        if child.suffix in SKIP_SUFFIX:
            continue
        if child.relative_to(ROOT).as_posix() in SKIP_RELATIVE:
            continue
        yield child


def main() -> int:
    parser = argparse.ArgumentParser(description="打包上传 ModelArts 的 zip bundle。")
    parser.add_argument(
        "--target-only",
        action="store_true",
        help="仅打包 92 首目标域与代码（跳过 data/processed_pop909，适合仅跑目标域微调或评测）",
    )
    parser.add_argument(
        "--pop909",
        action="store_true",
        help="打包 POP909 预训练 + VGM-92 双切分云端实验包（默认模式，输出 deploy/ai-music-pop909-bundle.zip）",
    )
    parser.add_argument(
        "--t4-extra",
        action="store_true",
        help="打包 ModelArts T4 一体化附加实验包（POP909 + run_t4_extra.sh + ft_pop909_t18_aug6 best.pt，输出 deploy/ai-music-t4-extra-bundle.zip）",
    )
    parser.add_argument("--out", default=None, help="自定义输出 zip 路径")
    args = parser.parse_args()

    mode_count = sum(bool(x) for x in (args.target_only, args.pop909, args.t4_extra))
    if mode_count > 1:
        parser.error("--target-only、--pop909 与 --t4-extra 至多只能指定一个")

    if args.target_only:
        items = list(BASE_ITEMS)
        default_name = "ai-music-target-bundle.zip"
    elif args.t4_extra:
        items = list(T4_EXTRA_ITEMS)
        if (ROOT / "runs/ft_pop909_t18_aug6/run_summary.json").is_file():
            items.append("runs/ft_pop909_t18_aug6/run_summary.json")
        default_name = "ai-music-t4-extra-bundle.zip"
    else:
        items = list(POP909_ITEMS)
        default_name = "ai-music-pop909-bundle.zip"

    dest = Path(args.out) if args.out else (ROOT / "deploy" / default_name)

    missing = [item for item in items if not (ROOT / item).exists()]
    if missing:
        print(f"[x] 缺少打包项: {missing}")
        return 1

    if dest.exists():
        dest.unlink()

    total = 0
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in items:
            base = ROOT / item
            for file in iter_files(base):
                arcname = file.relative_to(ROOT).as_posix()
                if file.suffix == ".sh":
                    # Linux 上 bash 不能带 CRLF
                    data = file.read_bytes().replace(b"\r\n", b"\n")
                    if b"\r" in data:
                        print(f"[!] {arcname} 仍含 CR 字节")
                        return 1
                    info = zipfile.ZipInfo(arcname)
                    info.external_attr = 0o755 << 16  # 可执行位
                    info.compress_type = zipfile.ZIP_DEFLATED
                    zf.writestr(info, data)
                else:
                    zf.write(file, arcname)
                total += 1

    size_mb = dest.stat().st_size / 1e6
    midi_count = len(list((ROOT / "Classical Piano Midi Music" / "midi_songs").glob("*.mid")))
    print(f"[ok] {dest}  ({size_mb:.2f} MB, {total} 个文件, {midi_count} 首 MIDI)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
