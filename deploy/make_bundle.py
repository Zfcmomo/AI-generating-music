"""打包上传 ModelArts 的 bundle（zip）。

为什么不用 PowerShell 的 Compress-Archive：
    Windows PowerShell 5.1 写出的 zip 条目用反斜杠分隔（``deploy\\run_all.sh``），
    Linux 上 unzip 会解出一个文件名里带反斜杠的怪文件，脚本根本跑不起来。
    Python 的 zipfile 始终写 ``/``，同时能顺手把 .sh 转成 LF 并剔除 __pycache__。

用法：
    python deploy/make_bundle.py
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "deploy" / "ai-music-bundle.zip"

ITEMS = [
    "src",
    "scripts",
    "configs",
    "tests",
    "requirements.txt",
    "Classical Piano Midi Music/midi_songs",
    "data/processed",
    "data/processed_tsd",
    "data/processed_maestro",
    "deploy/run_all.sh",
    "deploy/run_pretrain.sh",
    "deploy/README.md",
]

SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git"}
SKIP_SUFFIX = {".pyc", ".pyo"}
# MAESTRO 的 pieces.json 有 174MB，评估时用不到（预训练不导出参考 MIDI）
SKIP_RELATIVE = {"data/processed_maestro/pieces.json"}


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
    missing = [item for item in ITEMS if not (ROOT / item).exists()]
    if missing:
        print(f"[x] 缺少打包项: {missing}")
        return 1

    if DEST.exists():
        DEST.unlink()

    total = 0
    with zipfile.ZipFile(DEST, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in ITEMS:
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

    size_mb = DEST.stat().st_size / 1e6
    midi_count = len(list((ROOT / "Classical Piano Midi Music" / "midi_songs").glob("*.mid")))
    print(f"[ok] {DEST}  ({size_mb:.2f} MB, {total} 个文件, {midi_count} 首 MIDI)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
