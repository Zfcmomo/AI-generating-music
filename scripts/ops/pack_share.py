"""把一个试听页打成一个可以直接发给同学的 zip（或单文件 HTML）。

    python scripts/ops/pack_share.py --src reports/ab_v2_class --zip reports/ab_v2_class.zip
    python scripts/ops/pack_share.py --src reports/ab_v2_class --single reports/ab_v2_class_单文件.html

两种分发方式：

- ``--zip``：解压后双击 ``index.html`` 就能听；微信/QQ/网盘都能传；
- ``--single``：把音频 base64 内联进一个 HTML，**一个文件**即可，但体积会胀 37%。

zip 内部用正斜杠路径（PowerShell 的 ``Compress-Archive`` 会写反斜杠，
在 macOS/Linux 上解压会变成一整个怪文件名的文件）。
"""

from __future__ import annotations

import argparse
import base64
import shutil
import zipfile
from pathlib import Path


def make_zip(src: Path, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(src.rglob("*")):
            if not path.is_file():
                continue
            archive.write(path, path.relative_to(src).as_posix())
    return out


def make_single(src: Path, out: Path) -> Path:
    html = (src / "index.html").read_text(encoding="utf-8")
    for wav in sorted((src / "clips").glob("*.wav")):
        payload = base64.b64encode(wav.read_bytes()).decode("ascii")
        html = html.replace(f"clips/{wav.name}", f"data:audio/wav;base64,{payload}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--zip", default=None)
    parser.add_argument("--single", default=None)
    args = parser.parse_args()

    src = Path(args.src)
    if not (src / "index.html").exists():
        raise SystemExit(f"[x] {src}/index.html 不存在")
    clips = sum(1 for _ in (src / "clips").glob("*.wav"))
    print(f"[info] {src}: {clips} 段音频")

    if args.zip:
        path = make_zip(src, Path(args.zip))
        print(f"[ok] zip → {path}  ({path.stat().st_size/1024/1024:.1f} MB)")
    if args.single:
        path = make_single(src, Path(args.single))
        print(f"[ok] 单文件 → {path}  ({path.stat().st_size/1024/1024:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
