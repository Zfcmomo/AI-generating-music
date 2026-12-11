"""Restore and verify the v5 POP909 checkpoints from local parts or a Release URL.

Defaults to assembling the split files under ``assets/checkpoint_parts/<name>/``.
If a checkpoint has no local parts, pass ``--release-url`` (or set
``MUSICGEN_CHECKPOINT_URL``) to download ``<base_url>/<name>_best.pt`` and verify
it against ``manifest.json`` before moving it into ``runs/<name>/checkpoints/``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "assets" / "checkpoint_parts"
DEFAULT_RELEASE_URL = os.environ.get("MUSICGEN_CHECKPOINT_URL", "")


def fingerprint(path: Path) -> str:
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_path(record: dict) -> Path:
    return ROOT / "runs" / record["name"] / "checkpoints" / "best.pt"


def verify_existing(record: dict) -> bool:
    """Verify an existing checkpoint without downloading or assembling anything."""
    target = checkpoint_path(record)
    name = record["name"]
    if not target.exists():
        print(f"{name}: missing checkpoint at {target} (verify-only, nothing restored)")
        return False
    if target.stat().st_size != record["bytes"] or fingerprint(target) != record["sha256"]:
        print(f"{name}: existing checkpoint failed size/SHA-256 verification: {target}")
        return False
    print(f"{name}: existing checkpoint verified")
    return True


def local_parts_ready(record: dict) -> bool:
    name = record["name"]
    parts_dir = PARTS / name
    filenames = record.get("parts") or []
    return bool(filenames) and all((parts_dir / filename).is_file() for filename in filenames)


def restore_from_parts(record: dict) -> None:
    name = record["name"]
    target = checkpoint_path(record)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        candidate = Path(directory) / "best.pt"
        with candidate.open("wb") as output:
            for filename in record["parts"]:
                with (PARTS / name / filename).open("rb") as part:
                    shutil.copyfileobj(part, output)
        if candidate.stat().st_size != record["bytes"] or fingerprint(candidate) != record["sha256"]:
            raise SystemExit(f"{name}: checksum mismatch. Re-fetch the branch and try again.")
        candidate.replace(target)

    print(f"{name}: restored {record['bytes']} bytes and verified SHA-256")


def download_from_release(record: dict, release_url: str) -> None:
    """Stream ``<release_url>/<name>_best.pt`` to a temp file, verify, then move it in."""
    name = record["name"]
    target = checkpoint_path(record)
    url = f"{release_url.rstrip('/')}/{name}_best.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"{name}: downloading {url}")

    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        candidate = Path(directory) / "best.pt"
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                content_length = response.headers.get("Content-Length")
                if content_length is not None and int(content_length) != record["bytes"]:
                    raise SystemExit(
                        f"{name}: server reports {content_length} bytes, expected {record['bytes']}."
                    )
                with candidate.open("wb") as output:
                    shutil.copyfileobj(response, output)
        except urllib.error.HTTPError as error:
            raise SystemExit(
                f"{name}: download failed with HTTP {error.code} for {url}\n"
                "Check the release tag and that the asset is named "
                f"'{name}_best.pt'."
            )
        except urllib.error.URLError as error:
            raise SystemExit(f"{name}: download failed for {url}: {error.reason}")

        size = candidate.stat().st_size
        if size != record["bytes"]:
            raise SystemExit(
                f"{name}: downloaded {size} bytes, expected {record['bytes']}. "
                "The release asset is incomplete or for a different build."
            )
        digest = fingerprint(candidate)
        if digest != record["sha256"]:
            raise SystemExit(
                f"{name}: SHA-256 mismatch after download.\n"
                f"  expected {record['sha256']}\n  actual   {digest}"
            )
        candidate.replace(target)

    print(f"{name}: downloaded {record['bytes']} bytes and verified SHA-256")


def no_source_message(record: dict) -> str:
    name = record["name"]
    return (
        f"{name}: 本地缺少 best.pt，也没有可用的分片（{PARTS / name}），"
        "且未提供 --release-url / MUSICGEN_CHECKPOINT_URL。\n"
        f"  Local checkpoint and local parts are both unavailable for '{name}', "
        "and no release URL was provided.\n"
        "  65 MB 的模型权重不进入 Git 历史，避免仓库膨胀；它们通过分片或 Release 提供。\n"
        "  The 65 MB model weights are intentionally kept out of Git history and are "
        "served from split parts or a GitHub Release.\n"
        "  解决方式 / How to fix:\n"
        "    python scripts/restore_checkpoints.py --release-url "
        "https://github.com/Zfcmomo/AI-generating-music/releases/download/v5-checkpoints\n"
        "    或先设置环境变量 MUSICGEN_CHECKPOINT_URL 再重跑。\n"
        "    (or set the MUSICGEN_CHECKPOINT_URL environment variable and re-run)\n"
        "  也可以从头训练 / Or retrain from scratch:\n"
        "    python scripts/train.py --config configs/remi_small_test18.yaml"
    )


def restore(record: dict, release_url: str, verify_only: bool) -> bool:
    name = record["name"]
    target = checkpoint_path(record)

    if verify_only:
        return verify_existing(record)

    if target.exists():
        if target.stat().st_size != record["bytes"] or fingerprint(target) != record["sha256"]:
            raise SystemExit(f"{target} exists with different contents. Move it aside first.")
        print(f"{name}: existing checkpoint verified")
        return True

    if local_parts_ready(record):
        restore_from_parts(record)
        return True

    if release_url:
        download_from_release(record, release_url)
        return True

    print(no_source_message(record))
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Restore/verify v5 POP909 checkpoints from local parts or a Release URL."
    )
    parser.add_argument(
        "--release-url",
        default=DEFAULT_RELEASE_URL,
        help=(
            "Base URL containing <name>_best.pt assets, e.g. "
            "https://github.com/Zfcmomo/AI-generating-music/releases/download/v5-checkpoints. "
            "Defaults to the MUSICGEN_CHECKPOINT_URL environment variable."
        ),
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing checkpoints; do not download or assemble.",
    )
    args = parser.parse_args(argv)

    records = json.loads((PARTS / "manifest.json").read_text(encoding="utf8"))
    results = [restore(record, args.release_url.strip(), args.verify_only) for record in records]

    if not all(results):
        print(
            "\n没有恢复全部 checkpoint。请按上面的提示提供 --release-url，"
            "或先运行 scripts/train.py 重新训练。\n"
            "Not all checkpoints were restored; see the instructions above."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
