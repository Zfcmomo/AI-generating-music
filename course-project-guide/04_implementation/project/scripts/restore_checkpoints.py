"""Restore and verify the two original v4 checkpoints from their GitHub parts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "assets" / "checkpoint_parts"


def fingerprint(path: Path) -> str:
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def restore(record: dict) -> None:
    name = record["name"]
    target = ROOT / "runs" / name / "checkpoints" / "best.pt"
    if target.exists():
        if target.stat().st_size != record["bytes"] or fingerprint(target) != record["sha256"]:
            raise SystemExit(f"{target} exists with different contents. Move it aside first.")
        print(f"{name}: existing checkpoint verified")
        return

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


def main() -> None:
    records = json.loads((PARTS / "manifest.json").read_text(encoding="utf8"))
    for record in records:
        restore(record)


if __name__ == "__main__":
    main()
