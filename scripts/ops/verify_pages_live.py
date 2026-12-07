"""Verify public Pages HTML, mapping and audio against the local published files."""
import concurrent.futures
import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports/pages"
BASE = os.environ.get("PAGES_BASE_URL", "https://example.github.io/music-ab-test/")


def check(path, base):
    text_file = not path.endswith(".wav")
    local_bytes = (ROOT / path).read_bytes()
    if text_file:
        local_bytes = local_bytes.replace(b"\r\n", b"\n")
    expected = hashlib.sha256(local_bytes).hexdigest()
    for attempt in range(4):
        try:
            request = urllib.request.Request(base + path, headers={"User-Agent": "music-listening-deployment-check"})
            with urllib.request.urlopen(request, timeout=25) as response:
                digest = hashlib.sha256()
                text_chunks = []
                count = 0
                for chunk in iter(lambda: response.read(65536), b""):
                    digest.update(chunk)
                    if text_file:
                        text_chunks.append(chunk)
                    count += len(chunk)
                if text_file:
                    digest = hashlib.sha256(b"".join(text_chunks).replace(b"\r\n", b"\n"))
                return {"file": path, "status": response.status, "bytes": count,
                        "content_type": response.headers.get("Content-Type"), "sha256_matches": digest.hexdigest() == expected,
                        "comparison": "text normalized LF" if text_file else "binary exact"}
        except OSError as error:
            if attempt == 3:
                return {"file": path, "error": type(error).__name__, "sha256_matches": False}
            time.sleep(1 + attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument(
        "--base", default=BASE,
        help="公开 Pages 根 URL（也可用 PAGES_BASE_URL 环境变量指定）",
    )
    args = parser.parse_args()
    base = args.base.rstrip("/") + "/"
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    files = ["index.html", "trials.json", "build.json"] + re.findall(r'src="(clips/[^\"]+)"', html)
    previous = []
    if args.text_only:
        previous = json.loads((ROOT.parent / "pages_live_check.json").read_text(encoding="utf-8"))["checks"]
        previous = [row for row in previous if row["file"].endswith(".wav")]
        files = [path for path in files if not path.endswith(".wav")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(lambda path: check(path, base), files))
    checks.extend(previous)
    result = {"url": base, "files": len(checks), "all_match": all(r["sha256_matches"] for r in checks), "checks": checks}
    (ROOT.parent / "pages_live_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["all_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
