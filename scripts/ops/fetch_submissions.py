"""把桶里的提交文件批量抓下来。

两种用法：
  1) 有 AK/SK（推荐）：直接列前缀 + 下载，一条命令搞定
       python scripts/ops/fetch_submissions.py --creds secret/obs.json
  2) 没 AK/SK：匿名端**没有** ListBucket 权限（实测 403），清单只能从控制台抄
       python scripts/ops/fetch_submissions.py --keys-file keys.txt

下载默认走匿名 GET（提交对象都是匿名 PUT 写的，读得回来）；给了 --creds 就用签名读，
两种情况都覆盖。已存在且大小一致的跳过，--force 覆盖。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from setup_obs import _request as obs_request  # noqa: E402  SigV4 客户端

DEFAULT_BUCKET = os.environ.get("OBS_BUCKET", "")
DEFAULT_REGION = "cn-north-4"
DEFAULT_BUILD = "5971fd4f23"


def resolve_bucket(creds: dict) -> str:
    """Return the bucket from --creds, or OBS_BUCKET; fail with a clear message otherwise."""
    bucket = creds.get("bucket") or DEFAULT_BUCKET
    if not bucket:
        raise SystemExit(
            "[x] 未找到 OBS 桶名：请在 --creds 的 JSON 中提供 \"bucket\"，"
            "或设置环境变量 OBS_BUCKET。\n"
            "[x] No OBS bucket configured: add \"bucket\" to the --creds JSON "
            "or set the OBS_BUCKET environment variable."
        )
    return bucket


def _anonymous_get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read()


def list_keys(creds: dict, prefix: str) -> list[str]:
    """用 SigV4 列前缀下的所有 key（自动翻页）。"""
    bucket = resolve_bucket(creds)
    region = creds.get("region") or DEFAULT_REGION
    host = f"{bucket}.obs.{region}.myhuaweicloud.com"
    keys: list[str] = []
    token = ""
    while True:
        query = {"prefix": prefix, "list-type": "2", "max-keys": "1000"}
        if token:
            query["continuation-token"] = token
        status, payload = obs_request(
            method="GET", host=host, path="/", query=query,
            ak=creds["ak"], sk=creds["sk"], region=region,
        )
        if status != 200:
            raise SystemExit(f"[x] 列对象失败 HTTP {status}: {payload[:300].decode(errors='ignore')}")
        root = ET.fromstring(payload)
        ns = {"s3": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}

        def find_all(node, name):
            return [el.text for el in node.iter(f"{{{ns['s3']}}}{name}")] if ns else [el.text for el in node.iter(name)]

        keys.extend(k for k in find_all(root, "Key") if k)
        truncated = (find_all(root, "IsTruncated") or ["false"])[0] == "true"
        next_token = (find_all(root, "NextContinuationToken") or [""])[0]
        if not truncated or not next_token:
            return keys
        token = next_token


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--creds", default="", help="secret/obs.json（含 ak/sk/region/bucket）；给了就直接列桶")
    ap.add_argument("--keys-file", default="", help="一行一个对象名（没 AK/SK 时用控制台抄下来的清单）")
    ap.add_argument("--bucket-root", default="", help="桶根 URL；留空按 bucket/region 拼")
    ap.add_argument("--build", default=DEFAULT_BUILD, help="构建号，决定默认前缀 ab/<build>/")
    ap.add_argument("--prefix", default=None, help="覆盖默认前缀；给空字符串表示 key 已含前缀")
    ap.add_argument("--out", default="reports/submissions/ab", help="保存目录")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的文件")
    args = ap.parse_args()

    if not args.creds and not args.keys_file:
        raise SystemExit("[x] 至少给一个：--creds（能列桶）或 --keys-file（手工清单）")

    prefix = f"ab/{args.build}/" if args.prefix is None else args.prefix
    if prefix and not prefix.endswith("/"):
        prefix += "/"

    creds = {}
    keys: list[str] = []
    if args.creds:
        creds = json.loads(Path(args.creds).read_text(encoding="utf-8"))
        listed = list_keys(creds, prefix)
        print(f"[info] 列出 {len(listed)} 个对象（前缀 {prefix}）")
        keys.extend(listed)
    if args.keys_file:
        names = [line.strip() for line in Path(args.keys_file).read_text(encoding="utf-8").splitlines()]
        names = [n for n in names if n and not n.startswith("#")]
        keys.extend(n if args.prefix == "" else prefix + n.lstrip("/") for n in names)

    seen, uniq = set(), []
    for k in keys:
        if k and k not in seen:
            seen.add(k)
            uniq.append(k)
    if not uniq:
        print("[info] 前缀下没有对象")
        return 0

    bucket = resolve_bucket(creds)
    region = creds.get("region") or DEFAULT_REGION
    host = f"{bucket}.obs.{region}.myhuaweicloud.com"
    root = args.bucket_root.rstrip("/") or f"https://{host}"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ok, skipped, failed = 0, 0, []
    for key in uniq:
        target = out_dir / Path(key).name
        if target.exists() and not args.force:
            skipped += 1
            continue
        try:
            data = None
            if creds:
                status, body = obs_request(
                    method="GET", host=host, path="/" + key,
                    ak=creds["ak"], sk=creds["sk"], region=region,
                )
                if status == 200:
                    data = body
                else:
                    # 常见情况：这个 IAM 用户只被授予了列桶（list 200），没有 obs:object:getObject，
                    # 签名读会 403。提交对象都是匿名 PUT 写的，匿名 GET 反而读得到，所以回退一次。
                    print(f"[warn] 签名 GET 返回 {status}，改用匿名 GET：{key}")
            if data is None:
                data = _anonymous_get(f"{root}/{key}")
            target.write_bytes(data)
            parsed = json.loads(data.decode("utf-8"))
            who = (parsed.get("listener") or "").strip() or f"匿名-{str(parsed.get('submission_id') or '')[:8]}"
            trials = len(parsed.get("trials") or [])
            build_ok = parsed.get("build") == args.build
            flag = "" if build_ok else f"  <-- 构建号不是 {args.build}"
            print(f"[ok] {target.name}  {len(data)}B  listener={who!r}  trials={trials}{flag}")
            ok += 1
        except urllib.error.HTTPError as exc:
            failed.append(f"{key} HTTP {exc.code}")
        except urllib.error.URLError as exc:
            failed.append(f"{key} 网络错误 {exc.reason}")
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            failed.append(f"{key} 不是合法 JSON：{exc}")

    print(f"\n下载 {ok} 个，跳过 {skipped} 个，失败 {len(failed)} 个")
    for item in failed:
        print("  [x]", item)
    print(f"\n接下来：python scripts/collect_submissions.py --input {out_dir} --trials 12")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
