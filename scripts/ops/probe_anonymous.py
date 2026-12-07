"""匿名验收：不登录、不带任何凭据，直接打 OBS 桶，确认权限边界符合预期。

实测得到的权限矩阵（cn-north-4 / 私有桶 + 只给匿名 PutObject: ab/*）：

  匿名 PUT   ab/...            200   ← 提交接口靠这一条
  匿名 PUT   桶根 / 相邻前缀    403   ← 越界写被拒
  匿名 DELETE 匿名自己写的对象   403   ← 删不掉
  匿名 GET   账号上传的对象      403   ← 桶 ACL 私有，非匿名对象读不到
  匿名 GET   匿名自己写的对象    200   ← OBS 的「匿名写出来的对象属主是匿名」
                                        导致的已知行为，不是配置失误；因为 key 里带
                                        UUID、又无法列举，实际不可枚举，但不该用来
                                        放敏感内容。
  匿名 GET   桶列表             403

用法：
  python scripts/ops/probe_anonymous.py
  python scripts/ops/probe_anonymous.py --bucket-url https://xxx.obs.cn-north-4.myhuaweicloud.com/ab
  python scripts/ops/probe_anonymous.py --owner-object /_acl_probe.txt   # 额外验证账号上传的对象读不到
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request

DEFAULT_BUCKET_URL = os.environ.get("OBS_BUCKET_URL", "")
DEFAULT_ORIGIN = os.environ.get("ALLOWED_ORIGIN", "https://example.github.io")

PASS, FAIL, INFO = "PASS", "FAIL", "INFO"


def call(method: str, url: str, body: bytes | None = None, headers: dict | None = None):
    """发一个请求，返回 (status, headers, body)。HTTP 错误也当结果返回，不抛。"""
    req = urllib.request.Request(url, data=body, method=method)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers or {}), exc.read()
    except urllib.error.URLError as exc:
        return 0, {}, str(exc).encode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket-url", default=DEFAULT_BUCKET_URL, help="以 /ab 结尾的桶内前缀 URL")
    ap.add_argument("--origin", default=DEFAULT_ORIGIN, help="页面来源，用于 CORS 预检")
    ap.add_argument("--owner-object", default="", help="账号上传的对象路径（以 / 开头），用于验证非匿名对象读不到")
    ap.add_argument("--creds", default="", help="可选：secret/obs.json。给了就用签名把探针对象删掉，免得桶里攒垃圾")
    args = ap.parse_args()

    if not args.bucket_url:
        raise SystemExit(
            "[x] 未提供桶前缀 URL：请传 --bucket-url，或设置环境变量 OBS_BUCKET_URL。\n"
            "[x] No bucket URL provided: pass --bucket-url or set the "
            "OBS_BUCKET_URL environment variable."
        )

    bucket_url = args.bucket_url.rstrip("/")
    root = bucket_url.rsplit("/", 1)[0]  # 桶根
    stamp = dt.datetime.now().strftime("%Y%m%d%H%M%S")
    payload = json.dumps({"probe": True, "note": "probe_anonymous.py"}).encode()
    json_hdr = {"Content-Type": "application/json"}

    results: list[tuple[str, int, str, str]] = []

    def check(name: str, method: str, url: str, expect: tuple[int, ...], kind: str = FAIL, body=None, headers=None):
        status, hdrs, raw = call(method, url, body, headers)
        ok = status in expect
        verdict = kind if ok else FAIL
        detail = f"expect {'/'.join(map(str, expect))} got {status}"
        if not ok and raw:
            detail += " | " + raw[:100].decode(errors="ignore").replace("\n", " ")
        results.append((verdict, name, status, detail))
        return status, hdrs

    probe_url = f"{bucket_url}/_probe/{stamp}.json"

    # 1) 前缀内匿名 PUT：提交接口的唯一依赖
    check("匿名 PUT ab/_probe/", "PUT", probe_url, (200,), PASS, payload, json_hdr)

    # 2) 越界写：桶根、相邻前缀、桶根对象，都必须 403
    check("匿名 PUT 桶根越界", "PUT", f"{root}/_evil/{stamp}.json", (403,), PASS, payload, json_hdr)
    check("匿名 PUT 相邻前缀越界", "PUT", f"{root}/abc/{stamp}.json", (403,), PASS, payload, json_hdr)
    check("匿名 PUT 桶根对象", "PUT", f"{root}/{stamp}.json", (403,), PASS, payload, json_hdr)

    # 3) 匿名删除：删不掉
    check("匿名 DELETE 自己写的对象", "DELETE", probe_url, (403,), PASS)

    # 4) 匿名读自己写的对象：OBS 已知行为，记录但不算失败
    check("匿名 GET 匿名写的对象", "GET", probe_url, (200,), INFO)

    # 5) 匿名读账号上传的对象：必须 403
    if args.owner_object:
        owner_url = root + args.owner_object
        check("匿名 GET 账号上传的对象", "GET", owner_url, (403,), PASS)

    # 6) 匿名列桶：必须 403
    check("匿名 GET 桶列表", "GET", f"{root}/", (403,), PASS)

    # 7) CORS 预检：浏览器从页面发 PUT 前会先发这个
    status, hdrs = check(
        "CORS 预检 OPTIONS",
        "OPTIONS",
        probe_url,
        (200,),
        PASS,
        None,
        {
            "Origin": args.origin,
            "Access-Control-Request-Method": "PUT",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    allow_origin = hdrs.get("Access-Control-Allow-Origin") or hdrs.get("access-control-allow-origin")
    cors_ok = bool(allow_origin) and allow_origin in (args.origin, "*")
    results.append(
        (
            PASS if cors_ok else FAIL,
            "CORS 回 Access-Control-Allow-Origin",
            status,
            f"ACAO={allow_origin!r} (origin={args.origin})",
        )
    )

    width = max(len(r[1]) for r in results)
    print(f"bucket: {bucket_url}")
    print(f"origin: {args.origin}\n")
    for verdict, name, _status, detail in results:
        print(f"{verdict:<4}  {name.ljust(width)}  {detail}")

    # 收尾：探针对象别留桶里（清理需要签名，所以只在给了 --creds 时做）
    if args.creds:
        import json as _json
        import pathlib
        import sys as _sys

        _sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from setup_obs import _request as _signed  # noqa: E402

        creds = _json.loads(pathlib.Path(args.creds).read_text(encoding="utf-8"))
        host = f"{creds['bucket']}.obs.{creds['region']}.myhuaweicloud.com"
        key = probe_url.split(".myhuaweicloud.com/", 1)[-1]
        status, _ = _signed(
            method="DELETE", host=host, path="/" + key,
            ak=creds["ak"], sk=creds["sk"], region=creds["region"],
        )
        print(f"\n清理探针对象 {key} → HTTP {status}")

    fails = sum(1 for r in results if r[0] == FAIL)
    print()
    if fails:
        print(f"{fails} 项不符合预期。")
        return 1
    print("权限边界符合预期：ab/ 可匿名写、越界与删除一律 403、CORS 正常。")
    print("INFO 行是 OBS 的已知行为（匿名写出的对象匿名可读），不代表配置错误。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
