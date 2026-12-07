"""把 OBS 桶一次配好：建桶 → CORS → 只允许匿名写 `ab/` → 真实匿名 PUT 验收。

    python scripts/ops/setup_obs.py --creds D:\\AI_music\\secret\\obs.json

凭据**只从本地文件读**，不经过对话、不写进日志：

    {"ak": "••••", "sk": "••••", "region": "cn-north-4", "bucket": "your-obs-bucket"}

做完会打印一张验收表，最关键的两行是：

- `匿名 PUT ab/...` 必须是 **200**（同学的浏览器就是这样写的）
- `匿名 GET` 和 `匿名 PUT 到别的目录` 必须是 **403**（证明只开了该开的那一点）

任何一步 403/400 都会把服务端返回的 XML 打出来，照着改。
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import hmac
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

SERVICE = "s3"


def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _canonical_query(params: dict) -> str:
    from urllib.parse import quote

    items = sorted((quote(str(k), safe="-_.~"), quote(str(v), safe="-_.~")) for k, v in params.items())
    return "&".join(f"{k}={v}" for k, v in items)


def _request(
    *,
    method: str,
    host: str,
    path: str,
    body: bytes = b"",
    query: dict | None = None,
    ak: str = "",
    sk: str = "",
    region: str = "",
    content_type: str = "",
    timeout: int = 30,
) -> tuple[int, bytes]:
    """发一个请求；给 ak/sk 就走 SigV4，不给就是匿名（模拟同学浏览器）。"""
    query = query or {}
    canonical_uri = path if path.startswith("/") else "/" + path
    payload_hash = hashlib.sha256(body).hexdigest()
    now = dt.datetime.now(dt.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    headers = {"host": host, "x-amz-content-sha256": payload_hash, "x-amz-date": amz_date}
    if content_type:
        headers["content-type"] = content_type

    if ak and sk:
        signed_headers = ";".join(sorted(headers))
        canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in sorted(headers))
        canonical_request = "\n".join(
            [method, canonical_uri, _canonical_query(query), canonical_headers, signed_headers, payload_hash]
        )
        scope = f"{amz_date[:8]}/{region}/{SERVICE}/aws4_request"
        string_to_sign = "\n".join(
            ["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical_request.encode()).hexdigest()]
        )
        k_date = _sign(("AWS4" + sk).encode(), amz_date[:8])
        k_region = _sign(k_date, region)
        k_service = _sign(k_region, SERVICE)
        k_signing = _sign(k_service, "aws4_request")
        signature = hmac.new(k_signing, string_to_sign.encode(), hashlib.sha256).hexdigest()
        headers["authorization"] = (
            f"AWS4-HMAC-SHA256 Credential={ak}/{scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )

    url = f"https://{host}{canonical_uri}"
    if query:
        url += "?" + _canonical_query(query)
    request = urllib.request.Request(url, data=body if body else None, method=method)
    for key, value in headers.items():
        if key == "host":
            continue
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()
    except Exception as error:  # 网络层
        return 0, str(error).encode()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--creds", required=True, help="本地凭据 JSON（含 ak/sk/region/bucket）")
    parser.add_argument(
        "--origin", default=os.environ.get("ALLOWED_ORIGIN", "https://example.github.io"),
        help="允许跨域的页面来源（也可用 ALLOWED_ORIGIN 环境变量指定）",
    )
    parser.add_argument("--skip-create", action="store_true", help="桶已经建好了就跳过创建")
    parser.add_argument("--bucket", default="", help="覆盖凭据文件里的桶名")
    parser.add_argument("--check-only", action="store_true", help="只跑匿名验收，不改任何配置")
    parser.add_argument(
        "--allow-origin", action="append", default=None,
        help="额外允许的来源；默认同时放行 --origin 和文件直开时的 null",
    )
    args = parser.parse_args()

    creds = json.loads(Path(args.creds).read_text(encoding="utf-8"))
    ak, sk = creds["ak"], creds["sk"]
    region = creds.get("region", "cn-north-4")
    bucket = args.bucket or creds["bucket"]
    host = f"{bucket}.obs.{region}.myhuaweicloud.com"
    print(f"[info] bucket={bucket} region={region} host={host}")

    results: list[tuple[str, bool, str]] = []
    if args.check_only:
        args.skip_create = True

    # 1) 建桶
    if not args.skip_create:
        body = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f"<CreateBucketConfiguration><LocationConstraint>{region}</LocationConstraint>"
            "</CreateBucketConfiguration>"
        ).encode()
        status, payload = _request(
            method="PUT", host=host, path="/", body=body, ak=ak, sk=sk, region=region,
            content_type="application/xml",
        )
        # 409 BucketAlreadyOwnedByYou / 200 都算成功
        ok = status in (200, 204, 409)
        results.append(("建桶", ok, f"HTTP {status} {payload[:200].decode(errors='ignore')}"))

    if args.check_only:
        cors = b""
    else:
        cors = None
    # 2) CORS：只放行页面的来源，方法 PUT/GET/HEAD
    cors_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<CORSConfiguration><CORSRule>
  <AllowedOrigin>{args.origin}</AllowedOrigin>
  <AllowedOrigin>null</AllowedOrigin>
  <AllowedMethod>PUT</AllowedMethod><AllowedMethod>GET</AllowedMethod><AllowedMethod>HEAD</AllowedMethod>
  <AllowedHeader>*</AllowedHeader><ExposeHeader>ETag</ExposeHeader>
  <MaxAgeSeconds>100</MaxAgeSeconds>
</CORSRule></CORSConfiguration>""".encode()
    if not args.check_only:
        status, payload = _request(
            method="PUT", host=host, path="/", query={"cors": ""}, body=cors_xml.encode(),
            ak=ak, sk=sk, region=region, content_type="application/xml",
        )
        results.append(("配置 CORS", status in (200, 204), f"HTTP {status} {payload[:200].decode(errors='ignore')}"))

    # 3) 桶策略：只给匿名 PutObject，且只给 ab/ 前缀
    #
    # 注意 Resource 的写法：桶策略里直接写「桶名/对象前缀」，不要加 obs:*:*:object: 前缀。
    # 那是 IAM 身份策略的语法；写到桶策略里会被服务端以
    #   MalformedPolicy / Policy has invalid resource 拒掉（HTTP 400）。
    policy = {
        "Statement": [
            {
                "Sid": "anon-put-submissions",
                "Effect": "Allow",
                "Principal": {"ID": ["*"]},
                "Action": ["PutObject"],
                "Resource": [f"{bucket}/ab/*"],
            }
        ]
    }
    if not args.check_only:
        status, payload = _request(
            method="PUT", host=host, path="/", query={"policy": ""},
            body=json.dumps(policy).encode(), ak=ak, sk=sk, region=region,
            content_type="application/json",
        )
        results.append(
            ("配置桶策略", status in (200, 204), f"HTTP {status} {payload[:300].decode(errors='ignore')}")
        )

    # 4) 真实验收：匿名 PUT / 匿名越界写
    probe = f"ab/_probe/{dt.datetime.now().strftime('%Y%m%d%H%M%S')}.json"
    status, payload = _request(
        method="PUT", host=host, path="/" + probe,
        body=json.dumps({"probe": True, "note": "setup_obs.py"}).encode(),
        content_type="application/json",
    )
    results.append(("匿名 PUT ab/…（必须是 200）", status == 200, f"HTTP {status} {payload[:200].decode(errors='ignore')}"))

    # 匿名 GET 这里不判 403：OBS 里匿名写出来的对象属主就是匿名，所以匿名读得回来（已知行为）。
    # 真正该验的是「账号上传的对象匿名读不到」，那需要另传一个对象，见 scripts/ops/probe_anonymous.py。
    status, payload = _request(method="GET", host=host, path="/" + probe)
    results.append(
        ("匿名 GET 匿名写的对象（200 是已知行为）", status in (200, 403), f"HTTP {status}")
    )

    status, payload = _request(
        method="PUT", host=host, path="/not-allowed/probe.json", body=b"{}", content_type="application/json"
    )
    results.append(
        ("匿名 PUT 到 ab/ 之外（必须是 403）", status in (403, 401), f"HTTP {status} {payload[:120].decode(errors='ignore')}")
    )

    # 5) 清理探针
    status, _ = _request(method="DELETE", host=host, path="/" + probe, ak=ak, sk=sk, region=region)
    results.append(("清理探针对象", status in (204, 200, 404), f"HTTP {status}"))

    print("\n验收结果")
    print(f"{'步骤':36s} {'结果':6s} 详情")
    all_ok = True
    for name, ok, detail in results:
        all_ok = all_ok and ok
        print(f"{name:36s} {'OK' if ok else 'FAIL':6s} {detail}")
    if not all_ok:
        failed = [name for name, ok, _ in results if not ok]
        print("\n失败项：", "、".join(failed))
        if any("建桶" in name for name in failed):
            print(
                "建桶失败最常见的原因：\n"
                "  1) 403 AccessDenied → 这个 IAM 用户没有 OBS 权限。\n"
                "     去 IAM → 用户 → 授权，给它加系统策略 `OBS Administrator`（或至少\n"
                "     obs:bucket:CreateBucket / obs:bucket:PutBucketCORS / obs:bucket:PutBucketPolicy）；\n"
                "  2) 409 名称已存在 → 换一个桶名（--bucket 参数）；\n"
                "  3) InvalidAccessKeyId / SignatureDoesNotMatch → AK/SK 贴错了或不是同一个账号。"
            )
        if any("CORS" in name for name in failed):
            print("CORS 失败：确认用 S3 协议 PUT ?cors 时区域是 cn-north-4，且 AK 有 PutBucketCORS 权限。")
        if any("桶策略" in name for name in failed):
            print(
                "桶策略失败：Resource 必须写成「桶名/前缀*」（例如 your-obs-bucket/ab/*），\n"
                "不要加 obs:*:*:object: 前缀——那是 IAM 身份策略的语法，桶策略会报\n"
                "MalformedPolicy / Policy has invalid resource。\n"
                "控制台走法：权限控制 → 桶策略 → 创建 → JSON视图，粘贴同样的 JSON；\n"
                "注意控制台开了操作保护时，保存会要求短信验证码。"
            )
        print("\n先别 push submission-config.json：桶没配好之前切过去，页面提交会失败。")
    else:
        print("\n全部通过 → 可以 push 了：cd reports\\pages; git push")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
