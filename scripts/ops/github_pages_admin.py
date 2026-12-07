"""Manage only the music-ab-test Pages site using an existing Git credential.

Repository and expected account are configurable via GITHUB_PAGES_REPO /
GITHUB_ACCOUNT or the --repo / --account flags; the defaults are neutral
placeholders that must be replaced for a real deployment.

Never prints or saves the credential. Does not create tokens or change scopes.
"""
import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request

REPO = os.environ.get("GITHUB_PAGES_REPO", "example/music-ab-test")
ACCOUNT = os.environ.get("GITHUB_ACCOUNT") or REPO.split("/", 1)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["account", "create", "enable", "status"])
    parser.add_argument("--repo", default=REPO, help="owner/repo of the Pages site (env GITHUB_PAGES_REPO)")
    parser.add_argument("--account", default=ACCOUNT,
                        help="expected GitHub login (env GITHUB_ACCOUNT; defaults to the repo owner)")
    args = parser.parse_args()
    if "/" not in args.repo:
        parser.error("--repo must be in owner/repo form")
    env = dict(os.environ, GCM_INTERACTIVE="never", GIT_TERMINAL_PROMPT="0")
    proc = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
                          text=True, capture_output=True, env=env, timeout=30)
    fields = dict(line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line)
    credential = fields.get("password")
    if proc.returncode or not credential:
        raise SystemExit("No usable existing GitHub Git credential; browser sign-in is needed.")

    def api(method, path, body=None):
        req = urllib.request.Request("https://api.github.com" + path,
            data=json.dumps(body).encode() if body is not None else None, method=method,
            headers={"Authorization": "Bearer " + credential, "Accept": "application/vnd.github+json",
                     "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "music-ab-test-deploy"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=15) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as error:
                data = json.load(error)
                return error.code, {"message": data.get("message"), "documentation_url": data.get("documentation_url")}
            except (OSError, urllib.error.URLError):
                if attempt == 4:
                    raise SystemExit("GitHub connection repeatedly interrupted; no credential data was logged.")
                time.sleep(1 + attempt)

    status, user = api("GET", "/user")
    print(json.dumps({"account_status": status, "login": user.get("login"), "message": user.get("message")}))
    if status != 200 or user.get("login", "").lower() != args.account.lower():
        raise SystemExit(f"Expected account {args.account!r} not authenticated; stopping.")
    if args.action == "account":
        return
    if args.action == "create":
        status, data = api("GET", "/repos/" + args.repo)
        if status == 404:
            status, data = api("POST", "/user/repos", {"name": args.repo.split("/", 1)[1], "private": False,
                              "description": "Music continuation listening preference study", "auto_init": False})
        print(json.dumps({"status": status, "url": data.get("html_url"), "message": data.get("message")}))
        if status not in (200, 201):
            raise SystemExit(1)
    if args.action in ("enable", "status"):
        status, data = api("GET", "/repos/" + args.repo + "/pages")
        if args.action == "enable" and status == 404:
            status, data = api("POST", "/repos/" + args.repo + "/pages",
                               {"source": {"branch": "main", "path": "/"}, "build_type": "legacy"})
        print(json.dumps({"pages_http_status": status, "url": data.get("html_url"),
                          "build_status": data.get("status"), "source": data.get("source"),
                          "message": data.get("message")}))
        if status not in (200, 201):
            raise SystemExit(1)
        build_status, build = api("GET", "/repos/" + args.repo + "/pages/builds/latest")
        print(json.dumps({"latest_build_http_status": build_status, "status": build.get("status"),
                          "commit": build.get("commit"), "error": build.get("error")}))


if __name__ == "__main__":
    main()
