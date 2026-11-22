"""Download selected official WiFo pretraining files from the PKU share."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request


REPO_ROOT = Path(__file__).resolve().parents[1]
REF = "https://disk.pku.edu.cn/anyshare/en-us/link/AA003E48DD5EF343C18ACD92ACF3BB8E3E"
API = "https://disk.pku.edu.cn/api"
ROOT = "gns://F587FC39F6FA4FEF8E538C0E216361A3/13D975E9B37D426583414C5CABFFC1BD"
DATASETS = tuple(f"D{index}" for index in range(1, 17))
FILES = ("X_train.mat", "X_test.mat", "X_val.mat")


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def api(path: str, token: str, body: dict | None = None, retries: int = 5) -> dict:
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                API + path,
                data=json.dumps(body).encode() if body is not None else None,
                headers={
                    "Authorization": "Bearer " + token,
                    "Referer": REF,
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise RuntimeError("网盘授权失效，请刷新 ANYSHARE_TOKEN") from None
            if attempt == retries - 1:
                raise RuntimeError(f"网盘 API 请求失败，HTTP {exc.code}") from None
        except (OSError, ValueError):
            if attempt == retries - 1:
                raise RuntimeError("网盘 API 网络请求或 JSON 解析失败") from None
        time.sleep(5)
    raise RuntimeError("网盘 API 请求失败")


def list_folder(folder_id: str, token: str) -> dict:
    encoded = urllib.parse.quote(folder_id, safe="")
    return api(
        f"/efast/v1/folders/{encoded}/sub_objects?limit=100&sort=name"
        "&direction=asc&permission_attributes_required=false",
        token,
    )


def download_file(authrequest: list[str], destination: Path, expected_size: int) -> None:
    if expected_size <= 0:
        raise ValueError("网盘未返回有效文件大小")
    if len(authrequest) < 2 or authrequest[0] != "GET":
        raise ValueError("下载授权格式错误")
    if urllib.parse.urlparse(authrequest[1]).scheme != "https":
        raise ValueError("下载地址必须使用 HTTPS")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if partial.exists() and partial.stat().st_size > expected_size:
        raise ValueError(f"残缺文件超过预期大小，请检查 {partial}")
    if not partial.exists() or partial.stat().st_size != expected_size:
        command = [
            "curl", "--fail", "--location", "--silent", "--show-error",
            "--proto", "=https", "--proto-redir", "=https",
            "--retry", "5", "--continue-at", "-", "--output", str(partial),
        ]
        for header in authrequest[2:]:
            command.extend(["--header", header])
        command.append(authrequest[1])
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"curl 下载失败（退出码 {exc.returncode}），保留 .part 供续传"
            ) from None
    actual_size = partial.stat().st_size
    if actual_size != expected_size:
        raise ValueError(f"文件大小不符：预期 {expected_size}，实际 {actual_size}")
    partial.replace(destination)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--files", nargs="+", choices=FILES, default=list(FILES))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--list-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _load_dotenv(REPO_ROOT / ".env")
    token = os.environ.get("ANYSHARE_TOKEN")
    if not token or token == "ory_at_...":
        print("缺少 ANYSHARE_TOKEN；参考 .env.example 和 docs/anyshare-api.md。")
        return 1
    output = args.output or Path(os.environ.get("ANYSHARE_DATA_DIR", str(REPO_ROOT / "data")))
    try:
        directories = {item["name"]: item for item in list_folder(ROOT, token).get("dirs", [])}
    except (RuntimeError, KeyError) as exc:
        print(f"目录读取失败：{exc}")
        return 1
    failures = 0
    for dataset in dict.fromkeys(args.datasets):
        try:
            folder = list_folder(directories[dataset]["id"], token)
            files = {item["name"]: item for item in folder.get("files", [])}
        except (RuntimeError, KeyError):
            print(f"[error] {dataset} 目录缺失或无法读取", flush=True)
            failures += 1
            continue
        for filename in dict.fromkeys(args.files):
            try:
                metadata = files[filename]
                expected_size = int(metadata["size"])
                if expected_size <= 0:
                    raise ValueError("网盘未返回有效文件大小")
                destination = output / dataset / filename
                if args.list_only:
                    print(f"[list] {dataset}/{filename} bytes={expected_size}", flush=True)
                    continue
                if destination.is_file() and destination.stat().st_size == expected_size:
                    print(f"[skip-size-match] {dataset}/{filename}", flush=True)
                    continue
                response = api("/efast/v1/file/osdownload", token, {
                    "docid": metadata["id"], "authtype": "anonymous",
                    "savename": filename, "usehttps": True, "rev": metadata.get("rev", ""),
                })
                download_file(response["authrequest"], destination, expected_size)
                print(f"[ok] {dataset}/{filename} bytes={expected_size}", flush=True)
            except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
                print(f"[error] {dataset}/{filename}: {exc}", flush=True)
                failures += 1
    print(f"完成；失败项={failures}。随后运行 scripts/check_data.py 校验内容。")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
