#!/usr/bin/env python3
"""Synchronize latest KataGo strongest weight (and optional HumanSL / Linux x64 binaries) to HuggingFace."""

import gzip
import hashlib
import json
import os
import re
import tarfile
import tempfile
import time
import urllib.parse
import zipfile
from pathlib import Path

import requests
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

HTTP_HEADERS = {"User-Agent": "katago-hf-mirror-sync/1.0"}

HUMANSL_URL = "https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz"
IKATAGO_SERVER_REPO = "jiusi3995/ikatago-server"
KK_RELAY_TAG = "v8.0.1"
KK_RELAY_URL = "https://github.com/kinfkong/ikatago-server/releases/download/v8.0.1/ikatago-server-8.0.1-linux.zip"
FRP_REPO = "fatedier/frp"


def log(msg: str):
    print(f"[sync] {msg}", flush=True)


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def http_get(url: str, *, stream: bool = False, timeout: int = 30, allow_redirects: bool = True):
    headers = dict(HTTP_HEADERS)
    gh_tok = os.environ.get("GITHUB_TOKEN", "").strip()
    if gh_tok and "api.github.com" in url:
        headers["Authorization"] = f"Bearer {gh_tok}"
    return requests.get(
        url,
        headers=headers,
        stream=stream,
        timeout=(20, timeout),
        allow_redirects=allow_redirects,
    )


def download_and_verify(
    url: str,
    dest: Path,
    *,
    min_bytes: int = 1024,
    kind: str = "raw",
    timeout: int = 180,
) -> tuple:
    """Download with 3 retries, verify archive integrity, and return (size_bytes, sha256_hex)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / (dest.name + ".tmp")
    last_err = None

    for attempt in range(1, 4):
        try:
            h = hashlib.sha256()
            written = 0
            with http_get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                ctype = (r.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    raise RuntimeError(f"Unexpected HTML response (Content-Type={ctype})")
                raw_cl = (r.headers.get("Content-Length") or "").strip()
                total = int(raw_cl) if raw_cl.isdigit() else 0
                has_enc = bool(r.headers.get("Content-Encoding"))
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            h.update(chunk)
                            written += len(chunk)

            if total > 0 and not has_enc and written < total:
                raise RuntimeError(f"Incomplete download ({written} < {total} B)")
            if written < min_bytes:
                raise RuntimeError(f"File too small ({written} < {min_bytes} B)")

            if kind == "gzip":
                with open(tmp, "rb") as f:
                    if f.read(2) != b"\x1f\x8b":
                        raise RuntimeError("Invalid gzip magic header")
                with gzip.open(tmp, "rb") as gz:
                    while gz.read(1024 * 1024):
                        pass
            elif kind == "zip":
                with zipfile.ZipFile(tmp, "r") as zf:
                    bad = zf.testzip()
                    if bad is not None:
                        raise RuntimeError(f"Corrupted zip entry: {bad}")
            elif kind == "targz":
                with tarfile.open(tmp, "r:gz") as tf:
                    if not tf.getnames():
                        raise RuntimeError("Empty tar.gz archive")

            os.replace(tmp, dest)
            sha = h.hexdigest()
            log(f"Verified {dest.name}: {written / (1024 * 1024):.2f} MiB, sha256={sha[:12]}...")
            return written, sha
        except Exception as e:
            last_err = e
            tmp.unlink(missing_ok=True)
            if attempt < 3:
                log(f"Retry ({attempt}/3) for {dest.name}: {e}")
                time.sleep(3 * attempt)

    raise RuntimeError(f"Failed to download {url}: {last_err}")


def discover_strongest_weight() -> tuple:
    """Three-tier official strongest weight discovery on katagotraining.org."""
    for api_url in (
        "https://katagotraining.org/api/networks/get_strongest/?format=json",
        "https://katagotraining.org/api/networks/newest_training/?format=json",
    ):
        try:
            r = http_get(api_url, timeout=25)
            if r.status_code == 200:
                data = r.json()
                mf = data.get("model_file") or data.get("model_file_url")
                if mf and str(mf).endswith(".bin.gz"):
                    name = Path(urllib.parse.urlparse(mf).path).name
                    return name, mf, data.get("name", name)
        except Exception as e:
            log(f"API probe {api_url} warning: {e}")

    try:
        html = http_get("https://katagotraining.org/networks/", timeout=25).text
        links = re.findall(r'https?://[^\s"\'<>]+?\.bin\.gz', html)
        mainline = [u for u in links if "kata1-" in u.lower() and "human" not in u.lower()]
        if mainline:
            chosen = mainline[0]
            name = Path(urllib.parse.urlparse(chosen).path).name
            return name, chosen, name
    except Exception as e:
        log(f"HTML probe warning: {e}")

    r = http_get("https://katagotraining.org/api/networks/?format=json", timeout=25)
    r.raise_for_status()
    raw = r.json()
    items = raw.get("results", []) if isinstance(raw, dict) else raw
    valid = [x for x in items if isinstance(x, dict) and str(x.get("model_file", "")).endswith(".bin.gz")]
    if not valid:
        raise RuntimeError("Could not discover strongest weight from katagotraining.org")
    valid.sort(key=lambda x: float(x.get("elo") or 0), reverse=True)
    chosen = valid[0]["model_file"]
    name = Path(urllib.parse.urlparse(chosen).path).name
    return name, chosen, valid[0].get("name", name)


def fetch_github_latest_release(repo: str) -> tuple:
    r = http_get(f"https://api.github.com/repos/{repo}/releases/latest", timeout=25)
    r.raise_for_status()
    data = r.json()
    tag = data["tag_name"]
    assets = [
        (a["name"], a["browser_download_url"])
        for a in data.get("assets", [])
        if a.get("name") and a.get("browser_download_url")
    ]
    return tag, assets


def select_standard_katago_cuda_assets(assets: list) -> list:
    """Keep standard 19x19 Linux x64 pure CUDA zips (exclude +bs50, trt, distributed, opencl, arm64)."""
    picked = []
    for name, url in assets:
        low = name.lower()
        if not low.endswith(".zip"):
            continue
        if "linux" not in low or "x64" not in low or "cuda" not in low:
            continue
        if "+bs" in low:
            continue
        if any(bad in low for bad in ("distributed", "trt", "tensorrt", "opencl", "eigen", "arm64", "aarch64", ".sha256")):
            continue
        m = re.search(r"cuda(\d+)(?:\.(\d+))?", low)
        if not m:
            continue
        cuda_ver = (int(m.group(1)), int(m.group(2) or 0))
        picked.append((cuda_ver, name, url))
    picked.sort(key=lambda x: x[0], reverse=True)
    return [(name, url, f"{cv[0]}.{cv[1]}") for cv, name, url in picked[:6]]


def load_existing_manifest(repo_id: str, token: str) -> dict:
    try:
        fp = hf_hub_download(repo_id=repo_id, filename="manifest.json", repo_type="model", token=token)
        return json.loads(Path(fp).read_text(encoding="utf-8"))
    except Exception:
        return {}


def render_hf_readme(repo_id: str, manifest: dict) -> str:
    sw = manifest.get("strongest_weight") or {}
    hsl = manifest.get("humansl") or {}
    bins = manifest.get("binaries") or {}
    mirror_base = f"https://hf-mirror.com/{repo_id}/resolve/main"

    lines = [
        "---",
        "license: mit",
        "tags:",
        "- katago",
        "- go",
        "- mirror",
        "---",
        "",
        f"# KataGo Auto-Synced Mirror (`{repo_id}`)",
        "",
        "本仓库由 GitHub Actions 定时自动同步自官方 `katagotraining.org` 与 GitHub Releases，供国内云算力平台（如 AutoDL）通过 `hf-mirror.com` 免代理满速下载。",
        "",
        f"- **最后同步时间 (UTC)**：`{manifest.get('updated_at_utc', 'N/A')}`",
        f"- **当前主权重**：`{sw.get('filename', 'N/A')}`（`{sw.get('size_mb', 'N/A')} MiB`，SHA-256 前 12 位 `{str(sw.get('sha256', ''))[:12]}`）",
        "",
        "## 国内满速直链（`hf-mirror.com`）",
        "",
        "- **最新最强主权重（固定链接，可直接填进 `custom_weight_url`）**：",
        f"  `{mirror_base}/weights/latest.bin.gz`",
        "- **元数据清单（含当前真实权重名与 SHA-256）**：",
        f"  `{mirror_base}/manifest.json`",
    ]
    if hsl.get("path"):
        lines.extend([
            "- **HumanSL 人类棋风权重**：",
            f"  `{mirror_base}/{hsl['path']}`",
        ])

    if bins:
        lines.extend(["", "## 已镜像 Linux x64 程序包", ""])
        for group_key in ("katago_cuda", "ikatago_server", "kk_relay", "frpc"):
            entry = bins.get(group_key)
            if not entry:
                continue
            if isinstance(entry, list):
                for item in entry:
                    lines.append(f"- `{item['name']}` (CUDA {item.get('cuda', '?')}, `{item['tag']}`): `{mirror_base}/{item['path']}`")
            elif isinstance(entry, dict) and entry.get("path"):
                lines.append(f"- `{entry['name']}` (`{entry.get('tag', '?')}`): `{mirror_base}/{entry['path']}`")

    lines.extend([
        "",
        "## 免责声明与上游来源",
        "",
        "- 神经网络权重版权与训练成果归属 [KataGo Training](https://katagotraining.org/) 与 `lightvector/KataGo` 社区；本仓库仅做无修改镜像分发。",
        "",
    ])
    return "\n".join(lines)


def main():
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    hf_repo_id = os.environ.get("HF_REPO_ID", "").strip()
    if not hf_token or not hf_repo_id:
        raise RuntimeError("Missing required env vars: HF_TOKEN and HF_REPO_ID")

    include_humansl = env_bool("INCLUDE_HUMANSL", True)
    include_binaries = env_bool("INCLUDE_BINARIES", True)
    force_sync = env_bool("FORCE_SYNC", False)

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=hf_repo_id, repo_type="model", private=False, exist_ok=True)
    existing_repo_files = set(api.list_repo_files(repo_id=hf_repo_id, repo_type="model"))

    prev = load_existing_manifest(hf_repo_id, hf_token)
    manifest = {
        "schema_version": 1,
        "repo_id": hf_repo_id,
        "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "strongest_weight": prev.get("strongest_weight", {}),
        "humansl": prev.get("humansl", {}),
        "binaries": prev.get("binaries", {}),
    }

    operations = []
    change_notes = []

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        # 1. Latest strongest KataGo weight
        w_name, w_url, net_name = discover_strongest_weight()
        prev_sw = prev.get("strongest_weight") or {}
        if force_sync or prev_sw.get("filename") != w_name or prev_sw.get("source_url") != w_url or "weights/latest.bin.gz" not in existing_repo_files:
            log(f"Syncing strongest weight: {w_name}")
            local_w = td_path / "latest.bin.gz"
            sz, sha = download_and_verify(w_url, local_w, min_bytes=10 * 1024 * 1024, kind="gzip", timeout=300)
            manifest["strongest_weight"] = {
                "network_name": net_name,
                "filename": w_name,
                "path": "weights/latest.bin.gz",
                "source_url": w_url,
                "size_bytes": sz,
                "size_mb": round(sz / (1024 * 1024), 2),
                "sha256": sha,
            }
            operations.append(CommitOperationAdd(path_in_repo="weights/latest.bin.gz", path_or_fileobj=str(local_w)))
            change_notes.append(f"weight:{w_name}")
        else:
            log(f"Strongest weight unchanged ({w_name}), skipping.")

        # 2. HumanSL weight (sync once)
        if include_humansl:
            prev_h = prev.get("humansl") or {}
            if force_sync or prev_h.get("source_url") != HUMANSL_URL or "weights/humansl.bin.gz" not in existing_repo_files:
                log("Syncing official HumanSL model...")
                local_h = td_path / "humansl.bin.gz"
                sz, sha = download_and_verify(HUMANSL_URL, local_h, min_bytes=10 * 1024 * 1024, kind="gzip", timeout=300)
                manifest["humansl"] = {
                    "filename": "b18c384nbt-humanv0.bin.gz",
                    "path": "weights/humansl.bin.gz",
                    "source_url": HUMANSL_URL,
                    "size_bytes": sz,
                    "size_mb": round(sz / (1024 * 1024), 2),
                    "sha256": sha,
                }
                operations.append(CommitOperationAdd(path_in_repo="weights/humansl.bin.gz", path_or_fileobj=str(local_h)))
                change_notes.append("humansl")
            else:
                log("HumanSL already up-to-date, skipping.")

        # 3. Optional Linux x64 binaries (auto-prune obsolete versions on upgrade)
        if include_binaries:
            prev_bins = prev.get("binaries") or {}
            new_bins = dict(prev_bins)

            # 3a. KataGo standard Linux x64 CUDA zips
            try:
                kg_tag, kg_assets = fetch_github_latest_release("lightvector/KataGo")
                std_cuda = select_standard_katago_cuda_assets(kg_assets)
                prev_kg = prev_bins.get("katago_cuda") or []
                prev_kg_paths = {x["path"] for x in prev_kg if isinstance(x, dict) and x.get("path")}
                new_kg_paths = {f"binaries/katago/{x[0]}" for x in std_cuda}
                missing_in_repo = any(p not in existing_repo_files for p in new_kg_paths)
                if force_sync or prev_kg_paths != new_kg_paths or any(x.get("tag") != kg_tag for x in prev_kg) or missing_in_repo:
                    kg_list = []
                    for aname, aurl, cuda_ver in std_cuda:
                        local_a = td_path / aname
                        sz, sha = download_and_verify(aurl, local_a, min_bytes=1_000_000, kind="zip", timeout=240)
                        repo_rel = f"binaries/katago/{aname}"
                        operations.append(CommitOperationAdd(path_in_repo=repo_rel, path_or_fileobj=str(local_a)))
                        kg_list.append({
                            "tag": kg_tag,
                            "name": aname,
                            "cuda": cuda_ver,
                            "path": repo_rel,
                            "source_url": aurl,
                            "size_bytes": sz,
                            "sha256": sha,
                        })
                    for stale_p in sorted(prev_kg_paths - new_kg_paths):
                        if stale_p in existing_repo_files:
                            operations.append(CommitOperationDelete(path_in_repo=stale_p))
                    new_bins["katago_cuda"] = kg_list
                    change_notes.append(f"katago:{kg_tag}")
                else:
                    log(f"KataGo CUDA binaries unchanged ({kg_tag}), skipping.")
            except Exception as e:
                log(f"Warning: KataGo CUDA mirror skipped due to error: {e}")

            # 3b. ikatago-server (v8.2.0-lw+)
            try:
                s_tag, s_assets = fetch_github_latest_release(IKATAGO_SERVER_REPO)
                s_zips = [
                    (n, u) for n, u in s_assets
                    if n.lower().endswith("-linux.zip") and "arm" not in n.lower() and "aarch64" not in n.lower()
                ]
                if s_zips:
                    aname, aurl = s_zips[0]
                    repo_rel = f"binaries/ikatago-server/{aname}"
                    prev_s = prev_bins.get("ikatago_server") or {}
                    if force_sync or prev_s.get("tag") != s_tag or prev_s.get("name") != aname or repo_rel not in existing_repo_files:
                        local_s = td_path / aname
                        sz, sha = download_and_verify(aurl, local_s, min_bytes=1_000_000, kind="zip", timeout=180)
                        operations.append(CommitOperationAdd(path_in_repo=repo_rel, path_or_fileobj=str(local_s)))
                        old_p = prev_s.get("path")
                        if old_p and old_p != repo_rel and old_p in existing_repo_files:
                            operations.append(CommitOperationDelete(path_in_repo=old_p))
                        new_bins["ikatago_server"] = {
                            "tag": s_tag,
                            "name": aname,
                            "path": repo_rel,
                            "source_url": aurl,
                            "size_bytes": sz,
                            "sha256": sha,
                        }
                        change_notes.append(f"ikatago-server:{s_tag}")
                    else:
                        log(f"ikatago-server unchanged ({s_tag}), skipping.")
            except Exception as e:
                log(f"Warning: ikatago-server mirror skipped due to error: {e}")

            # 3c. kk-relay (kinfkong/ikatago-server v8.0.1)
            try:
                aname = "ikatago-server-8.0.1-linux.zip"
                repo_rel = f"binaries/kk-relay/{aname}"
                prev_kk = prev_bins.get("kk_relay") or {}
                if force_sync or prev_kk.get("source_url") != KK_RELAY_URL or repo_rel not in existing_repo_files:
                    local_kk = td_path / aname
                    sz, sha = download_and_verify(KK_RELAY_URL, local_kk, min_bytes=1_000_000, kind="zip", timeout=180)
                    operations.append(CommitOperationAdd(path_in_repo=repo_rel, path_or_fileobj=str(local_kk)))
                    new_bins["kk_relay"] = {
                        "tag": KK_RELAY_TAG,
                        "name": aname,
                        "path": repo_rel,
                        "source_url": KK_RELAY_URL,
                        "size_bytes": sz,
                        "sha256": sha,
                    }
                    change_notes.append(f"kk-relay:{KK_RELAY_TAG}")
                else:
                    log("kk-relay unchanged, skipping.")
            except Exception as e:
                log(f"Warning: kk-relay mirror skipped due to error: {e}")

            # 3d. fatedier/frp latest linux_amd64.tar.gz
            try:
                f_tag, f_assets = fetch_github_latest_release(FRP_REPO)
                f_tars = [(n, u) for n, u in f_assets if n.lower().endswith("_linux_amd64.tar.gz")]
                if f_tars:
                    aname, aurl = f_tars[0]
                    repo_rel = f"binaries/frpc/{aname}"
                    prev_f = prev_bins.get("frpc") or {}
                    if force_sync or prev_f.get("tag") != f_tag or prev_f.get("name") != aname or repo_rel not in existing_repo_files:
                        local_f = td_path / aname
                        sz, sha = download_and_verify(aurl, local_f, min_bytes=2_000_000, kind="targz", timeout=180)
                        operations.append(CommitOperationAdd(path_in_repo=repo_rel, path_or_fileobj=str(local_f)))
                        old_p = prev_f.get("path")
                        if old_p and old_p != repo_rel and old_p in existing_repo_files:
                            operations.append(CommitOperationDelete(path_in_repo=old_p))
                        new_bins["frpc"] = {
                            "tag": f_tag,
                            "name": aname,
                            "path": repo_rel,
                            "source_url": aurl,
                            "size_bytes": sz,
                            "sha256": sha,
                        }
                        change_notes.append(f"frpc:{f_tag}")
                    else:
                        log(f"frpc unchanged ({f_tag}), skipping.")
            except Exception as e:
                log(f"Warning: frpc mirror skipped due to error: {e}")

            manifest["binaries"] = new_bins

        if not operations:
            log("Everything is already up-to-date on HuggingFace. Nothing to commit.")
            return

        manifest_path = td_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        readme_path = td_path / "README.md"
        readme_path.write_text(render_hf_readme(hf_repo_id, manifest), encoding="utf-8")

        operations.append(CommitOperationAdd(path_in_repo="manifest.json", path_or_fileobj=str(manifest_path)))
        operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_path)))

        commit_msg = "Auto sync KataGo mirror: " + ", ".join(change_notes)
        log(f"Creating single atomic HuggingFace commit ({len(operations)} ops): {commit_msg}")
        api.create_commit(
            repo_id=hf_repo_id,
            repo_type="model",
            operations=operations,
            commit_message=commit_msg,
        )
        log("HuggingFace sync completed successfully!")


if __name__ == "__main__":
    main()
