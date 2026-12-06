#!/usr/bin/env python3
"""Publish the Unitree G1 5-ball stereo juggling web app to hostr.

Publishes ONLY the main juggler app (`web/index.html`, `web/og-card.png`, styles,
JS modules, MuJoCo WASM, Three.js, FP32 weights, STL meshes, and Clank-O voice
assets) — excluding auxiliary/scratch pages such as `soundboard.html`,
`concepts.html`, `voices.html`, `assets/concepts/`, and `assets/voice_audition/`.

Token lookup order (never hardcoded in the repository):
  1. `HOSTR_TOKEN` environment variable
  2. `HOSTR_TOKEN=...` entry in repo `.env`
  3. Local hostr skill file (`~/.agents/skills/hostr/SKILL.md`)

Examples:
  python3 scripts/publish_hostr.py                # full publish (all juggler assets)
  python3 scripts/publish_hostr.py --fast         # only HTML/CSS/JS/JSON/XML/PNG
  python3 scripts/publish_hostr.py --dry-run      # list files without uploading
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
DEFAULT_BASE_URL = "https://hostr.flingit.run/s/robot-juggler"

EXCLUDED_FILES = {
    "soundboard.html",
    "spark_soundboard.html",
    "sfx_soundboard.html",
    "crash_soundboard.html",
    "concepts.html",
    "voices.html",
    "medball_lab.html",
    "js/medball_prototype.js",
}
EXCLUDED_DIRS = {
    "assets/concepts",
    "assets/voice_audition",
}
FAST_EXTS = {".html", ".css", ".js", ".mjs", ".json", ".xml", ".png", ".svg"}

MIME_MAP = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".xml": "application/xml; charset=utf-8",
    ".wasm": "application/wasm",
    ".bin": "application/octet-stream",
    ".stl": "application/octet-stream",
    ".mp3": "audio/mpeg",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
}


def resolve_token() -> str:
    env_tok = os.environ.get("HOSTR_TOKEN", "").strip()
    if env_tok:
        return env_tok

    dotenv_path = REPO_ROOT / ".env"
    if dotenv_path.is_file():
        for line in dotenv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r"^\s*HOSTR_TOKEN\s*=\s*['\"]?([^'\"\s#]+)['\"]?", line)
            if m:
                return m.group(1)

    skill_path = Path.home() / ".agents" / "skills" / "hostr" / "SKILL.md"
    if skill_path.is_file():
        m = re.search(r"Authorization:\s*Bearer\s+([A-Za-z0-9._-]+)", skill_path.read_text(encoding="utf-8", errors="ignore"))
        if m:
            return m.group(1)

    raise SystemExit(
        "Error: could not find hostr bearer token. Set HOSTR_TOKEN in the environment "
        "or .env, or ensure ~/.agents/skills/hostr/SKILL.md is present."
    )


def collect_files(fast_only: bool = False) -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for path in sorted(WEB_DIR.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(WEB_DIR).as_posix()
        if rel.startswith(".") or "/." in rel or path.name == ".DS_Store":
            continue
        if rel in EXCLUDED_FILES:
            continue
        if any(rel == d or rel.startswith(d + "/") for d in EXCLUDED_DIRS):
            continue
        if fast_only and path.suffix.lower() not in FAST_EXTS:
            continue
        files.append((path, rel))
    return files


def upload_one(path: Path, rel: str, base_url: str, token: str) -> tuple[str, bool, str, int]:
    ct = MIME_MAP.get(path.suffix.lower(), "application/octet-stream")
    url = f"{base_url.rstrip('/')}/{rel}"
    size = path.stat().st_size
    res = subprocess.run(
        [
            "curl",
            "-sS",
            "-w",
            "\n%{http_code}",
            "-X",
            "POST",
            "-H",
            f"Authorization: Bearer {token}",
            "-H",
            f"Content-Type: {ct}",
            "--data-binary",
            f"@{path}",
            url,
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if res.returncode != 0:
        return (rel, False, f"curl exit {res.returncode}: {res.stderr.strip()}", size)
    lines = res.stdout.strip().splitlines()
    code = lines[-1] if lines else "000"
    body = "\n".join(lines[:-1])
    ok = code == "200" and '"ok":true' in body
    return (rel, ok, f"HTTP {code} {body[:120]}", size)


def verify_endpoints(base_url: str) -> None:
    base = base_url.rstrip("/")
    probes = [
        f"{base}/",
        f"{base}/og-card.png",
        f"{base}/js/main.js",
        f"{base}/vendor/mujoco/mujoco.wasm",
    ]
    print("\nVerifying live endpoints:", flush=True)
    for url in probes:
        res = subprocess.run(["curl", "-sS", "-I", url], capture_output=True, text=True, timeout=30)
        hdrs = [
            ln
            for ln in res.stdout.splitlines()
            if ln.lower().startswith(("http/", "content-type:", "content-length:"))
        ]
        print(f"  {url} -> {' | '.join(hdrs)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish the Unitree G1 juggler web studio to hostr.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"Target base URL (default: {DEFAULT_BASE_URL})")
    parser.add_argument("--fast", action="store_true", help="Upload only code/HTML/CSS/JSON/XML/PNG (skip large static binaries/STLs/MP3s)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent upload workers (default: 6)")
    parser.add_argument("--dry-run", action="store_true", help="List files that would be uploaded and exit")
    parser.add_argument("--no-verify", action="store_true", help="Skip post-upload HEAD verification")
    args = parser.parse_args()

    files = collect_files(fast_only=args.fast)
    total_bytes = sum(p.stat().st_size for p, _ in files)
    mode = "fast (code/card/manifests)" if args.fast else "full (all juggler assets)"
    print(f"Publishing {len(files)} files ({total_bytes / 1048576:.2f} MiB) [{mode}] -> {args.base_url.rstrip('/')}/", flush=True)

    if args.dry_run:
        for p, rel in files:
            ct = MIME_MAP.get(p.suffix.lower(), "application/octet-stream")
            print(f"  {rel:48s} {p.stat().st_size:10d} B  {ct}")
        return

    token = resolve_token()
    failures: list[tuple[str, str]] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(upload_one, p, rel, args.base_url, token) for p, rel in files]
        for fut in concurrent.futures.as_completed(futs):
            rel, ok, msg, size = fut.result()
            done += 1
            if not ok:
                failures.append((rel, msg))
                print(f"  FAIL [{done}/{len(files)}] {rel}: {msg}", flush=True)
            elif args.fast or size > 500_000 or rel in ("index.html", "styles.css", "og-card.png", "js/main.js"):
                print(f"  OK   [{done}/{len(files)}] {rel} ({size / 1024:.1f} KiB)", flush=True)

    print(f"\nDone: {len(files) - len(failures)}/{len(files)} uploaded, {len(failures)} failed.", flush=True)
    if failures:
        sys.exit(1)

    if not args.no_verify:
        verify_endpoints(args.base_url)

    print(f"\nLive URL: {args.base_url.rstrip('/')}/", flush=True)


if __name__ == "__main__":
    main()
