"""Fetch the official llama.cpp Windows CPU build via the GitHub API asset endpoint.

Resumable. github.com/releases/download is blocked on some CN proxies, while
api.github.com + Accept: application/octet-stream works.
"""
from __future__ import annotations

import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSET_ID = "712444325"
URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases/assets/" + ASSET_ID
ZIP = ROOT / "downloads" / "llama-bin.zip"
BIN = ROOT / "bin"


def download() -> None:
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    if ZIP.exists():
        with ZIP.open("rb") as f:
            magic = f.read(2)
        if magic != b"PK":
            print("discarding corrupt partial file", flush=True)
            ZIP.unlink()
    for attempt in range(1, 6):
        have = ZIP.stat().st_size if ZIP.exists() else 0
        req = urllib.request.Request(URL, headers={
            "Accept": "application/octet-stream",
            "User-Agent": "llama-kb/1.0",
        })
        if have:
            req.add_header("Range", "bytes=%d-" % have)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                total = int(r.headers.get("Content-Length", 0)) + have
                mode = "ab" if have and r.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                with ZIP.open(mode) as f:
                    while True:
                        chunk = r.read(256 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                print("attempt %d: %d bytes (expected ~%d)" % (attempt, have, total), flush=True)
            if ZIP.stat().st_size > 20 * 1024 * 1024:
                return
            raise ValueError("download looks truncated")
        except Exception as e:
            print("attempt %d failed: %s" % (attempt, e), flush=True)
            time.sleep(2)
    raise RuntimeError("engine download failed after 5 attempts")


def main() -> None:
    if ZIP.exists() and ZIP.stat().st_size > 20 * 1024 * 1024:
        print("already downloaded", ZIP.stat().st_size)
    else:
        download()
    BIN.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(BIN)
    exe = next(iter(BIN.rglob("llama-server.exe")), None)
    if not exe:
        raise RuntimeError("llama-server.exe not found after extraction")
    print("OK:", exe, exe.stat().st_size, "bytes")
    print(server_version(exe))


def server_version(exe: Path) -> str:
    import subprocess
    try:
        out = subprocess.run([str(exe), "--version"], capture_output=True,
                             text=True, timeout=30)
        return (out.stdout or out.stderr).strip()[:300]
    except Exception as e:
        return "version probe failed: %s" % e


if __name__ == "__main__":
    sys.exit(main())
