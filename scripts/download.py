#!/usr/bin/env python3
"""Fetch and verify the pinned publisher snapshot. Interrupted downloads are resumable."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.request import urlopen

REPO = "Qwen/Qwen3.8-27B"
REV = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
default_data = Path.home() / ".local/share/luma"
legacy_data = default_data.with_name("qwork")
if not default_data.exists() and legacy_data.is_dir():
    default_data = legacy_data
DATA = Path(os.environ.get("LUMA_DATA") or os.environ.get("QWORK_DATA") or default_data)
DEST = DATA / "source" / "Qwen3.8-27B"


def matches(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if "lfs" in item:
        digest = hashlib.sha256()
        expected = item["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {item['size']}\0".encode())
        expected = item["blobId"]
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def fetch(item):
    name = item["rfilename"]
    if Path(name).name != name:
        raise ValueError(f"Unexpected snapshot path {name}")
    out = DEST / name
    if matches(out, item):
        return
    tmp = out.with_name(name + ".part")
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}?download=true"
    for attempt in range(2):
        if not tmp.exists() or tmp.stat().st_size < item["size"]:
            subprocess.run(["curl", "-fLsS", "--retry", "8", "--retry-all-errors",
                            "--connect-timeout", "25", "--speed-limit", "4096",
                            "--speed-time", "90", "-C", "-", "-o", str(tmp), url], check=True)
        if matches(tmp, item):
            tmp.replace(out)
            print(f"Verified {name}", flush=True)
            return
        tmp.unlink()
    raise RuntimeError(f"Integrity check failed for {name}")


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / ".download.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true", timeout=40) as response:
            info = json.load(response)
        assert info["sha"] == REV and info["id"] == REPO
        items = info["siblings"]
        (DEST / ".verified").unlink(missing_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(fetch, items))
        (DEST / ".verified.tmp").write_text(REV + "\n")
        (DEST / ".verified.tmp").replace(DEST / ".verified")
        print(f"Verified {len(items)} files from {REPO}@{REV}", flush=True)


if __name__ == "__main__":
    main()
