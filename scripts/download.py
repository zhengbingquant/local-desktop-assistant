#!/usr/bin/env python3
"""Fetch and verify the pinned publisher snapshot. Interrupted downloads are resumable."""
import argparse
import concurrent.futures
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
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


def fetch(item, repo, revision, dest, replace):
    remote = item["rfilename"]
    name = Path(remote).name
    if not name or any(part in {"", ".", ".."} for part in remote.split("/")):
        raise ValueError(f"Unexpected snapshot path {name}")
    out = dest / name
    tmp = out.with_name(name + ".part")
    if matches(out, item):
        if not tmp.is_symlink() and tmp.exists() and tmp.samefile(out):
            tmp.unlink()
        return
    if not replace and (out.exists() or out.is_symlink()):
        raise FileExistsError(f"{out} differs from the pinned file. Use --replace to overwrite it.")
    try:
        partial = tmp.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(partial.st_mode) or partial.st_nlink != 1:
            raise ValueError(f"Move the linked or non-regular partial file before resuming: {tmp}")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{remote}?download=true"
    for attempt in range(2):
        if not tmp.exists() or tmp.stat().st_size < item["size"]:
            print(f"Downloading {repo}/{remote} from Hugging Face", flush=True)
            subprocess.run(["curl", "-fLsS", "--retry", "8", "--retry-all-errors",
                            "--connect-timeout", "25", "--speed-limit", "4096",
                            "--speed-time", "90", "-C", "-", "-o", str(tmp), url], check=True)
        if matches(tmp, item):
            if replace:
                tmp.replace(out)
            else:
                # Link the verified file only if the destination is still absent.
                # Both names are in the same directory, so this needs no second copy.
                try:
                    os.link(tmp, out)
                except OSError as error:
                    if error.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
                        raise
                    # GNU mv uses a no-replace rename when hard links are unavailable.
                    subprocess.run(["mv", "-nT", "--", str(tmp), str(out)], check=True)
                    if tmp.exists():
                        raise FileExistsError(f"Destination appeared during download: {out}")
                else:
                    tmp.unlink()
            print(f"Verified {name}", flush=True)
            return
        tmp.unlink()
    raise RuntimeError(f"Integrity check failed for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="qwen4", choices=["qwen4", "35b", "27b"],
                        help="qwen4/35b fetches Qwen4-35B-A3B UD-Q4_K_XL core + Q8_0 Engram; 27b fetches Qwen3.8-27B BF16 source")
    parser.add_argument("--replace", action="store_true",
                        help="replace existing files that differ from the pinned snapshot after verification")
    args = parser.parse_args()
    if args.model != "27b":
        repo = "unsloth/Qwen4-35B-A3B-GGUF"
        revision = "85a51187d937d87d799be9a10fa30732ee31432c"
        core_dir = DATA / "models/Qwen4-35B-A3B/UD-Q4_K_XL"
        engram_dir = DATA / "models/Qwen4-35B-A3B/engram"
        core_dir.mkdir(parents=True, exist_ok=True)
        engram_dir.mkdir(parents=True, exist_ok=True)
        with (core_dir / ".download.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # Install the Q8_0 Engram table (0.0053 RMSE, 14.3x lower error than IQ4_NL) first,
            # then the verified UD-Q4_K_XL core shard. Luma auto-attaches --ple for the Q8_0 Engram.
            fetch({
                "rfilename": "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
                "size": 21760487616,
                "lfs": {"sha256": "0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec"},
            }, repo, revision, engram_dir, args.replace)
            fetch({
                "rfilename": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                "size": 24719106144,
                "lfs": {"sha256": "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"},
            }, repo, revision, core_dir, args.replace)
            print(f"Verified Qwen4-35B-A3B (UD-Q4_K_XL + Q8_0 Engram) in {DATA / 'models/Qwen4-35B-A3B'}")
        return

    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(f"Fetching the pinned {REPO} file list from Hugging Face", flush=True)
        with urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true", timeout=40) as response:
            info = json.load(response)
        if info["sha"] != REV or info["id"] != REPO:
            raise ValueError("Publisher snapshot does not match the pinned revision")
        items = info["siblings"]
        if any(Path(i["rfilename"]).name != i["rfilename"] for i in items):
            raise ValueError("Unexpected path in source snapshot")
        (DEST / ".verified").unlink(missing_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda item: fetch(item, REPO, REV, DEST, args.replace), items))
        (DEST / ".verified.tmp").write_text(REV + "\n")
        (DEST / ".verified.tmp").replace(DEST / ".verified")
        print(f"Verified {len(items)} files from {REPO}@{REV}", flush=True)


if __name__ == "__main__":
    main()
