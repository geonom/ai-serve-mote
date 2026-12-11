"""Downloads for setup.sh (standard library only): mote's release from GitHub and a Qwen4-35B-A3B pack from Hugging
Face, each checked against its sha256 -- the release's against the hash pinned here (GitHub's own digest of the
asset), the model files' against Hugging Face's (its LFS oid at the pinned revision). A broken download goes on from
its `.part` file with a Range request, also in a later run. Nothing is ever deleted except this tool's own `.part`
files that turned out wrong.

    python -m mote_plugin.fetch mote <dir>                       # mote into <dir> (mote + kernels/)
    python -m mote_plugin.fetch env <.env> KEY=VALUE ...           # set settings, other lines kept
    python -m mote_plugin.fetch pack <models dir> <pack|auto> [--budget GiB | --ram GB] [--env .env] [--yes]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from typing import Dict, Optional

from mote_plugin import rules

MOTE_VERSION = "v0.1.1"
MOTE_URL = f"https://github.com/ddalcu/mote/releases/download/{MOTE_VERSION}/mote-macos-arm64.tar.gz"
MOTE_SHA256 = "f696afffcc9f2efbf2b898e1cfcf45af15a9afc89069bfab510bc96446852616"
DISK_RESERVE = 5 << 30          # left free after a pack
CHUNK = 1 << 20
UA = {"User-Agent": "ai-serve-mote"}


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 * CHUNK):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: str, size: Optional[int], sha256: str, say=print) -> None:
    """`dest` checked against `sha256`; an existing complete file is only checked. Resumes from `dest`.part."""
    if os.path.isfile(dest) and (size is None or os.path.getsize(dest) == size):
        if sha256_of(dest) == sha256:
            return
        raise SystemExit(f"{dest} is there but its sha256 differs -- move it away and run setup again")
    part = dest + ".part"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    if size is not None and have > size:
        os.remove(part)
        have = 0
    if size is None or have < size:
        req = urllib.request.Request(url, headers={**UA, **({"Range": f"bytes={have}-"} if have else {})})
        with urllib.request.urlopen(req, timeout=60) as r:
            if have and r.status != 206:          # the server ignored the range: start over
                have = 0
            mode = "ab" if have else "wb"
            total = size or (int(r.headers.get("Content-Length") or 0) + have)
            done, shown = have, -1
            with open(part, mode) as f:
                while block := r.read(CHUNK):
                    f.write(block)
                    done += len(block)
                    pct = int(done * 100 / total) if total else 0
                    if pct != shown and pct % 5 == 0:
                        say(f"  {os.path.basename(dest)}: {pct} % of {total / (1 << 30):.1f} GB")
                        shown = pct
    if size is not None and os.path.getsize(part) != size:
        raise SystemExit(f"{os.path.basename(dest)} did not arrive whole -- run setup again to go on with it")
    if sha256_of(part) != sha256:
        os.remove(part)
        raise SystemExit(f"{os.path.basename(dest)}: sha256 differs from the expected one -- removed, run setup again")
    os.replace(part, dest)


def safe_extract(tar_path: str, dest: str) -> None:
    """Regular files and directories only, each inside `dest`."""
    root = os.path.realpath(dest)
    with tarfile.open(tar_path) as t:
        members = t.getmembers()
        for m in members:
            target = os.path.realpath(os.path.join(root, m.name))
            if not (m.isfile() or m.isdir()) or os.path.commonpath([root, target]) != root:
                raise SystemExit(f"refusing archive entry {m.name!r}")
        t.extractall(root, members=members, filter="data")


def fetch_mote(dest: str) -> str:
    """mote into `dest` (the binary and kernels/ beside it); returns the binary's path."""
    os.makedirs(dest, exist_ok=True)
    tar = os.path.join(dest, f"mote-{MOTE_VERSION}.tar.gz")
    download(MOTE_URL, tar, None, MOTE_SHA256)
    safe_extract(tar, dest)
    binary = os.path.join(dest, "mote")
    if not os.path.isfile(binary):
        found = [os.path.join(r, "mote") for r, _, fs in os.walk(dest) if "mote" in fs]
        if not found:
            raise SystemExit("the mote archive has no `mote` program")
        binary = found[0]
    os.chmod(binary, 0o755)
    return binary


def hf_hashes(pack: str) -> Dict[str, str]:
    """sha256 of each file of `pack` at the pinned revision (Hugging Face's LFS oid)."""
    out: Dict[str, str] = {}
    for folder in ("", pack):
        url = f"https://huggingface.co/api/models/{rules.REPO}/tree/{rules.REVISION}/{folder}".rstrip("/")
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
            for row in json.load(r):
                lfs = row.get("lfs") or {}
                if row.get("type") == "file" and lfs.get("oid"):
                    out[row["path"]] = lfs["oid"]
    return out


def fetch_pack(models_dir: str, pack: str, yes: bool = False) -> str:
    """The pack's files into `models_dir` (mote's own layout); returns the first shard's path."""
    files = rules.files(pack)
    missing = sum(f.size - (os.path.getsize(p) if os.path.isfile(p := os.path.join(models_dir, f.path + ".part")) else 0)
                  for f in files if not os.path.isfile(os.path.join(models_dir, f.path)))
    os.makedirs(models_dir, exist_ok=True)
    free = shutil.disk_usage(models_dir).free
    if missing and free < missing + DISK_RESERVE:
        raise SystemExit(f"{models_dir} has {free / (1 << 30):.0f} GB free; {pack} needs {missing / (1 << 30):.0f} GB "
                         f"more (and {DISK_RESERVE >> 30} GB kept free)")
    if missing and not yes:
        print(f"{pack}: {missing / (1 << 30):.1f} GB to download into {models_dir}")
    hashes = hf_hashes(pack)
    for f in files:
        if f.path not in hashes:
            raise SystemExit(f"Hugging Face lists no sha256 for {f.path} -- not downloaded")
        print(f"{f.path} ({f.size / (1 << 30):.1f} GB)")
        download(rules.url(f), os.path.join(models_dir, f.path), f.size, hashes[f.path])
    return rules.first_shard(models_dir, pack)


def update_env(path: str, values: Dict[str, str]) -> None:
    """Set these keys in the .env file; every other line (the owner's own settings, comments) stays as it is."""
    lines = open(path, encoding="utf-8").read().splitlines() if os.path.isfile(path) else []
    left = dict(values)
    out = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in left:
            out.append(f"{key}={left.pop(key)}")
        else:
            out.append(line)
    out += [f"{k}={v}" for k, v in left.items()]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mote_plugin.fetch")
    sub = ap.add_subparsers(dest="what", required=True)
    m = sub.add_parser("mote")
    m.add_argument("dir")
    e = sub.add_parser("env", help="set KEY=VALUE pairs in a .env file, its other lines kept")
    e.add_argument("file")
    e.add_argument("pairs", nargs="+")
    p = sub.add_parser("pack")
    p.add_argument("models_dir")
    p.add_argument("pack", help="a pack name (UD-IQ1_M ...) or auto")
    p.add_argument("--budget", type=int, help="GiB the GPU may hold (mote models says it)")
    p.add_argument("--ram", type=float, help="the Mac's memory in GB, when the budget is not known")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--env", help="write MOTE_MODEL, MOTE_MMPROJ, MOTE_PACK (and MOTE_GPU_BUDGET_GB) into this file")
    a = ap.parse_args(argv)
    if a.what == "mote":
        print(fetch_mote(a.dir))
        return 0
    if a.what == "env":
        if not all("=" in x and x.split("=", 1)[0].isidentifier() for x in a.pairs):
            raise SystemExit("env: KEY=VALUE pairs")
        update_env(a.file, dict(x.split("=", 1) for x in a.pairs))
        return 0
    pack = a.pack
    if pack == "auto":
        budget = a.budget if a.budget is not None else rules.estimate_budget(a.ram or 16)
        pack = rules.choose_pack(budget)
        print(f"pack for a GPU that may hold {budget} GB: {pack}", file=sys.stderr)
    elif rules.pack_name(pack) is None:
        raise SystemExit(f"no pack {pack!r}; known: {', '.join(n for n, _, _ in rules.PACKS)}")
    pack = rules.pack_name(pack)
    first = fetch_pack(a.models_dir, pack, yes=a.yes)
    if a.env:
        values = {"MOTE_MODEL": first, "MOTE_MMPROJ": os.path.join(a.models_dir, rules.TOWER), "MOTE_PACK": pack}
        budget = a.budget if a.budget is not None else (rules.estimate_budget(a.ram) if a.ram else None)
        if budget is not None:
            values["MOTE_GPU_BUDGET_GB"] = str(budget)
        update_env(a.env, values)
    print(first)
    return 0


if __name__ == "__main__":
    sys.exit(main())
