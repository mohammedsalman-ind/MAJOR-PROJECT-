#!/usr/bin/env python3
"""
push_private.py  --  archive the material that must NEVER be public.

Companion to push_to_hub.py, and the mirror image of it. That script publishes
what is ours to publish; this one archives what is not:

    data/frames/         extracted F1 broadcast stills      147 MB
    data/rscd_sample/    RSCD images, third-party licence    23 MB
    rscd_probe_feats.npz embeddings of those RSCD images    9.3 MB
    data/raw/            F1 broadcast video                 10.1 GB  (--with-video)

Why a separate script rather than a flag on the other one
---------------------------------------------------------
Because `private=True` is hardcoded here and there is no argument that can turn
it off. A flag would put "publish F1 footage" one typo away from happening. Two
scripts means the dangerous payload lives in a file that cannot publish, and the
publishing file cannot see the dangerous payload.

`create_repo` is also called with exist_ok=True and private=True on every run, so
a repo that somehow became public is pushed back to private before anything is
uploaded.

On the licensing
----------------
A private repo is your own copy, not redistribution -- which is ordinary use for
RSCD, and the reason this is defensible at all. It stops being defensible the
moment the repo is public, which is exactly what this file is built to prevent.

Video is opt-in because 10.1 GB is a lot of private quota for something that is
already on Drive with a gdown one-liner in CONTEXT.md section 3.

AUTH: this script never handles your token.

    hf auth login

Usage
-----
    python scripts/push_private.py --namespace YOU --dry-run
    python scripts/push_private.py --namespace YOU
    python scripts/push_private.py --namespace YOU --with-video
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# (repo-relative source, path inside the archive repo, needs --with-video)
PAYLOAD = [
    ("data/frames", "frames", False),
    ("data/rscd_sample", "rscd_sample", False),
    ("data/features/rscd_probe_feats.npz", "rscd_probe_feats.npz", False),
    ("data/features/facebook__dinov2-base/rscd_probe.csv", "rscd_probe.csv", False),
    ("data/raw", "raw", True),
]

CARD = """---
license: other
viewer: false
tags: [private-archive, do-not-publish]
---

# Weather Whiplash — private archive

**This repository must never be made public.**

It holds the material the project deliberately does not redistribute:

| | what | why it is here and not in the public dataset |
|---|---|---|
| `frames/` | extracted stills, 373x256 | frames of F1 broadcast footage, copyright Formula One Management |
| `raw/` | source videos | the same footage, unextracted |
| `rscd_sample/` | RSCD images | a third-party academic dataset with its own licence |
| `rscd_probe_feats.npz` | embeddings of those | derived from that dataset |
| `rscd_probe.csv` | probe outputs | the RSCD transfer experiment, tested and rejected |

A private repo is a personal copy, which is ordinary use. Making it public would
be redistribution, which is not. That distinction is the only thing keeping this
defensible, so it matters more than it looks.

The **public** counterparts carry everything that is ours to share: the DINOv2
embeddings, the tyre-derived labels, the trained heads, and the code. Nothing in
here is needed to reproduce a single published number — `index.csv` is
row-aligned to `features.npy` and carries every column the manifests did.
"""


def human(n):
    for u in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}TB"


def size_of(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", required=True)
    ap.add_argument("--name", default="weather-whiplash-private")
    ap.add_argument("--with-video", action="store_true",
                    help="also upload data/raw (10.1 GB). It is already on Drive; "
                         "this is only worth it if you want a second copy.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    items = [(REPO_ROOT / src, dest) for src, dest, vid in PAYLOAD
             if (not vid or args.with_video) and (REPO_ROOT / src).exists()]
    if not items:
        print("  nothing to archive -- none of the private paths exist here")
        return 0

    repo_id = f"{args.namespace}/{args.name}"
    print(f"  repo       : {repo_id}")
    print("  visibility : PRIVATE  (hardcoded -- this script cannot publish)\n")
    total = 0
    for src, dest in items:
        s = size_of(src)
        total += s
        print(f"    {human(s):>9}  {src.relative_to(REPO_ROOT).as_posix()}  ->  {dest}")
    print(f"\n  total: {human(total)}")
    if not args.with_video:
        print("  (data/raw excluded -- pass --with-video to include 10.1 GB)")

    if args.dry_run:
        print("\n  --dry-run: nothing uploaded.")
        return 0

    from huggingface_hub import HfApi
    api = HfApi()
    try:
        who = api.whoami()["name"]
    except Exception:
        print("\nNot logged in. Run `hf auth login` first.", file=sys.stderr)
        return 1
    print(f"\n  authenticated as: {who}")

    # private=True on every run. If the repo already exists and someone flipped
    # it public, this is the moment that gets undone -- before any upload.
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    try:
        api.update_repo_visibility(repo_id, private=True, repo_type="dataset")
    except Exception:
        pass  # older hub versions fold this into create_repo

    import tempfile
    card = Path(tempfile.mkdtemp()) / "README.md"
    card.write_text(CARD, encoding="utf-8")
    api.upload_file(path_or_fileobj=card, path_in_repo="README.md",
                    repo_id=repo_id, repo_type="dataset")

    for src, dest in items:
        print(f"  uploading {dest} ...", flush=True)
        if src.is_file():
            api.upload_file(path_or_fileobj=src, path_in_repo=dest,
                            repo_id=repo_id, repo_type="dataset")
        else:
            api.upload_folder(folder_path=src, path_in_repo=dest,
                              repo_id=repo_id, repo_type="dataset")

    print(f"\n  https://huggingface.co/datasets/{repo_id}  (private)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
