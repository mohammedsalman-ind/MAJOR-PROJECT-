#!/usr/bin/env python3
"""
push_to_space.py  --  deploy the app as a Hugging Face Docker Space.

The whole point of this script is that the safe subset is enforced by code
rather than remembered. An ALLOWLIST is used, not an ignore list: a new
directory appearing in the repo is excluded by default instead of being
published because nobody updated a pattern.

NEVER shipped, and the reason is the same each time -- it is not ours to
redistribute:

    data/raw/           F1 broadcast video      10.1 GB, copyrighted
    data/frames/        extracted stills        147 MB, the same footage
    data/rscd_sample/   RSCD images             third-party academic licence
    rscd_probe*         embeddings of those

The app does not need them. `index.csv` is row-aligned to `features.npy` and
carries video_time_s, W_smooth, state, file and session_time_s -- everything the
manifest provided except the pixels, and the pixels only ever existed to make
the vectors that are already in the file. Measured: 2019 German scores 218
frames in 0.33 s from cache against 45 s from JPEGs, at identical MAE.

AUTH: this script never handles your token. Log in once, separately:

    hf auth login

Usage
-----
    python scripts/push_to_space.py --namespace YOUR_HF_USERNAME --dry-run
    python scripts/push_to_space.py --namespace YOUR_HF_USERNAME
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Everything that goes in the image. Anything not named here does not ship.
ALLOW_DIRS = [
    "backend",
    "model",
    "scripts",
    "frontend/src",
    "frontend/public",
    "data/labels",
    "data/features/facebook__dinov2-base",
]
ALLOW_FILES = [
    "Dockerfile",
    "requirements.txt",
    "frontend/package.json",
    "frontend/package-lock.json",
    "frontend/vite.config.js",
    "frontend/index.html",
]

# .png here is the label plots -- matplotlib renders of our own CSVs. Harmless,
# regenerable, and not needed to run the app; excluding them also lets the guard
# below reject every image outright without an exception for "our" ones.
SKIP_SUFFIXES = {".pyc", ".pyo", ".png"}
# The RSCD probe was tested and rejected (CONTEXT.md section 6). Its OUTPUTS are
# ours, but they are dead weight and shipping anything RSCD-shaped invites the
# question. The probe SCRIPT is ours and does ship -- it is source code, not data.
SKIP_NAMES = {"rscd_probe.csv", "rscd_probe_feats.npz", "shot_filter_scores.csv"}
SKIP_PARTS = {"__pycache__", "node_modules", "dist", ".vite", "_api_cache",
              "facebook__dinov2-small"}

# Belt and braces. If any of these appear in a path we are about to upload,
# something has gone wrong upstream and the run stops rather than publishing.
FORBIDDEN = ["data/raw", "data/frames", "rscd", ".mp4", ".jpg", ".jpeg", ".png"]


def collect():
    """Every file that will be uploaded, as (absolute, repo-relative) pairs."""
    out = []
    for rel in ALLOW_FILES:
        p = REPO_ROOT / rel
        if p.is_file():
            out.append((p, rel))
    for d in ALLOW_DIRS:
        base = REPO_ROOT / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix in SKIP_SUFFIXES or p.name in SKIP_NAMES:
                continue
            if SKIP_PARTS & set(p.relative_to(REPO_ROOT).parts):
                continue
            out.append((p, p.relative_to(REPO_ROOT).as_posix()))
    return out


def human(n):
    for u in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}TB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", required=True, help="your HF username or org")
    ap.add_argument("--name", default="weather-whiplash")
    ap.add_argument("--private", action="store_true",
                    help="create a PRIVATE Space (default is public -- the "
                         "payload is deliberately publishable)")
    ap.add_argument("--with-frames", action="store_true",
                    help="also ship data/frames so the replay has pictures. "
                         "REQUIRES --private: these are F1 broadcast stills.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    # The gate. Frames are broadcast stills, so they may travel only to a Space
    # nobody else can open. Refusing here rather than warning is the point --
    # a warning gets scrolled past, and this one cannot be un-published.
    if args.with_frames and not args.private:
        print("REFUSING: --with-frames ships F1 broadcast stills and needs "
              "--private.\n  A public Space runs from cached embeddings; the UI "
              "explains the missing pictures.", file=sys.stderr)
        return 1

    files = collect()
    if args.with_frames:
        for p in sorted((REPO_ROOT / "data" / "frames").rglob("*")):
            if p.is_file() and p.suffix in {".jpg", ".csv"}:
                files.append((p, p.relative_to(REPO_ROOT).as_posix()))
    total = sum(p.stat().st_size for p, _ in files)

    # Source code is ours whatever it is named -- scripts/rscd_probe.py is the
    # probe implementation, not RSCD data. The guard is about payload, not names.
    forbidden = list(FORBIDDEN)
    if args.with_frames:
        # Deliberately allowed on a private Space, and only there.
        forbidden = [f for f in forbidden if f not in ("data/frames", ".jpg")]
    leaked = [rel for _, rel in files
              if not rel.endswith(".py")
              and any(f in rel.lower() for f in forbidden)]
    if leaked:
        print("REFUSING TO UPLOAD -- forbidden paths matched:", file=sys.stderr)
        for r in leaked[:20]:
            print(f"    {r}", file=sys.stderr)
        return 1

    space_id = f"{args.namespace}/{args.name}"
    print(f"  space      : {space_id}  ({'PRIVATE' if args.private else 'public'})")
    print(f"  payload    : {len(files)} files, {human(total)}")
    print("  sdk        : docker, port 7860\n")

    by_top: dict[str, list[int]] = {}
    for p, rel in files:
        top = rel.split("/")[0] + ("/" + rel.split("/")[1] if rel.count("/") else "")
        by_top.setdefault(top, []).append(p.stat().st_size)
    for k in sorted(by_top):
        v = by_top[k]
        print(f"    {human(sum(v)):>9}  {len(v):4d} files  {k}")

    print("\n  never shipped: data/raw, data/frames, data/rscd_sample, "
          "rscd_probe*, dinov2-small")

    if args.dry_run:
        print("\n  --dry-run: nothing uploaded.")
        return 0

    from huggingface_hub import HfApi
    api = HfApi()
    try:
        who = api.whoami()["name"]
    except Exception:
        print("\nNot logged in. Run `hf auth login` first -- this script does "
              "not handle tokens.", file=sys.stderr)
        return 1
    print(f"\n  authenticated as: {who}")

    api.create_repo(space_id, repo_type="space", space_sdk="docker",
                    private=args.private, exist_ok=True)

    # The Space's README.md must carry the YAML front matter that configures it.
    api.upload_file(path_or_fileobj=REPO_ROOT / "deploy" / "SPACE_README.md",
                    path_in_repo="README.md", repo_id=space_id, repo_type="space")

    for p, rel in files:
        api.upload_file(path_or_fileobj=p, path_in_repo=rel,
                        repo_id=space_id, repo_type="space")

    print(f"\n  https://huggingface.co/spaces/{space_id}")
    print("  First build takes a few minutes: it installs torch and builds the UI.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
