#!/usr/bin/env python3
"""
push_to_hub.py  --  Publish the dataset and model to the Hugging Face Hub.

Two repos, matching how the Hub splits things:

    <ns>/weather-whiplash          (dataset)  data/features/ + data/labels/
    <ns>/weather-whiplash-w-head   (model)    model/w_head.joblib + temporal.py

Both PRIVATE by default. Pass --public to override, and mean it -- a repo can be
flipped public later, but something already indexed or cloned cannot be recalled.

EXCLUSIONS are deliberate and enforced here rather than left to a .gitignore:

  data/frames/, data/raw/   the actual broadcast footage. Never uploaded.
  data/rscd_sample/         third-party RSCD images, their own license terms.
  rscd_probe_feats.npz      embeddings OF those images -- still derivative.
  rscd_probe.csv            outputs of the RSCD transfer probe.

The RSCD experiment was evaluated and rejected, so dropping it costs nothing.

AUTH: this script never handles your token. Log in once, separately:

    hf auth login

Usage
-----
    python scripts/push_to_hub.py --namespace YOUR_HF_USERNAME --dry-run
    python scripts/push_to_hub.py --namespace YOUR_HF_USERNAME
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Anything matching these never leaves the machine.
IGNORE = [
    "frames/*", "frames/**",
    "raw/*", "raw/**",
    "rscd_sample/*", "rscd_sample/**",
    "**/rscd_probe_feats.npz",
    "**/rscd_probe.csv",
    "**/.gitkeep",
    "**/__pycache__/**",
    # Runtime embedding cache. Content-hashed blobs that mean nothing outside
    # this machine, and they are copies of vectors already published properly
    # under features/.
    "features/_api_cache/*", "features/_api_cache/**",
    # The -small cache is from the older 4,544-frame extraction and is kept
    # deliberately UNFILTERED, so it still contains the 25 frames the 2021
    # Belgian audit rejected. Publishing it beside a 5,657-frame dataset would
    # ship two disagreeing versions of the same corpus. See its STALE.md.
    "features/facebook__dinov2-small/*", "features/facebook__dinov2-small/**",
    # Label plots (matplotlib renders of the CSVs). Harmless, regenerable by
    # build_labels.py, and not dataset content -- excluding them also keeps the
    # FORBIDDEN_SUBSTRINGS guard below free to reject every .png outright.
    "**/*.png",
]

# Files that must NOT be present in the upload set, checked explicitly after
# pattern matching. A silently-failing ignore pattern is the failure mode that
# matters here: it does not crash, it just publishes something it shouldn't.
FORBIDDEN_SUBSTRINGS = ["rscd", "frames/", "raw/", ".mp4", ".jpg", ".png"]


def collect(folder: Path, ignore):
    """Resolve what upload_folder would actually send, so --dry-run is truthful."""
    from huggingface_hub.utils import filter_repo_objects

    all_files = [
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*") if p.is_file()
    ]
    return sorted(filter_repo_objects(all_files, ignore_patterns=ignore))


def human(n):
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", required=True, help="your HF username or org")
    ap.add_argument("--dataset-name", default="weather-whiplash")
    ap.add_argument("--model-name", default="weather-whiplash-w-head")
    ap.add_argument("--public", action="store_true",
                    help="create PUBLIC repos (default is private)")
    ap.add_argument("--dry-run", action="store_true",
                    help="list exactly what would upload, touch nothing remote")
    ap.add_argument("--dataset-only", action="store_true")
    ap.add_argument("--model-only", action="store_true")
    args = ap.parse_args()

    data_dir = REPO_ROOT / "data"
    model_dir = REPO_ROOT / "model"
    hub_dir = REPO_ROOT / "hub"

    ds_files = collect(data_dir, IGNORE)
    ds_bytes = sum((data_dir / f).stat().st_size for f in ds_files)
    # Both heads, and both modules needed to use them.
    #
    # w_head_weather.joblib used to be missing, which meant the repo shipped the
    # WORSE model while the card quoted the better one's numbers -- a downloader
    # could not reproduce 0.1227 because the thing that produces it was not
    # there. advice.py is here for the same reason: the card documents a tyre
    # call, and without it the call cannot be made.
    md_files = ["w_head.joblib", "w_head_weather.joblib",
                "temporal.py", "advice.py"]
    md_files = [f for f in md_files if (model_dir / f).exists()]

    # Refuse to proceed if an exclusion leaked. Cheap, and it guards the one
    # mistake that cannot be undone after the fact.
    leaked = [f for f in ds_files
              if any(s in f.lower() for s in FORBIDDEN_SUBSTRINGS)]
    if leaked:
        print("REFUSING TO UPLOAD -- excluded files matched:", file=sys.stderr)
        for f in leaked[:20]:
            print(f"    {f}", file=sys.stderr)
        return 1

    private = not args.public
    ds_id = f"{args.namespace}/{args.dataset_name}"
    md_id = f"{args.namespace}/{args.model_name}"

    print(f"  visibility : {'PRIVATE' if private else '*** PUBLIC ***'}")
    print(f"  dataset    : {ds_id}   {len(ds_files)} files, {human(ds_bytes)}")
    print(f"  model      : {md_id}   {len(md_files)} files")
    print()
    print("  dataset payload:")
    for f in ds_files:
        print(f"    {human((data_dir / f).stat().st_size):>9}  {f}")
    print("\n  model payload:")
    for f in md_files:
        print(f"    {human((model_dir / f).stat().st_size):>9}  {f}")
    print("\n  excluded: data/frames, data/raw, data/rscd_sample, "
          "rscd_probe_feats.npz, rscd_probe.csv")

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

    def card(name):
        """Fill the repo-id placeholders so the published card has real links."""
        import tempfile
        text = (hub_dir / name).read_text(encoding="utf-8")
        text = (text.replace("<namespace>/<dataset-repo>", ds_id)
                    .replace("<namespace>/<model-repo>", md_id)
                    .replace("<namespace>", args.namespace))
        tmp = Path(tempfile.mkdtemp()) / "README.md"
        tmp.write_text(text, encoding="utf-8")
        return tmp

    if not args.model_only:
        api.create_repo(ds_id, repo_type="dataset", private=private, exist_ok=True)
        api.upload_file(path_or_fileobj=card("README_dataset.md"),
                        path_in_repo="README.md", repo_id=ds_id,
                        repo_type="dataset")
        api.upload_folder(folder_path=data_dir, repo_id=ds_id,
                          repo_type="dataset", ignore_patterns=IGNORE,
                          commit_message="Add DINOv2 features and tyre-derived labels")
        print(f"  https://huggingface.co/datasets/{ds_id}")

    if not args.dataset_only:
        api.create_repo(md_id, repo_type="model", private=private, exist_ok=True)
        api.upload_file(path_or_fileobj=card("README_model.md"),
                        path_in_repo="README.md", repo_id=md_id)
        for f in md_files:
            api.upload_file(path_or_fileobj=model_dir / f, path_in_repo=f,
                            repo_id=md_id, commit_message=f"Add {f}")
        print(f"  https://huggingface.co/{md_id}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
