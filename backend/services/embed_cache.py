"""
On-disk cache for DINOv2 embeddings.

Embedding is the only expensive step in the pipeline -- 170 ms/frame on CPU, so
an 8-minute clip at 1 fps is ~80 s, against milliseconds for everything after it.
Analysing the same input twice pays that twice for a bit-identical answer, which
is the common case in a demo: the same race, or the same clip, run repeatedly.

Keyed on CONTENT, not name. For an upload that means the sha256 of the bytes, so
the same file re-uploaded under a different name still hits. For a dataset race
it is the tag plus the manifest's mtime and size, so re-extracting a race
correctly misses.

The preprocessing contract is part of the key. Crop fraction, short side,
backbone and feature dim all change what the vectors mean, and a cache that
ignored them would silently serve features the head has never seen -- the exact
failure the bundle records those values to prevent.
"""

import hashlib
import time
from pathlib import Path

import numpy as np

from backend.config import settings


def _cache_dir() -> Path:
    d = settings.embed_cache_dir
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fingerprint(parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode())
        h.update(b"\x00")
    return h.hexdigest()[:32]


def key_for_bundle(bundle) -> tuple:
    """The preprocessing contract, as key material."""
    return (bundle["backbone"], bundle["feature_dim"],
            bundle["crop_left_frac"], bundle["short_side"])


def key_for_file(path: Path, interval_s, bundle) -> str:
    """sha256 of the file contents, so a rename or re-upload still hits."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return _fingerprint((h.hexdigest(), interval_s, *key_for_bundle(bundle)))


def key_for_race(tag: str, bundle) -> str:
    """
    Tag plus the manifest's size and mtime.

    Re-extracting a race rewrites its manifest, so the key moves and the stale
    entry is simply never read again.
    """
    man = settings.frames_dir / tag / "manifest.csv"
    stat = man.stat() if man.exists() else None
    return _fingerprint((
        "race", tag,
        stat.st_size if stat else 0,
        int(stat.st_mtime) if stat else 0,
        *key_for_bundle(bundle),
    ))


def get(key: str):
    """-> (X, times) or None."""
    p = _cache_dir() / f"{key}.npz"
    if not p.exists():
        return None
    try:
        with np.load(p) as z:
            X, times = z["X"], z["times"]
    except Exception:
        # A truncated file from an interrupted write is not worth a 500.
        p.unlink(missing_ok=True)
        return None
    p.touch()          # mark as recently used, for eviction
    return X, times


def put(key: str, X, times) -> None:
    d = _cache_dir()
    p = d / f"{key}.npz"
    tmp = d / f"{key}.{time.time_ns()}.tmp.npz"
    # Write then rename: a crash mid-write must not leave a half file that a
    # later run would load as if it were complete.
    np.savez(tmp, X=np.asarray(X, dtype=np.float32),
             times=np.asarray(times, dtype=float))
    tmp.replace(p)
    _evict(d)


def _evict(d: Path) -> None:
    """Keep the cache under the configured budget, oldest-used first."""
    budget = settings.embed_cache_max_bytes
    if budget <= 0:
        return
    files = sorted(d.glob("*.npz"), key=lambda p: p.stat().st_mtime)
    total = sum(p.stat().st_size for p in files)
    while total > budget and files:
        victim = files.pop(0)
        total -= victim.stat().st_size
        victim.unlink(missing_ok=True)


def stats() -> dict:
    d = _cache_dir()
    files = list(d.glob("*.npz"))
    return {"entries": len(files),
            "bytes": sum(p.stat().st_size for p in files),
            "budget_bytes": settings.embed_cache_max_bytes}
