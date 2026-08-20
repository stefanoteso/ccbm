from __future__ import annotations

from pathlib import Path

import numpy as np

# The backbone every reported result (train.py/sweep.py's --backbone regime,
# and score_concepts.py's zero-shot scoring) uses.
DEFAULT_CLIP_MODEL = "ViT-L-14-quickgelu"


def feature_path(dataset: str, model: str = DEFAULT_CLIP_MODEL) -> Path:
    """Consolidated CLIP features. Model-keyed so backbones don't collide."""
    return Path(f"features/{dataset}_{model.lower()}_clip.npz")


def chunk_dir(dataset: str, model: str = DEFAULT_CLIP_MODEL) -> Path:
    """Per-batch resumable .npy chunks, before consolidation."""
    return Path(f"features/{dataset}_{model.lower()}_clip_chunks")


def save_features(path: str | Path, features: np.ndarray, **arrays: np.ndarray) -> None:
    np.savez_compressed(path, features=features, **arrays)


def load_features(path: str | Path) -> dict[str, np.ndarray]:
    """Load a cached feature .npz, re-deriving the val bucket.

    embed.py baked `split` into the file, so applying ensure_val_split here
    too keeps the backbone regime on the same split as ccbm.data's loaders
    without re-running the multi-hour CLIP extraction. Idempotent.
    """
    from ccbm.data import ensure_val_split

    with np.load(path) as data:
        out = {k: data[k] for k in data.files}
    if "split" in out and "labels" in out:
        out["split"] = ensure_val_split(out["split"], out["labels"].astype(int))
    return out
