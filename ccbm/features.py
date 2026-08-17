from __future__ import annotations

from pathlib import Path

import numpy as np

# The backbone every reported result (train.py/sweep.py's --backbone regime,
# and score_concepts.py's zero-shot scoring) uses.
DEFAULT_CLIP_MODEL = "ViT-L-14-quickgelu"


def feature_path(dataset: str, model: str = DEFAULT_CLIP_MODEL) -> Path:
    """Where embed.py writes (and train.py/sweep.py read) a dataset's
    consolidated CLIP features -- keyed by model so different backbones
    never overwrite each other's .npz for the same dataset."""
    return Path(f"features/{dataset}_{model.lower()}_clip.npz")


def chunk_dir(dataset: str, model: str = DEFAULT_CLIP_MODEL) -> Path:
    """Where embed.py writes per-batch resumable .npy chunks before
    consolidation -- same model-keyed naming as feature_path."""
    return Path(f"features/{dataset}_{model.lower()}_clip_chunks")


def save_features(path: str | Path, features: np.ndarray, **arrays: np.ndarray) -> None:
    np.savez_compressed(path, features=features, **arrays)


def load_features(path: str | Path) -> dict[str, np.ndarray]:
    """Load a cached feature .npz, ensuring a validation bucket exists.

    embed.py baked `split` into the .npz when the features were extracted, so
    the array on disk predates ccbm.data.ensure_val_split -- CUB's in
    particular is 0/2 only. Re-deriving the val bucket here (deterministically,
    from the labels already in the file) keeps the backbone regime on exactly
    the same split as the loaders in ccbm.data, without re-running the
    multi-hour CLIP extraction. The helper is idempotent and a no-op for
    datasets whose native split already has a val bucket (CelebA, Derm7pt,
    WBCAtt).

    NOTE this shrinks the train portion by ~10% for CUB and the UCI sets
    relative to earlier runs, so cached models/probes fit before this change
    were trained on slightly more data; refit them (REFIT=--refit) for exact
    consistency.
    """
    from ccbm.data import ensure_val_split

    with np.load(path) as data:
        out = {k: data[k] for k in data.files}
    if "split" in out and "labels" in out:
        out["split"] = ensure_val_split(out["split"], out["labels"].astype(int))
    return out
