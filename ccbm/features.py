from __future__ import annotations

from pathlib import Path

import numpy as np

# The backbone every reported result (train.py/sweep.py's --backbone regime)
# uses. ConvNext-Base (embed.py's other MODELS option) is reserved for the
# natural-CAXp outer-approximation work -- IBP/zonotope bound propagation
# degrades far less through conv+ReLU than through ViT self-attention -- and
# is never read by train.py/sweep.py, only ad-hoc by that future experiment.
DEFAULT_CLIP_MODEL = "ViT-L-14-quickgelu"


def feature_path(dataset: str, model: str = DEFAULT_CLIP_MODEL) -> Path:
    """Where embed.py writes (and train.py/sweep.py read) a dataset's
    consolidated CLIP features -- keyed by model so different backbones
    (e.g. ConvNext-Base for the natural-CAXp work) never overwrite each
    other's .npz for the same dataset."""
    return Path(f"features/{dataset}_{model.lower()}_clip.npz")


def chunk_dir(dataset: str, model: str = DEFAULT_CLIP_MODEL) -> Path:
    """Where embed.py writes per-batch resumable .npy chunks before
    consolidation -- same model-keyed naming as feature_path."""
    return Path(f"features/{dataset}_{model.lower()}_clip_chunks")


def save_features(path: str | Path, features: np.ndarray, **arrays: np.ndarray) -> None:
    np.savez_compressed(path, features=features, **arrays)


def load_features(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}
