from __future__ import annotations

import numpy as np


def save_features(path: str | Path, features: np.ndarray, **arrays: np.ndarray) -> None:
    np.savez_compressed(path, features=features, **arrays)


def load_features(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}
