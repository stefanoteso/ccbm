"""Uniform ${dataset}_${no_backbone|backbone} naming convention for cached
models and results CSVs, shared by train.py, sweep.py, and
plot_kstar_sparsity.py."""

from __future__ import annotations


def _suffix(backbone: bool) -> str:
    return "backbone" if backbone else "no_backbone"


def model_dir(dataset: str, backbone: bool) -> str:
    """Cached-model dir: models/<dataset>_{no_backbone,backbone}."""
    return f"models/{dataset}_{_suffix(backbone)}"


def csv_path(dataset: str, backbone: bool) -> str:
    """Results-CSV path: results/<dataset>_{no_backbone,backbone}.csv
    (--backbone runs write no CSV, only cached models -- see
    train.py's _load_backbone -- but the naming convention is shared)."""
    return f"results/{dataset}_{_suffix(backbone)}.csv"


def model_dir_vlm(dataset: str, vocab: str) -> str:
    """Cached-model dir for train.py's --vlm-vocab (weak/zero-shot CLIP
    concept scores) regime: models/<dataset>_weak_vlm_<vocab>. Kept separate
    from model_dir's boolean convention since this is a third, non-boolean
    axis (which vocabulary)."""
    return f"models/{dataset}_weak_vlm_{vocab}"
