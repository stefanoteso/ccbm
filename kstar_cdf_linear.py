"""Q1: k*/grow-shrink CDF plots for PURE LINEAR inference layers, on ground-
truth concept labels -- no backbone, no probe.

Two dataset families, both fit directly on ground-truth concept labels: the
UCI tabular sets, and the no-backbone variants of Q2's four datasets (same
data as results/<dataset>_no_backbone.csv, re-certified across penalties
instead of one sparsity level).

No representation axis -- concepts are already bounded [0,1] -- only the
sparsification strategy (dense/lasso/enet/glasso; glasso omitted for CelebA,
which has no attribute groups). C* = [0,1]^k + simplex per group: bounded
and declared, so Prop 1's precondition fails throughout Q1 by construction.
This is the CONTROL for Q2. Its penalty comparison is weaker evidence than
Q2's: on car/mushroom, lasso/enet/glasso pick the identical surviving
concept set (only nursery differentiates them).

CAVEAT -- CUB's concepts are CLASS-level (every image of a class shares one
majority-vote vector), so its test split has only ~200 distinct concept
rows despite 5794 instances. Its CDF panel is per-CLASS AXp size weighted by
class frequency, not per-instance like the others; run_dataset() reports the
distinct-row count in the subtitle.

Lambdas come from results/cdf_lambdas.json; the repr slot is "gt".

Usage:
    uv run python kstar_cdf_linear.py [dataset ...] [--refit]
    WORKERS=64 uv run python kstar_cdf_linear.py
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
from dataclasses import dataclass, field

import numpy as np

from ccbm.cdf import OUT_DIR, load_lambda_cache, run_cell, sample_idx
from ccbm.data import DATASETS

REGIME = "linear"
REPR = "gt"  # ground-truth binary concepts; no representation axis in Q1
_ALL_PENALTIES = ("dense", "lasso", "glasso", "enet")
_NO_GLASSO = ("dense", "lasso", "enet")  # CelebA: no real attribute groups


@dataclass(frozen=True)
class DatasetConfig:
    display: str
    penalties: tuple[str, ...] = field(default=_ALL_PENALTIES)


_DATASETS = {
    "car": DatasetConfig("Car Evaluation"),
    "mushroom": DatasetConfig("Mushroom"),
    "nursery": DatasetConfig("Nursery"),
    "cub": DatasetConfig("CUB (no backbone)"),
    "celeba": DatasetConfig("CelebA (no backbone)", penalties=_NO_GLASSO),
    "derm7pt": DatasetConfig("Derm7pt (no backbone)"),
    "wbcatt": DatasetConfig("WBCAtt (no backbone)"),
}


def load_split(key: str):
    """(C_tr, y_tr, C_va, y_va, C_te, y_te, groups) from the dataset's own
    concept labels. The loaders carve a val bucket out of train
    (ccbm.data.ensure_val_split); lambda is selected on val, and only test is
    plotted."""
    loader, root = DATASETS[key]
    d = loader(root)
    tr, va, te = d.split == 0, d.split == 1, d.split == 2
    C, y = d.concept_labels.astype(np.float64), d.labels.astype(int)
    return C[tr], y[tr], C[va], y[va], C[te], y[te], d.attribute_groups


def run_dataset(key: str, refit: bool = False) -> None:
    ds = _DATASETS[key]
    cache = load_lambda_cache()
    try:
        C_tr, y_tr, _C_va, _y_va, C_te, y_te, groups = load_split(key)
    except (FileNotFoundError, NotADirectoryError) as e:
        print(f"  (skipping {key} -- {e})", flush=True)
        return
    k = C_te.shape[1]
    idx = sample_idx(len(y_te))
    print(f"  {key}: k={k} groups={len(groups)} train={len(y_tr)} test={len(y_te)} "
          f"(CDF over {len(idx)})", flush=True)

    n_distinct = len(np.unique(C_te[idx], axis=0))
    n_note = f"n={len(idx)}" if n_distinct == len(idx) else f"n={len(idx)} (\\leq{n_distinct} distinct)"

    for penalty in ds.penalties:
        # box=None -> the default [0,1] box plus a simplex per group, which is
        # the right C* for ground-truth binary concepts with one-hot categories.
        run_cell(
            regime=REGIME, key=key, repr_name=REPR, penalty=penalty,
            C_tr=C_tr, y_tr=y_tr, C_te=C_te, y_te=y_te,
            groups=groups, box=None, idx=idx, cache=cache,
            out_path=OUT_DIR / f"kstar_cdf_linear_{key}_{penalty}.pdf",
            title=f"{ds.display}, ground-truth concepts ({penalty})",
            refit=refit, tag=f"{key}/{penalty}", n_note=n_note,
        )


def main() -> None:
    args = sys.argv[1:]
    refit = "--refit" in args
    requested = [a for a in args if a != "--refit"] or list(_DATASETS)
    for key in requested:
        if key not in _DATASETS:
            raise SystemExit(f"unknown dataset {key!r}; choices: {list(_DATASETS)}")
        print(f"=== {key} ===", flush=True)
        run_dataset(key, refit=refit)


if __name__ == "__main__":
    main()
