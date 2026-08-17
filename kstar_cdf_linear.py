"""Q1: k*/grow-shrink CDF plots for PURE LINEAR inference layers, on ground-
truth concept labels -- no backbone, no probe.

Two families of datasets, both fit directly on their own ground-truth
concept labels (no CLIP embedding involved at all):

  * the UCI tabular sets (Car Evaluation, Mushroom, Nursery), and
  * the no-backbone variants of the four datasets Q2 also studies with a real
    CLIP backbone (CUB, CelebA, Derm7pt, WBCAtt) -- the same ground-truth
    concept_labels/split ccbm.data's loaders already produce, and the same
    ones results/<dataset>_no_backbone.csv (reproduce.sh Phase 2, train.py
    without --backbone) reports label/concept F1 for. This is deliberately
    the SAME data as that table, just re-certified across dense/lasso/
    elastic-net/group-lasso for the CDF rather than a single sparsity level.

There is no representation axis to sweep in either family: concepts are
already the "ideal" bounded [0,1] values (one-hot groups sum to 1), so the
logit/ReLU/probability distinction Q2 studies has no meaning here. The only
axis is the sparsification strategy: dense vs. lasso vs. elastic net
(alpha=0.99) vs. per-concept group lasso -- omitted for CelebA, which has no
real attribute groups at all, making group lasso redundant with plain lasso
on singleton "groups" (the same reasoning as Q2's _NO_GLASSO).

C* is the default box [0,1]^k intersected with the probability simplex on
each real one-hot attribute group. Because the concepts are bounded AND the
bound is declared, Prop 1's precondition (i) fails throughout Q1 by
construction: this regime is the CONTROL for Q2 -- it establishes that
compact AXps exist at all once the representation is bounded and declared,
before Q2 shows what happens when that's taken away. Its own penalty
comparison is weaker evidence than Q2's: measured on the UCI sets, lasso/
elastic-net/group-lasso select the IDENTICAL surviving concept set on car and
mushroom (only nursery differentiates them) -- the data-forced support is
achievable by every penalty there, so this axis mainly matters on the larger,
messier real-world sets (CelebA/Derm7pt/WBCAtt; see the CUB caveat below).

CAVEAT -- CUB's ground-truth concepts are CLASS-LEVEL, not per-image: CUB's
loader assigns every image of a class the same majority-vote attribute
vector (concept_labels = class_attrs[labels]), so its no-backbone test split
has only ~200 distinct concept rows (one per class) despite 5794 rows and a
1000-instance CDF sample. The CUB panel is therefore a CDF over per-CLASS
AXp size, weighted by class frequency, not a per-instance CDF like the other
six panels -- run_dataset() reports the distinct-row count in the plot
subtitle so this travels with the numbers. It is still the same data
results/cub_no_backbone.csv reports, just re-certified across penalties.

Lambdas come from results/cdf_lambdas.json (calibrate_cdf_lambdas.py); the
repr slot in the cache key is the literal "gt" (ground-truth concepts).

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

from ccbm.cdf import (
    DENSE_LAM,
    OUT_DIR,
    PENALTIES,
    footprint,
    lam_key,
    load_lambda_cache,
    per_instance_kstar,
    plot_cdf,
    sample_idx,
)
from ccbm.data import DATASETS
from ccbm.model import label_f1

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

    for penalty in ds.penalties:
        out_path = OUT_DIR / f"kstar_cdf_linear_{key}_{penalty}.pdf"
        if out_path.exists() and not refit:
            print(f"[{key}/{penalty}] {out_path} present, skipping (--refit to recompute)",
                  flush=True)
            continue
        if penalty == "dense":
            lam = DENSE_LAM
        else:
            entry = cache.get(lam_key(REGIME, key, REPR, penalty))
            if entry is None:
                print(f"[{key}/{penalty}] no lambda in results/cdf_lambdas.json -- run "
                      f"calibrate_cdf_lambdas.py; skipping this cell", flush=True)
                continue
            lam = entry["lam"]

        print(f"[{key}/{penalty}] fitting (lam={lam:.6g})...", flush=True)
        W, b = PENALTIES[penalty](C_tr, y_tr, lam)
        y_hat = np.argmax(C_te @ W.T + b, axis=1)
        f1 = label_f1(y_te, y_hat)
        print(f"[{key}/{penalty}] footprint={footprint(W)}/{k} macro-F1={f1:.4f}; "
              f"computing k* on {len(idx)} instances...", flush=True)
        # box=None -> the default [0,1] box plus a simplex per group, which is
        # the right C* for ground-truth binary concepts with one-hot categories.
        kstars = per_instance_kstar(W, b, C_te[idx], y_hat[idx], groups, None)
        n_distinct = len(np.unique(C_te[idx], axis=0))
        n_note = f"n={len(idx)}" if n_distinct == len(idx) else f"n={len(idx)} (\\leq{n_distinct} distinct)"
        plot_cdf(kstars, k_total=k,
                 title=f"{ds.display}, ground-truth concepts ({penalty})",
                 out_path=out_path,
                 subtitle=f"footprint {footprint(W)}/{k}  macro-F1 {f1:.3f}  "
                          f"{n_note}  $\\lambda$={lam:.4g}")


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
