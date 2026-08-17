"""Q1: k*/grow-shrink CDF plots for PURE LINEAR inference layers on the UCI
datasets (Zoo, Car Evaluation, Mushroom, Nursery).

No backbone: the inference layer is fit directly on the datasets' own
ground-truth binary concept labels, so there is no probe and no
representation axis to sweep -- concepts are already the "ideal" bounded
[0,1] values, and the logit/ReLU/probability distinction has no meaning here.
The only axis is the sparsification strategy: dense vs. lasso vs. elastic net
(alpha=0.99) vs. per-concept group lasso.

C* is the default box [0,1]^k intersected with the probability simplex on each
real one-hot attribute group (all four datasets have genuine categorical
attributes -- Zoo 1 group, Car 6, Mushroom 22, Nursery 8), matching the
convention the no-backbone k* table (results/kstar_sweep.csv) already uses.
Because the concepts are bounded AND the bound is declared, Prop 1's
precondition (i) fails throughout Q1 by construction: this regime isolates
what training-time sparsification alone buys, with the bottleneck already in
the favourable representation.

Lambdas come from results/cdf_lambdas.json (calibrate_cdf_lambdas.py); the
repr slot in the cache key is the literal "gt" (ground-truth concepts).

CAVEAT on Zoo: it has 101 instances total, 21 of them test. Its CDF is
therefore over 21 points and its "label F1 within 10% of dense" calibration
budget is correspondingly noisy. Reported as-is rather than dropped, but do
not read fine structure into the Zoo panel.

Usage:
    uv run python kstar_cdf_linear.py [dataset ...] [--refit]
    WORKERS=64 uv run python kstar_cdf_linear.py
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys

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
PENALTY_LIST = ("dense", "lasso", "glasso", "enet")

_DISPLAY = {"zoo": "Zoo", "car": "Car Evaluation", "mushroom": "Mushroom",
            "nursery": "Nursery"}


def load_split(key: str):
    """(C_tr, y_tr, C_te, y_te, groups) from the dataset's own concept labels.
    Rows with no label are already excluded by the loaders; split==0 is train
    and split==2 test, matching every other regime here."""
    loader, root = DATASETS[key]
    d = loader(root)
    tr, te = d.split == 0, d.split == 2
    C, y = d.concept_labels.astype(np.float64), d.labels.astype(int)
    return C[tr], y[tr], C[te], y[te], d.attribute_groups


def run_dataset(key: str, refit: bool = False) -> None:
    cache = load_lambda_cache()
    try:
        C_tr, y_tr, C_te, y_te, groups = load_split(key)
    except (FileNotFoundError, NotADirectoryError) as e:
        print(f"  (skipping {key} -- {e})", flush=True)
        return
    k = C_te.shape[1]
    idx = sample_idx(len(y_te))
    print(f"  {key}: k={k} groups={len(groups)} train={len(y_tr)} test={len(y_te)} "
          f"(CDF over {len(idx)})", flush=True)

    for penalty in PENALTY_LIST:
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
        plot_cdf(kstars, k_total=k,
                 title=f"{_DISPLAY.get(key, key)}, ground-truth concepts ({penalty})",
                 out_path=out_path,
                 subtitle=f"footprint {footprint(W)}/{k}  macro-F1 {f1:.3f}  "
                          f"n={len(idx)}  $\\lambda$={lam:.4g}")


def main() -> None:
    args = sys.argv[1:]
    refit = "--refit" in args
    requested = [a for a in args if a != "--refit"] or list(_DISPLAY)
    for key in requested:
        if key not in _DISPLAY:
            raise SystemExit(f"unknown dataset {key!r}; choices: {list(_DISPLAY)}")
        print(f"=== {key} ===", flush=True)
        run_dataset(key, refit=refit)


if __name__ == "__main__":
    main()
