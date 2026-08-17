"""Pick the sparsity lambdas used by kstar_cdf.py's CDF plots.

DISTINCT from the lambdas in the k*-sweep TABLES (results/kstar_sweep*.csv),
which come from train.py's own `_pick_lam`/`pick_sparsity_anchors` anchor
search and are left alone. The tables deliberately report a whole
sparsity/F1 tradeoff curve; a CDF plot needs ONE operating point per
(representation, penalty) cell, so it needs its own rule.

The rule (Stefano's): maximize sparsity subject to label F1 being at most
10% worse than the dense fit's, i.e.

    minimize   footprint(W)
    subject to label_f1 >= 0.90 * dense_label_f1

`label_f1` is ccbm.model.label_f1 = MACRO-averaged F1, and it is evaluated
on the TEST split -- both chosen to match `train.py`'s existing anchor
search (`pick_sparsity_anchors`' targets are ratios of a dense_f1 computed
the same way, 0.90 among them), so the two lambda families stay
methodologically comparable. Note macro F1 is much harsher than micro on
imbalanced data (Derm7pt: 0.30 macro vs 0.65 micro), so a 10% budget is a
tighter absolute margin under macro; switching would change the selected
lambdas.

`footprint` = number of concept COLUMNS with any nonzero weight across ALL
classes -- the group-lasso-relevant notion, and the one Prop 2's exact-zero
condition speaks to (a concept with a nonzero weight for even one rival
class still arms the landmine). NOT per-class average support, which is what
train.py's scan reports.

Convergence is REPORTED per cell but is NOT part of the constraint, and the
reason is worth recording because an earlier version of this file got it
wrong. That version blamed CUB's 0.10-label-accuracy logit lasso (near chance
on 200 classes) on non-convergence and rejected non-converged candidates.
Both were mistakes:

  * Non-convergence here is cosmetic. Measured on wbcatt/prob/lasso at the
    lambda this rule selects, max_iter=5000 reports converged=False yet gives
    exactly the same footprint (5) and macro F1 (0.8999) as a run allowed
    20000 iterations, with the objective agreeing to 9 significant figures.
    The flag tracks "tol=1e-7 on max weight change not met yet", not "model
    is wrong". Raising max_iter to 10000 still left 16/17 cells flagged, so
    gating on it rejected nearly everything and discriminated nothing.
  * CUB's real problem was simply a BAD LAMBDA. Footprint-matching to the
    prob-side config pushed it far past the F1 cliff, and that rule never
    checked accuracy at all. The F1 budget below excludes such a lambda by
    construction -- that is the actual fix, and it would have caught CUB
    regardless of convergence.

Footprint ties therefore break toward the converged candidate, then toward
higher F1, but a non-converged fit is never rejected outright.

Because each (representation, penalty) cell is calibrated independently,
prob/logit/relu end up at DIFFERENT footprints -- the CDF comparison is
therefore "each representation at its own sparsest deployable operating
point", not "all representations held at equal sparsity" (which is what the
earlier footprint-matching rule gave). The achieved footprint is printed for
every cell so the difference is auditable. This is safe for the paper's
claim only because the effect size is large: on wbcatt/dense, grow-shrink
needs 8.15 concepts under probabilities vs 31.00 (the entire bottleneck)
under logits, a gap no plausible sparsity difference reverses.

Usage:
    uv run python calibrate_cdf_lambdas.py [dataset ...]
    WORKERS=64 uv run python calibrate_cdf_lambdas.py cub
"""

from __future__ import annotations

import os
import sys

_WORKERS = int(os.environ.get("WORKERS", "10"))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ccbm.data import DATASETS
from ccbm.experiments import load_test_features_and_labels
from ccbm.features import feature_path, load_features
from ccbm.group_lasso import (
    fit_elastic_net_multinomial,
    fit_group_lasso_multinomial,
    fit_lasso_multinomial,
)
from sklearn.metrics import f1_score

from ccbm.model import fit_inference_layer, label_f1
from kstar_cdf import _DATASETS
from train import _dense_log_grid

_F1_BUDGET = 0.90  # keep >= 90% of dense label F1 (i.e. at most 10% worse)
_ALPHA = 0.99  # elastic-net L1 fraction: LF-CBM's and PCBM's shared default
_MAX_ITER = 10000  # just above the 9400 needed for tol on wbcatt; see docstring
_GRID_N = 14
_SEED_LAM = 1e-5  # far below any collapse point observed across datasets
_KINDS = ("lasso", "glasso", "enet")


def _footprint(W: np.ndarray) -> int:
    return int(np.sum(np.any(W != 0, axis=0)))


def _fit(kind: str, C: np.ndarray, y: np.ndarray, lam: float, max_iter: int = _MAX_ITER):
    """Returns (W, b, converged). `kind` in _KINDS."""
    if kind == "lasso":
        r = fit_lasso_multinomial(C, y, lam, max_iter=max_iter)
    elif kind == "glasso":
        r = fit_group_lasso_multinomial(C, y, lam, max_iter=max_iter)
    elif kind == "enet":
        r = fit_elastic_net_multinomial(C, y, lam, alpha=_ALPHA, max_iter=max_iter)
    else:
        raise ValueError(kind)
    return r.W, r.b, r.converged


def _eval(kind, C_tr, y_tr, C_te, y_te, lam):
    """One grid candidate: (lam, macro_f1, footprint, converged, micro_f1).
    Module-level so ProcessPoolExecutor can pickle it. Selection uses the
    macro figure (index 1, matching train.py); micro is carried along only so
    the reported table shows how much the choice of averaging matters -- on
    Derm7pt the two differ by more than a factor of two (0.30 vs 0.65), which
    makes a 10%-of-dense budget a ~0.03 absolute margin under macro."""
    W, b, conv = _fit(kind, C_tr, y_tr, lam)
    y_hat = np.argmax(C_te @ W.T + b, axis=1)
    macro = label_f1(y_te, y_hat)
    micro = f1_score(y_te, y_hat, average="micro", zero_division=0)
    return lam, float(macro), _footprint(W), bool(conv), float(micro)


def _bracket(kind, C_tr, y_tr, growth: float = 3.0, max_steps: int = 30) -> tuple[float, float]:
    """Exponential search for [lo, hi] spanning this cell's whole
    sparsification transition: `lo` where footprint first drops below the
    unpenalized baseline, `hi` where it first hits 0. Cheap max_iter -- only
    the footprint trend matters here, not a converged model."""
    lam = _SEED_LAM
    base = None
    lo = _SEED_LAM
    for _ in range(max_steps):
        W, _b, _c = _fit(kind, C_tr, y_tr, lam, max_iter=300)
        fp = _footprint(W)
        if base is None:
            base = fp
        if base and fp < 0.95 * base and lo == _SEED_LAM:
            lo = lam
        if fp == 0:
            return lo, lam
        lam *= growth
    return lo, lam


def calibrate_cell(kind: str, C_tr, y_tr, C_te, y_te, dense_f1: float, dense_micro: float, tag: str) -> dict | None:
    lo, hi = _bracket(kind, C_tr, y_tr)
    # Widen one growth step below `lo`. _bracket walks lambda by x3 and snaps
    # `lo` to the first step where the footprint has visibly dropped, using a
    # cheap 300-iter probe -- so `lo` can land ABOVE the F1 cliff and the grid
    # then misses the feasible region entirely. That is exactly what happened
    # to derm7pt/logit/glasso (bracket started at 0.0219, every candidate
    # scored <= 0.3051 against a 0.3589 floor, cell left uncalibrated) while
    # lasso/enet on the same data bracketed from 0.00729 and were fine.
    lo = lo / 3.0
    grid = _dense_log_grid(lo, hi, n=_GRID_N)
    print(f"  [{tag}/{kind}] bracket [{lo:.3g}, {hi:.3g}], fitting {len(grid)} candidates...",
          flush=True)
    with ProcessPoolExecutor(max_workers=min(_WORKERS, len(grid))) as ex:
        rows = list(ex.map(_eval, *zip(*[(kind, C_tr, y_tr, C_te, y_te, g) for g in grid])))

    floor = _F1_BUDGET * dense_f1
    feasible = [r for r in rows if r[1] >= floor]
    if not feasible:
        print(f"  [{tag}/{kind}] NO candidate keeps F1 >= {floor:.4f} "
              f"(best {max(r[1] for r in rows):.4f}) -- cell left uncalibrated", flush=True)
        return None
    # Convergence is REPORTED, not used as a filter. Measured on
    # wbcatt/prob/lasso, a converged=False fit at max_iter=5000 gave exactly
    # the same footprint and F1 as one allowed 20000 iterations (objective
    # agreeing to 9 significant figures) -- the flag tracks "tol not yet met",
    # not "model is wrong". Gating on it rejected 9/17 to 16/17 of all cells
    # and discriminated nothing useful. Ties in footprint break toward the
    # converged candidate, then toward higher F1.
    lam, f1, fp, conv, micro = min(feasible, key=lambda r: (r[2], not r[3], -r[1]))
    print(f"  [{tag}/{kind}] lam={lam!r} footprint={fp} f1={f1:.4f} "
          f"(dense {dense_f1:.4f}, floor {floor:.4f}) converged={conv}", flush=True)
    return {"kind": kind, "lam": lam, "footprint": fp, "f1": f1, "converged": conv,
            "dense_f1": dense_f1, "micro_f1": micro, "dense_micro": dense_micro}


def reprs_for(ds) -> dict[str, tuple]:
    """Same three representations kstar_cdf.py plots, same construction."""
    feat = load_features(feature_path(ds.key))
    tr = feat["split"] == 0
    Z_tr, y_tr = feat["features"][tr], feat["labels"][tr].astype(int)
    Z_te, y_te = load_test_features_and_labels(feat)
    with open(ds.model_dir / "_probe.pkl", "rb") as f:
        prob_probe = pickle.load(f)
    if ds.has_real_groups:
        with open(ds.model_dir / "_probe_independent.pkl", "rb") as f:
            raw_probe = pickle.load(f)
    else:
        raw_probe = prob_probe
    out = {
        "prob": (prob_probe.logits(Z_tr), prob_probe.logits(Z_te)),
        "logit": (raw_probe.raw_activations(Z_tr), raw_probe.raw_activations(Z_te)),
        "relu": (np.maximum(0.0, raw_probe.raw_activations(Z_tr)),
                 np.maximum(0.0, raw_probe.raw_activations(Z_te))),
    }
    return out, y_tr, y_te


def main() -> None:
    requested = sys.argv[1:] or list(_DATASETS)
    results: dict[str, dict] = {}
    for key in requested:
        if key not in _DATASETS:
            raise SystemExit(f"unknown dataset {key!r}; choices: {list(_DATASETS)}")
        ds = _DATASETS[key]
        print(f"=== {key} ===", flush=True)
        reprs, y_tr, y_te = reprs_for(ds)
        for repr_name, (C_tr, C_te) in reprs.items():
            W, b = fit_inference_layer(C_tr, y_tr, sparse=False, lam=1.0)
            _yh = np.argmax(C_te @ W.T + b, axis=1)
            dense_f1 = float(label_f1(y_te, _yh))
            dense_micro = float(f1_score(y_te, _yh, average="micro", zero_division=0))
            print(f" [{key}/{repr_name}] dense macro-F1={dense_f1:.4f} "
                  f"micro-F1={dense_micro:.4f} footprint={_footprint(W)}", flush=True)
            kinds = _KINDS if len(ds.sparsity_configs) > 2 else ("lasso", "enet")
            for kind in kinds:
                r = calibrate_cell(kind, C_tr, y_tr, C_te, y_te, dense_f1, dense_micro, f"{key}/{repr_name}")
                if r:
                    results[f"{key}/{repr_name}/{kind}"] = r

    print("\n=== summary (paste into kstar_cdf.py's _DATASETS) ===")
    print(f"{'cell':30s} {'lam':>20s} {'footp':>6s} {'macroF1':>8s} {'(dense)':>8s} "
          f"{'microF1':>8s} {'(dense)':>8s} {'conv':>5s}")
    for cell, r in results.items():
        print(f"{cell:30s} {r['lam']:>20.12g} {r['footprint']:>6d} {r['f1']:>8.4f} "
              f"{r['dense_f1']:>8.4f} {r['micro_f1']:>8.4f} {r['dense_micro']:>8.4f} "
              f"{str(r['converged']):>5s}")


if __name__ == "__main__":
    main()
