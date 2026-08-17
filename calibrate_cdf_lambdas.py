"""Pick the sparsity lambdas used by the Q1/Q2/Q3 CDF plots, and cache them in
results/cdf_lambdas.json.

DISTINCT from the lambdas in the k*-sweep TABLES (results/kstar_sweep*.csv),
which come from train.py's own `_pick_lam`/`pick_sparsity_anchors` anchor
search and are left alone. The tables deliberately report a whole
sparsity/F1 tradeoff curve; a CDF plot needs ONE operating point per cell.

The rule: maximize sparsity subject to label F1 being at most 10% worse than
the dense fit's, i.e.

    minimize   footprint(W)
    subject to label_f1 >= 0.90 * dense_label_f1

`label_f1` is ccbm.model.label_f1 = MACRO-averaged F1, evaluated on the
VALIDATION split -- never on test, which is what the CDFs are computed over.
Selecting lambda on the same split the plots report would make the reported F1
optimistically biased and fit lambda to test noise. Datasets without a native
val split (CUB and every UCI set) get one carved out of train by
ccbm.data.ensure_val_split (10% of train, stratified, fixed seed); CelebA,
Derm7pt and WBCAtt ship their own.

Macro (rather than micro) matches `train.py`'s existing anchor search, whose
`pick_sparsity_anchors` targets are ratios of a dense_f1 computed the same
way, with 0.90 among them, so the two lambda families stay methodologically
comparable. Micro is also reported per cell because the choice matters: on
derm7pt the sparse fits score macro ~0.29 against dense ~0.30 (a ~0.03
absolute budget) while micro is ~0.66 against ~0.65 -- essentially flat, so a
micro budget would not constrain anything there.

If a cell has NO val instances (ensure_val_split declines when a class would
be left with no training data), selection falls back to test and says so
loudly in the log -- it is a methodological compromise, not a silent one.

`footprint` = concept COLUMNS with any nonzero weight across ALL classes --
the quantity Prop 2's exact-zero condition speaks to (a concept with a nonzero
weight for even one rival class still arms the landmine). NOT per-class
average support, which is what train.py's scan reports.

Convergence is REPORTED but is NOT part of the constraint, and the reason is
worth recording because an earlier version of this file got it wrong. That
version blamed CUB's 0.10-label-accuracy logit lasso (near chance on 200
classes) on non-convergence and rejected non-converged candidates. Both were
mistakes:

  * Non-convergence here is cosmetic. Measured on wbcatt/prob/lasso at the
    lambda this rule selects, max_iter=5000 reports converged=False yet gives
    exactly the same footprint (5) and macro F1 (0.8999) as a run allowed
    20000 iterations, with the objective agreeing to 9 significant figures.
    The flag tracks "tol=1e-7 on max weight change not met yet", not "model is
    wrong". Even at max_iter=10000, 16/17 cells stayed flagged.
  * CUB's real problem was simply a BAD LAMBDA. Footprint-matching to the
    prob-side config pushed it far past the F1 cliff, and that rule never
    checked accuracy at all. The F1 budget excludes such a lambda by
    construction -- that is the actual fix.

Footprint ties break toward the converged candidate, then toward higher F1,
but a non-converged fit is never rejected outright.

Because each cell is calibrated independently, representations end up at
DIFFERENT footprints: the CDF comparison is "each representation at its own
sparsest deployable operating point", not "all held at equal sparsity". The
achieved footprint is stamped on every plot so this is auditable. It is safe
for the paper's claim only because the effect size is large (wbcatt/dense:
grow-shrink needs 8.15 concepts under probabilities vs 31.00, the entire
bottleneck, under logits).

Selective CBM needs TWO lambdas (lam_w on W, lam_pi on the gate's output), so
it is calibrated on a small joint grid rather than a 1-D scan. Its alpha
(0.99) and dropout rate (0.2) are kept from the paper; lam_w/lam_pi are NOT,
because their published values (8e-4 / 1e-4) were tuned against frozen cosine
similarities in [-1,1] and lam_pi penalizes an output magnitude, making it
scale-dependent -- our activations are logits with std ~3.65.

Usage:
    uv run python calibrate_cdf_lambdas.py [regime ...]   # linear|backbone|vlm|selective
    WORKERS=64 uv run python calibrate_cdf_lambdas.py backbone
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
from sklearn.metrics import f1_score

from ccbm.cdf import (
    ALPHA,
    CALIBRATED_PENALTIES,
    DENSE_LAM,
    MAX_ITER,
    PENALTIES,
    footprint,
    lam_key,
    load_lambda_cache,
    save_lambda_cache,
)
from ccbm.experiments import load_test_features_and_labels
from ccbm.features import feature_path, load_features
from ccbm.model import fit_inference_layer, label_f1
from ccbm.selective import fit_selective_layer, gate
from train import _dense_log_grid

import kstar_cdf as q2
import kstar_cdf_linear as q1
import kstar_cdf_vlm as q3

_F1_BUDGET = 0.90
_GRID_N = 14
_SEED_LAM = 1e-5  # far below any collapse point observed across datasets
# Selective CBM's joint (lam_w, lam_pi) grid. Deliberately coarse: each point
# is a full joint fit of (W, b, o), far more expensive than one FISTA solve.
_SELECTIVE_LAM_W = (1e-4, 8e-4, 4e-3, 2e-2)
_SELECTIVE_LAM_PI = (1e-5, 1e-4, 1e-3)


def _fit(penalty: str, C, y, lam, max_iter: int = MAX_ITER):
    """(W, b, converged). Uses the shared PENALTIES registry so the calibrator
    can never drift from what the plot scripts actually fit."""
    from ccbm.group_lasso import (
        fit_elastic_net_multinomial,
        fit_group_lasso_multinomial,
        fit_lasso_multinomial,
    )

    if penalty == "lasso":
        r = fit_lasso_multinomial(C, y, lam, max_iter=max_iter)
    elif penalty == "glasso":
        r = fit_group_lasso_multinomial(C, y, lam, max_iter=max_iter)
    elif penalty == "enet":
        r = fit_elastic_net_multinomial(C, y, lam, alpha=ALPHA, max_iter=max_iter)
    else:
        raise ValueError(penalty)
    return r.W, r.b, r.converged


def _eval(penalty, C_tr, y_tr, C_sel, y_sel, lam):
    """One grid candidate: (lam, macro_f1, footprint, converged, micro_f1).
    Fit on train, SCORED ON THE SELECTION (validation) SPLIT -- never on test.
    Module-level so ProcessPoolExecutor can pickle it."""
    W, b, conv = _fit(penalty, C_tr, y_tr, lam)
    y_hat = np.argmax(C_sel @ W.T + b, axis=1)
    return (lam, float(label_f1(y_sel, y_hat)), footprint(W), bool(conv),
            float(f1_score(y_sel, y_hat, average="micro", zero_division=0)))


def _bracket(penalty, C_tr, y_tr, growth: float = 3.0, max_steps: int = 30):
    """[lo, hi] spanning this cell's whole sparsification transition: `lo` is
    where the footprint first drops below the unpenalized baseline, `hi` where
    it first hits 0. Cheap max_iter -- only the footprint trend matters."""
    lam, base, lo = _SEED_LAM, None, _SEED_LAM
    for _ in range(max_steps):
        W, _b, _c = _fit(penalty, C_tr, y_tr, lam, max_iter=300)
        fp = footprint(W)
        if base is None:
            base = fp
        if base and fp < 0.95 * base and lo == _SEED_LAM:
            lo = lam
        if fp == 0:
            return lo, lam
        lam *= growth
    return lo, lam


def _selection_split(C_va, y_va, C_te, y_te, tag: str):
    """(C, y) to select lambda on: validation when it exists, else test with a
    loud warning. Never silently falls back -- selecting on the split the CDFs
    are computed over biases the reported F1 and fits lambda to test noise."""
    if C_va is not None and len(y_va) > 0:
        return C_va, y_va
    print(f"  [{tag}] WARNING: no validation instances available; selecting lambda on "
          f"TEST. Reported F1 at this lambda is optimistically biased.", flush=True)
    return C_te, y_te


def dense_reference(C_tr, y_tr, C_sel, y_sel):
    """(macro_f1, micro_f1, footprint) of the dense fit on the SELECTION
    split -- the budget anchor the 90% floor is taken from."""
    W, b = PENALTIES["dense"](C_tr, y_tr, DENSE_LAM)
    y_hat = np.argmax(C_sel @ W.T + b, axis=1)
    return (float(label_f1(y_sel, y_hat)),
            float(f1_score(y_sel, y_hat, average="micro", zero_division=0)),
            footprint(W))


def calibrate_cell(penalty, C_tr, y_tr, C_sel, y_sel, dense_f1, dense_micro, tag) -> dict | None:
    lo, hi = _bracket(penalty, C_tr, y_tr)
    # Widen one growth step below `lo`. _bracket walks lambda by x3 and snaps
    # `lo` to the first step where the footprint visibly dropped, using a cheap
    # 300-iter probe -- so `lo` can land ABOVE the F1 cliff and the grid then
    # misses the feasible region entirely. That left derm7pt/logit/glasso
    # uncalibrated (bracket from 0.0219, every candidate <= 0.3051 against a
    # 0.3589 floor) while lasso/enet on the same data bracketed from 0.00729.
    lo = lo / 3.0
    grid = _dense_log_grid(lo, hi, n=_GRID_N)
    print(f"  [{tag}/{penalty}] bracket [{lo:.3g}, {hi:.3g}], {len(grid)} candidates...",
          flush=True)
    with ProcessPoolExecutor(max_workers=min(_WORKERS, len(grid))) as ex:
        rows = list(ex.map(_eval, *zip(*[(penalty, C_tr, y_tr, C_sel, y_sel, g) for g in grid])))

    floor = _F1_BUDGET * dense_f1
    feasible = [r for r in rows if r[1] >= floor]
    if not feasible:
        print(f"  [{tag}/{penalty}] NO candidate keeps macro-F1 >= {floor:.4f} "
              f"(best {max(r[1] for r in rows):.4f}) -- cell left uncalibrated", flush=True)
        return None
    lam, f1, fp, conv, micro = min(feasible, key=lambda r: (r[2], not r[3], -r[1]))
    print(f"  [{tag}/{penalty}] lam={lam:.6g} footprint={fp} macro-F1={f1:.4f} "
          f"(dense {dense_f1:.4f}, floor {floor:.4f}) micro={micro:.4f} converged={conv}",
          flush=True)
    return {"lam": lam, "footprint": fp, "f1": f1, "micro_f1": micro,
            "dense_f1": dense_f1, "dense_micro": dense_micro, "converged": conv}


def calibrate_selective(C_tr, y_tr, C_sel, y_sel, dense_f1, dense_micro, tag) -> dict | None:
    """Joint (lam_w, lam_pi) grid for Selective CBM: sparsest W subject to the
    same F1 budget. Sequential, not pooled -- each candidate is a full joint
    fit of (W, b, o), so the grid is deliberately small."""
    floor = _F1_BUDGET * dense_f1
    best = None
    for lam_w in _SELECTIVE_LAM_W:
        for lam_pi in _SELECTIVE_LAM_PI:
            res = fit_selective_layer(C_tr, y_tr, lam_w=lam_w, lam_pi=lam_pi)
            P_sel = gate(C_sel, res.o)
            y_hat = np.argmax(P_sel @ res.W.T + res.b, axis=1)
            f1 = float(label_f1(y_sel, y_hat))
            micro = float(f1_score(y_sel, y_hat, average="micro", zero_division=0))
            fp = footprint(res.W)
            active = float((C_sel > res.o).mean())
            print(f"  [{tag}/selective] lam_w={lam_w:.4g} lam_pi={lam_pi:.4g} "
                  f"footprint={fp} macro-F1={f1:.4f} active_frac={active:.3f}", flush=True)
            if f1 >= floor and (best is None or (fp, -f1) < (best["footprint"], -best["f1"])):
                best = {"lam": lam_w, "lam_pi": lam_pi, "footprint": fp, "f1": f1,
                        "micro_f1": micro, "dense_f1": dense_f1, "dense_micro": dense_micro,
                        "active_frac": active, "converged": True}
    if best is None:
        print(f"  [{tag}/selective] NO (lam_w, lam_pi) keeps macro-F1 >= {floor:.4f} "
              f"-- cell left uncalibrated", flush=True)
        return None
    print(f"  [{tag}/selective] CHOSEN lam_w={best['lam']:.6g} lam_pi={best['lam_pi']:.6g} "
          f"footprint={best['footprint']} macro-F1={best['f1']:.4f}", flush=True)
    return best


# --- per-regime drivers -------------------------------------------------------
def run_linear(cache: dict) -> None:
    for key, ds in q1._DATASETS.items():
        print(f"=== linear/{key} ===", flush=True)
        try:
            C_tr, y_tr, C_va, y_va, C_te, y_te, _groups = q1.load_split(key)
        except (FileNotFoundError, NotADirectoryError) as e:
            print(f"  (skipping {key} -- {e})", flush=True)
            continue
        C_sel, y_sel = _selection_split(C_va, y_va, C_te, y_te, f"linear/{key}")
        d_macro, d_micro, d_fp = dense_reference(C_tr, y_tr, C_sel, y_sel)
        print(f"  dense macro-F1={d_macro:.4f} micro-F1={d_micro:.4f} footprint={d_fp} "
              f"(selection split n={len(y_sel)})", flush=True)
        for penalty in ds.penalties:
            if penalty == "dense":
                continue
            r = calibrate_cell(penalty, C_tr, y_tr, C_sel, y_sel, d_macro, d_micro,
                               f"linear/{key}")
            if r:
                cache[lam_key(q1.REGIME, key, q1.REPR, penalty)] = r


def run_backbone(cache: dict, do_selective: bool = True) -> None:
    for key, ds in q2._DATASETS.items():
        print(f"=== backbone/{key} ===", flush=True)
        if not (ds.model_dir / "_probe.pkl").exists():
            print(f"  (skipping {key} -- {ds.model_dir}/_probe.pkl not present)", flush=True)
            continue
        feat = load_features(feature_path(ds.key))
        tr, va = feat["split"] == 0, feat["split"] == 1
        Z_tr, C_gt_tr = feat["features"][tr], feat["concept_labels"][tr]
        y_tr = feat["labels"][tr].astype(int)
        Z_va, y_va = feat["features"][va], feat["labels"][va].astype(int)
        Z_te, y_te = load_test_features_and_labels(feat)
        prob_probe, raw_probe = q2.load_probes(ds, Z_tr, C_gt_tr)
        # Same three representations the plot script builds, on train and on the
        # selection split -- via q2.repr_matrices so the definitions cannot drift.
        M_tr = q2.repr_matrices(prob_probe, raw_probe, Z_tr)
        M_va = q2.repr_matrices(prob_probe, raw_probe, Z_va) if va.any() else {}
        M_te = q2.repr_matrices(prob_probe, raw_probe, Z_te)

        for repr_name, C_tr in M_tr.items():
            C_sel, y_sel = _selection_split(
                M_va.get(repr_name), y_va, M_te[repr_name], y_te, f"{key}/{repr_name}"
            )
            d_macro, d_micro, d_fp = dense_reference(C_tr, y_tr, C_sel, y_sel)
            print(f" [{key}/{repr_name}] dense macro-F1={d_macro:.4f} "
                  f"micro-F1={d_micro:.4f} footprint={d_fp} "
                  f"(selection split n={len(y_sel)})", flush=True)
            for penalty in ds.penalties:
                if penalty == "dense":
                    continue
                r = calibrate_cell(penalty, C_tr, y_tr, C_sel, y_sel, d_macro, d_micro,
                                   f"{key}/{repr_name}")
                if r:
                    cache[lam_key(q2.REGIME, key, repr_name, penalty)] = r

        if do_selective:
            C_tr = raw_probe.raw_activations(Z_tr)
            C_sel, y_sel = _selection_split(
                M_va.get("logit"), y_va, M_te["logit"], y_te, f"{key}/selective"
            )
            d_macro, d_micro, _fp = dense_reference(C_tr, y_tr, C_sel, y_sel)
            r = calibrate_selective(C_tr, y_tr, C_sel, y_sel, d_macro, d_micro, key)
            if r:
                cache[lam_key(q2.REGIME, key, "selective", "enet")] = r


def run_vlm(cache: dict) -> None:
    for vocab in q3.VOCABS:
        print(f"=== vlm/{vocab} ===", flush=True)
        if not q3.scores_path(vocab).exists():
            print(f"  (skipping {vocab} -- scores not present)", flush=True)
            continue
        C_tr, y_tr, C_va, y_va, C_te, y_te = q3.load_scores(vocab)
        C_sel, y_sel = _selection_split(C_va, y_va, C_te, y_te, f"vlm/{vocab}")
        d_macro, d_micro, d_fp = dense_reference(C_tr, y_tr, C_sel, y_sel)
        print(f"  k={C_te.shape[1]} dense macro-F1={d_macro:.4f} micro-F1={d_micro:.4f} "
              f"footprint={d_fp} (selection split n={len(y_sel)})", flush=True)
        for penalty in CALIBRATED_PENALTIES:
            r = calibrate_cell(penalty, C_tr, y_tr, C_sel, y_sel, d_macro, d_micro,
                               f"vlm/{vocab}")
            if r:
                cache[lam_key(q3.REGIME, vocab, q3.REPR, penalty)] = r


def main() -> None:
    requested = sys.argv[1:] or ["linear", "backbone", "vlm"]
    cache = load_lambda_cache()  # extend, never clobber other regimes' entries
    before = len(cache)
    for regime in requested:
        if regime == "linear":
            run_linear(cache)
        elif regime == "backbone":
            run_backbone(cache, do_selective=True)
        elif regime == "selective":
            run_backbone(cache, do_selective=True)
        elif regime == "vlm":
            run_vlm(cache)
        else:
            raise SystemExit(f"unknown regime {regime!r}; "
                             f"choices: linear, backbone, vlm, selective")
        save_lambda_cache(cache)  # checkpoint after each regime

    print(f"\n=== results/cdf_lambdas.json: {len(cache)} cells "
          f"(+{len(cache) - before} this run) ===")
    print(f"{'cell':46s} {'lam':>12s} {'footp':>6s} {'macroF1':>8s} {'(dense)':>8s} {'conv':>5s}")
    for cell in sorted(cache):
        r = cache[cell]
        extra = f" lam_pi={r['lam_pi']:.4g}" if "lam_pi" in r else ""
        print(f"{cell:46s} {r['lam']:>12.6g} {r['footprint']:>6d} {r['f1']:>8.4f} "
              f"{r['dense_f1']:>8.4f} {str(r['converged']):>5s}{extra}")


if __name__ == "__main__":
    main()
