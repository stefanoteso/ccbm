"""Pick the sparsity lambdas used by the Q1/Q2/Q3 CDF plots, and cache them in
results/cdf_lambdas.json.

The rule:

    minimize   footprint(W)
    subject to label_f1 >= 0.90 * dense_label_f1

`label_f1` is MACRO F1, on the VALIDATION split -- never test, which is what
the CDFs report over, or selection would be optimistically biased. Falls back
to test (loudly logged) only if a cell has no val instances at all.

Convergence is reported but NOT part of the constraint -- it is cosmetic
here (tracks "tol not met yet", not "model is wrong"); ties break toward the
converged candidate, then higher F1, but a non-converged fit is never
rejected.

Each cell is calibrated independently, so representations end up at
DIFFERENT footprints -- this is "each at its own sparsest deployable point",
not equal sparsity. The achieved footprint is recorded per cell in the cache.

Selective CBM needs TWO lambdas (lam_w, lam_pi), calibrated on a small joint
grid. lam_w/lam_pi are NOT the paper's published values -- those were tuned
against cosine similarities in [-1,1] and lam_pi is scale-dependent, so they
don't transfer to our logits.

Usage:
    uv run python calibrate_cdf_lambdas.py [regime ...]   # linear|backbone|vlm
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
    CALIBRATED_PENALTIES,
    DENSE_LAM,
    MAX_ITER,
    MULTINOMIAL_FITTERS,
    PENALTIES,
    lam_key,
    load_lambda_cache,
    save_lambda_cache,
)
from ccbm.experiments import load_test_features_and_labels
from ccbm.features import feature_path, load_features
from ccbm.model import label_f1
from ccbm.selective import fit_selective_layer, gate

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


def footprint(W: np.ndarray) -> int:
    """Concept columns with any nonzero weight across ALL classes -- what
    Prop 2's exact-zero condition speaks to, and the objective below."""
    return int(np.sum(np.any(W != 0, axis=0)))


def _dense_log_grid(lo: float, hi: float, n: int, mid_bias: float = 1.6) -> list[float]:
    """`n` points spanning [lo, hi], log-spaced but denser toward the middle
    (mid_bias > 1) -- a plain geomspace can straddle the narrow F1-collapse
    region and starve the search of distinct footprints."""
    u = np.linspace(-1.0, 1.0, n)
    warped = np.sign(u) * np.abs(u) ** mid_bias
    log_lo, log_hi = np.log(lo), np.log(hi)
    log_mid, half_span = (log_lo + log_hi) / 2, (log_hi - log_lo) / 2
    return sorted(np.exp(log_mid + warped * half_span).tolist())


def _fit(penalty: str, C, y, lam, max_iter: int = MAX_ITER):
    """(W, b, converged). Reads ccbm.cdf.MULTINOMIAL_FITTERS -- the same
    registry PENALTIES is built from -- so the calibrator cannot drift from
    what the plot scripts actually fit."""
    r = MULTINOMIAL_FITTERS[penalty](C, y, lam, max_iter=max_iter)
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
    # Widen one growth step below `lo`: _bracket's cheap probe can snap `lo`
    # above the F1 cliff, making the grid miss the feasible region entirely.
    lo = lo / 3.0
    grid = _dense_log_grid(lo, hi, _GRID_N)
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


def run_backbone(cache: dict) -> None:
    for key, ds in q2._DATASETS.items():
        print(f"=== backbone/{key} ===", flush=True)
        if not feature_path(ds.key).exists():
            print(f"  (skipping {key} -- {feature_path(ds.key)} not present)", flush=True)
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

        C_tr = raw_probe.raw_activations(Z_tr)
        C_sel, y_sel = _selection_split(
            M_va.get("logit"), y_va, M_te["logit"], y_te, f"{key}/selective"
        )
        d_macro, d_micro, _fp = dense_reference(C_tr, y_tr, C_sel, y_sel)
        r = calibrate_selective(C_tr, y_tr, C_sel, y_sel, d_macro, d_micro, key)
        if r:
            cache[lam_key(q2.REGIME, key, "selective", "enet")] = r


def run_vlm(cache: dict) -> None:
    for vocab, (_display, dataset) in q3.VOCABS.items():
        print(f"=== vlm/{vocab} ===", flush=True)
        if not q3.scores_path(vocab, dataset).exists():
            print(f"  (skipping {vocab} -- scores not present)", flush=True)
            continue
        C_tr, y_tr, C_va, y_va, C_te, y_te = q3.load_scores(vocab, dataset)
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
            run_backbone(cache)
        elif regime == "vlm":
            run_vlm(cache)
        else:
            raise SystemExit(f"unknown regime {regime!r}; choices: linear, backbone, vlm")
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
