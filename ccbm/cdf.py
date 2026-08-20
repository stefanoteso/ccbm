"""Shared machinery for the k*/grow-shrink CDF plots, used by all three
regimes:

  * kstar_cdf_linear.py (Q1) -- pure linear inference layers on the UCI sets,
    ground-truth binary concepts, box [0,1] + real one-hot simplices.
  * kstar_cdf.py         (Q2) -- real CLIP backbone, three concept
    representations (probabilities / logits / ReLU) plus Selective CBM.
  * kstar_cdf_vlm.py     (Q3) -- VLM-CBMs on CUB over three vocabularies,
    activations left on the hypersphere, box [-1,1].

Two things live here because getting them inconsistent between regimes would
silently invalidate cross-regime comparisons: the per-instance k*/grow-shrink
driver (same sample size, same seed, same grow-shrink seeds everywhere) and
the penalty registry (same four sparsification strategies, same solver, same
elastic-net alpha).

Lambda cache
------------
Every (regime, dataset, repr, penalty) cell needs its own lambda -- roughly
60 cells across Q1-Q3 -- so they are NOT hardcoded. calibrate_cdf_lambdas.py
writes results/cdf_lambdas.json, keyed "{regime}/{dataset}/{repr}/{penalty}",
and the plot scripts read it; a missing key means that cell is skipped with a
message rather than plotted against a guessed lambda. Fits are deterministic
(FISTA from W=0, fixed sampling seed), so the cache regenerates identically
on any machine -- which matters because results/ is gitignored and does not
travel with the repo.

Cache values are dicts, not bare floats, so a cell can carry more than one
lambda (Selective CBM needs lam_w AND lam_pi) plus the achieved
footprint/F1 for auditability.
"""

from __future__ import annotations

import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ccbm.experiments import grow_shrink_best_seed, minimal_k_star
from ccbm.group_lasso import (
    fit_elastic_net_layer,
    fit_elastic_net_multinomial,
    fit_group_lasso_layer,
    fit_group_lasso_multinomial,
    fit_lasso_layer,
    fit_lasso_multinomial,
)
from ccbm.model import fit_inference_layer, label_f1
from ccbm.parallel import init_single_threaded_worker

OUT_DIR = Path("plots")
LAMBDA_CACHE = Path("results/cdf_lambdas.json")

N_SAMPLE = 1000
SEED = 0
WORKERS = int(os.environ.get("WORKERS", "10"))

# Cells too expensive to certify at N_SAMPLE, keyed by the cell's dataset/vocab
# name. Lives here rather than in a driver so sweep.py and kstar_cdf_vlm.py
# cannot disagree about how many instances a given cell was measured over.
#
# LaBo: 10000 concepts, with k* sitting at ~95% of that (9414-9765 over a
# sample of 4 test instances). grow_shrink's shrink phase is one oracle call
# per fixed concept, so that is ~9500 calls per seed, ~24 min/instance across
# the three seeds -- against 0.4s for the k* binary search on the same
# instance. At 1000 instances that is ~6.5h per config on 62 cores, and LaBo
# has 6 cached configs. Because k* is so tightly concentrated there (a ~3%
# spread), a 100-instance CDF is visually indistinguishable from a
# 1000-instance one at a tenth of the cost. Every plot and CSV stamps its own
# n, so the reduced sample is visible wherever the numbers are read.
N_SAMPLE_OVERRIDES = {"labo_cub_filtered": 100}


def n_sample_for(key: str) -> int:
    """Instances to certify for cell `key` -- N_SAMPLE unless overridden."""
    return N_SAMPLE_OVERRIDES.get(key, N_SAMPLE)

# Elastic-net L1 fraction. 0.99 is the shared default of every mainstream
# method that uses elastic net here (LF-CBM, VLG-CBM, PCBM, UCBM), so it is
# fixed rather than calibrated; only lambda is searched.
ALPHA = 0.99

# Convergence cap for the sparse solvers. 10000 is above the ~9400 FISTA
# needed to meet tol=1e-7 on the wbcatt cells; see calibrate_cdf_lambdas.py's
# docstring on why a non-converged flag here is cosmetic rather than fatal.
MAX_ITER = 10000

SERIES = [
    ("activation", "TopK-Act ($k^\\star$)", "o", "#1b9e77"),
    ("weight", "TopK-Wei ($k^\\star$)", "s", "#d95f02"),
    ("product", "TopK-Prod ($k^\\star$)", "^", "#7570b3"),
    ("gs", "grow-shrink", "D", "#e7298a"),
]

GROW_SHRINK_SEEDS = ("weight", "activation", "product")


# --- penalties ---------------------------------------------------------------
# Single source of truth for the three sparse penalties, at the "multinomial"
# level (returns the full GroupLassoResult, including .converged) --
# calibrate_cdf_lambdas.py reads this directly instead of re-dispatching by
# name off its own copy, so it can never drift from what the plot scripts
# below actually fit.
MULTINOMIAL_FITTERS: dict[str, callable] = {
    "lasso": fit_lasso_multinomial,
    "glasso": fit_group_lasso_multinomial,
    "enet": lambda C, y, lam, **kw: fit_elastic_net_multinomial(C, y, lam, alpha=ALPHA, **kw),
}
CALIBRATED_PENALTIES = ("lasso", "glasso", "enet")
DENSE_LAM = 1.0

# "dense" takes lam=1.0 as a fixed weak L2 and is never calibrated. The other
# three all get their lambda from the cache. These wrap the *_layer variants
# (not MULTINOMIAL_FITTERS above) because they carry the non-convergence
# warnings.warn -- silent for the calibrator's grid search, load-bearing here.
PENALTIES: dict[str, callable] = {
    "dense": lambda C, y, lam: fit_inference_layer(C, y, sparse=False, lam=lam),
    "lasso": lambda C, y, lam: fit_lasso_layer(C, y, lam, max_iter=MAX_ITER, verbose=False),
    "glasso": lambda C, y, lam: fit_group_lasso_layer(C, y, lam, max_iter=MAX_ITER, verbose=False),
    "enet": lambda C, y, lam: fit_elastic_net_layer(
        C, y, lam, alpha=ALPHA, max_iter=MAX_ITER, verbose=False
    ),
}


def footprint(W: np.ndarray) -> int:
    """Concept COLUMNS with any nonzero weight across ALL classes -- the
    quantity Prop 2's exact-zero condition speaks to, and the sparsity
    measure reported alongside every calibrated lambda. NOT per-class average
    support (which is what train.py's own scan reports)."""
    return int(np.sum(np.any(W != 0, axis=0)))


# --- lambda cache ------------------------------------------------------------
def lam_key(regime: str, dataset: str, repr_name: str, penalty: str) -> str:
    return f"{regime}/{dataset}/{repr_name}/{penalty}"


def load_lambda_cache(path: Path = LAMBDA_CACHE) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def save_lambda_cache(cache: dict[str, dict], path: Path = LAMBDA_CACHE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(cache, f, indent=2, sort_keys=True)


# --- k* / grow-shrink --------------------------------------------------------
def _process_chunk(W, b, groups, box, C_chunk, y_chunk):
    out = []
    for c, y in zip(C_chunk, y_chunk):
        y = int(y)
        row = minimal_k_star(W, b, y, c, groups=groups, box=box)
        gs_size, gs_seed = grow_shrink_best_seed(
            W, b, y, c, groups=groups, seed_names=GROW_SHRINK_SEEDS, box=box
        )
        row["gs"] = gs_size
        row["gs_seed"] = gs_seed
        out.append(row)
    return out


def per_instance_kstar(W, b, C, y, groups, box, workers: int = WORKERS) -> dict[str, np.ndarray]:
    """Per-instance minimal heuristic k* (binary search, three heuristics) and
    grow-shrink's own best-of-3-seed weak-CAXp size, all under the SAME box
    and group structure -- so the four series in one plot are directly
    comparable. Also returns "gs_seed" (str per instance, the winning seed
    name) -- unused by the plot scripts but exact per-instance data
    sweep.py's stats need, so it is computed here once rather than in a
    second parallel driver."""
    chunks = [c for c in np.array_split(np.arange(len(y)), workers) if len(c)]
    results: list[dict | None] = [None] * len(y)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_single_threaded_worker) as ex:
        futs = {
            ex.submit(_process_chunk, W, b, groups, box, C[chunk], y[chunk]): chunk
            for chunk in chunks
        }
        for fut in as_completed(futs):
            chunk = futs[fut]
            for local_i, row in zip(chunk, fut.result()):
                results[local_i] = row
    out = {
        key: np.array([r[key] for r in results])
        for key in ("activation", "weight", "product", "gs")
    }
    out["gs_seed"] = [r["gs_seed"] for r in results]
    return out


def sample_idx(n: int, n_sample: int = N_SAMPLE, seed: int = SEED) -> np.ndarray:
    """Fixed-seed test-instance subsample, shared across regimes so CDFs are
    computed over comparable sample sizes."""
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=min(n_sample, n), replace=False)


def plot_cdf(kstars: dict[str, np.ndarray], k_total: int, title: str, out_path: Path,
             subtitle: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ks = np.arange(0, k_total + 1)
    for key, label, marker, color in SERIES:
        arr = kstars[key]
        cdf = np.array([np.mean(arr <= k) for k in ks])
        ax.plot(
            ks, cdf, marker=marker, color=color, label=label, linewidth=1.5,
            markersize=3, markevery=max(1, k_total // 20),
        )
    ax.set_xlabel("k")
    ax.set_ylabel("fraction of instances with $k^\\star \\leq k$")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title, fontsize=9)
    if subtitle:
        # Achieved footprint / F1 / n, so a reader can check that a
        # cross-representation comparison is not just a sparsity difference
        # (each cell is calibrated independently, so footprints DO differ).
        ax.text(0.98, 0.02, subtitle, transform=ax.transAxes, fontsize=6,
                ha="right", va="bottom", color="#555555")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def subtitle(fp: int, k_total: int, f1: float, n_note: str, lam: float, suffix: str = "") -> str:
    """Standard plot_cdf subtitle: footprint/F1/n/lambda, shared by every
    per-cell driver (Q1/Q2/Q3) plus Selective CBM's own cell in kstar_cdf.py.
    `n_note` is the full "n=..." fragment (Q1 sometimes reports a distinct-
    row count instead of a plain n=, see kstar_cdf_linear.py); `suffix` is
    appended verbatim (Q3's "  $C^*=[-1,1]$")."""
    return f"footprint {fp}/{k_total}  macro-F1 {f1:.3f}  {n_note}  $\\lambda$={lam:.4g}{suffix}"


def run_cell(
    *,
    regime: str,
    key: str,
    repr_name: str,
    penalty: str,
    C_tr: np.ndarray,
    y_tr: np.ndarray,
    C_te: np.ndarray,
    y_te: np.ndarray,
    groups: list,
    box,
    idx: np.ndarray,
    cache: dict,
    out_path: Path,
    title: str,
    refit: bool,
    tag: str,
    n_note: str | None = None,
    subtitle_suffix: str = "",
    cached_path: Path | None = None,
) -> None:
    """Shared skip-if-plotted -> resolve lambda -> fit-or-load-cached ->
    evaluate -> k*/grow-shrink -> plot pipeline, used by all three CDF
    drivers (kstar_cdf_linear.py/Q1, kstar_cdf.py/Q2, kstar_cdf_vlm.py/Q3).
    Writes nothing and returns silently if the cell is already plotted, or
    its lambda is missing from results/cdf_lambdas.json.

    `n_note`: overrides the default "n=<len(idx)>" subtitle fragment.
    `subtitle_suffix`: appended verbatim after the lambda fragment.
    `cached_path`: an optional pickled TrainedCBM-like object with .W/.b,
    preferred over fitting when present (Q2's train.py-cached dense.pkl;
    NOT reused for sparse penalties, whose train.py lambdas differ from the
    CDF's own calibrated ones)."""
    if out_path.exists() and not refit:
        print(f"[{tag}] {out_path} present, skipping (--refit to recompute)", flush=True)
        return
    k = C_te.shape[1]
    if penalty == "dense":
        lam = DENSE_LAM
    else:
        entry = cache.get(lam_key(regime, key, repr_name, penalty))
        if entry is None:
            print(f"[{tag}] no lambda in results/cdf_lambdas.json -- run "
                  f"calibrate_cdf_lambdas.py; skipping this cell", flush=True)
            return
        lam = entry["lam"]

    if cached_path is not None and cached_path.exists():
        print(f"[{tag}] loading cached {cached_path}", flush=True)
        with open(cached_path, "rb") as f:
            model = pickle.load(f)
        W, b = model.W, model.b
    else:
        print(f"[{tag}] fitting (lam={lam:.6g})...", flush=True)
        W, b = PENALTIES[penalty](C_tr, y_tr, lam)

    y_hat = np.argmax(C_te @ W.T + b, axis=1)
    f1 = label_f1(y_te, y_hat)
    fp = footprint(W)
    print(f"[{tag}] footprint={fp}/{k} macro-F1={f1:.4f}; computing k* on "
          f"{len(idx)} instances...", flush=True)
    kstars = per_instance_kstar(W, b, C_te[idx], y_hat[idx], groups, box)
    subtitle_text = subtitle(fp, k, f1, n_note or f"n={len(idx)}", lam, subtitle_suffix)
    plot_cdf(kstars, k_total=k, title=title, out_path=out_path, subtitle=subtitle_text)
