"""Shared machinery for the k*/grow-shrink CDF plots (Q1 kstar_cdf_linear.py,
Q2 kstar_cdf.py, Q3 kstar_cdf_vlm.py).

The k*/grow-shrink driver and the penalty registry live here so the three
regimes stay comparable -- letting them drift would silently invalidate
cross-regime comparisons.

Lambdas are per (regime, dataset, repr, penalty) cell and are NOT hardcoded:
calibrate_cdf_lambdas.py writes results/cdf_lambdas.json, the plot scripts
read it, and a missing key skips that cell rather than guessing. Cache values
are dicts so a cell can carry more than one lambda (Selective CBM needs
lam_w and lam_pi) plus the achieved footprint/F1.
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
FIT_CACHE_DIR = Path("models/cdf_fits")

N_SAMPLE = 1000
SEED = 0
WORKERS = int(os.environ.get("WORKERS", "10"))

# Cells too expensive to certify at N_SAMPLE. Lives here, not in a driver, so
# sweep.py and kstar_cdf_vlm.py can't report different n for the same cell.
# LaBo: ~10k concepts with k* at ~95% of them, so grow_shrink costs ~24
# min/instance. k* is tightly concentrated there, so 100 instances suffice.
N_SAMPLE_OVERRIDES = {"labo_cub_filtered": 100}


def n_sample_for(key: str) -> int:
    """Instances to certify for cell `key` -- N_SAMPLE unless overridden."""
    return N_SAMPLE_OVERRIDES.get(key, N_SAMPLE)

# Elastic-net L1 fraction: the shared default of LF-CBM/VLG-CBM/PCBM/UCBM.
# Fixed rather than calibrated; only lambda is searched.
ALPHA = 0.99

# Convergence cap for the sparse solvers. A non-converged flag here is
# cosmetic, not fatal -- see calibrate_cdf_lambdas.py.
MAX_ITER = 10000

SERIES = [
    ("activation", "TopK-Act ($k^\\star$)", "o", "#1b9e77"),
    ("weight", "TopK-Wei ($k^\\star$)", "s", "#d95f02"),
    ("product", "TopK-Prod ($k^\\star$)", "^", "#7570b3"),
    ("gs", "grow-shrink", "D", "#e7298a"),
]

GROW_SHRINK_SEEDS = ("weight", "activation", "product")


# --- penalties ---------------------------------------------------------------
# Single source of truth for the sparse penalties. calibrate_cdf_lambdas.py
# reads this directly (it needs .converged) so it can't drift from PENALTIES.
MULTINOMIAL_FITTERS: dict[str, callable] = {
    "lasso": fit_lasso_multinomial,
    "glasso": fit_group_lasso_multinomial,
    "enet": lambda C, y, lam, **kw: fit_elastic_net_multinomial(C, y, lam, alpha=ALPHA, **kw),
}
CALIBRATED_PENALTIES = ("lasso", "glasso", "enet")
DENSE_LAM = 1.0

# "dense" is a fixed weak L2, never calibrated. Wraps the *_layer variants
# (not MULTINOMIAL_FITTERS) because those carry the non-convergence warning.
PENALTIES: dict[str, callable] = {
    "dense": lambda C, y, lam: fit_inference_layer(C, y, sparse=False, lam=lam),
    "lasso": lambda C, y, lam: fit_lasso_layer(C, y, lam, max_iter=MAX_ITER, verbose=False),
    "glasso": lambda C, y, lam: fit_group_lasso_layer(C, y, lam, max_iter=MAX_ITER, verbose=False),
    "enet": lambda C, y, lam: fit_elastic_net_layer(
        C, y, lam, alpha=ALPHA, max_iter=MAX_ITER, verbose=False
    ),
}


def footprint(W: np.ndarray) -> int:
    """Concept columns with any nonzero weight across ALL classes -- what
    Prop 2's exact-zero condition speaks to. NOT train.py's per-class
    average support."""
    return int(np.sum(np.any(W != 0, axis=0)))


# --- lambda cache ------------------------------------------------------------
def lam_key(regime: str, dataset: str, repr_name: str, penalty: str) -> str:
    return f"{regime}/{dataset}/{repr_name}/{penalty}"


# --- fitted-model cache -------------------------------------------------------
def fit_cache_path(regime: str, key: str, repr_name: str, penalty: str) -> Path:
    """On-disk cache for one cell's fitted (W, b), keyed like lam_key. FISTA
    at backbone scale (e.g. CUB enet) can take tens of minutes and sometimes
    doesn't converge within max_iter -- once fit, a cell should never need
    refitting just because a different script (not run_cell) wants its W/b."""
    return FIT_CACHE_DIR / f"{regime}_{key}_{repr_name}_{penalty}.pkl"


def load_or_fit(
    penalty: str, C_tr: np.ndarray, y_tr: np.ndarray, lam: float, path: Path,
    refit: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """(W, b) from `path` if cached and not `refit`, else PENALTIES[penalty]
    fits fresh and caches the result at `path`."""
    if path.exists() and not refit:
        with open(path, "rb") as f:
            d = pickle.load(f)
        return d["W"], d["b"]
    W, b = PENALTIES[penalty](C_tr, y_tr, lam)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"W": W, "b": b}, f)
    return W, b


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
    """Per-instance k* (three heuristics) and grow-shrink's best-of-3-seed
    size, under the SAME box and groups so the four plot series are
    comparable. "gs_seed" is for sweep.py's stats; the plot scripts ignore it.
    """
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
    """Fixed-seed test subsample, shared across regimes."""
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
    """plot_cdf subtitle. `n_note` is the whole "n=..." fragment (Q1 may add a
    distinct-row count); `suffix` is appended verbatim (Q3's box)."""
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
    """One CDF cell: skip-if-plotted -> resolve lambda -> fit (or load
    `cached_path`) -> evaluate -> k*/grow-shrink -> plot. Returns silently if
    already plotted or if the lambda is missing from the cache.

    `cached_path` is only safe for cells train.py fit at the same lambda --
    its sparse lambdas differ from the CDF's calibrated ones.
    """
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

    fp = fit_cache_path(regime, key, repr_name, penalty)
    if cached_path is not None and cached_path.exists():
        print(f"[{tag}] loading cached {cached_path}", flush=True)
        with open(cached_path, "rb") as f:
            model = pickle.load(f)
        W, b = model.W, model.b
    elif fp.exists() and not refit:
        print(f"[{tag}] loading cached fit from {fp}", flush=True)
        W, b = load_or_fit(penalty, C_tr, y_tr, lam, fp)
    else:
        print(f"[{tag}] fitting (lam={lam:.6g})...", flush=True)
        W, b = load_or_fit(penalty, C_tr, y_tr, lam, fp, refit=True)

    y_hat = np.argmax(C_te @ W.T + b, axis=1)
    f1 = label_f1(y_te, y_hat)
    fp = footprint(W)
    print(f"[{tag}] footprint={fp}/{k} macro-F1={f1:.4f}; computing k* on "
          f"{len(idx)} instances...", flush=True)
    kstars = per_instance_kstar(W, b, C_te[idx], y_hat[idx], groups, box)
    subtitle_text = subtitle(fp, k, f1, n_note or f"n={len(idx)}", lam, subtitle_suffix)
    plot_cdf(kstars, k_total=k, title=title, out_path=out_path, subtitle=subtitle_text)
