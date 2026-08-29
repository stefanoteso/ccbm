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

import csv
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
KSTAR_DIR = Path("results/kstar")
LAMBDA_CACHE = Path("results/cdf_lambdas.json")
FIT_CACHE_DIR = Path("models/cdf_fits")

N_SAMPLE = 1000
SEED = 0
WORKERS = int(os.environ.get("WORKERS", "10"))

# Cells too expensive to certify at N_SAMPLE. Lives here, not in a driver, so
# every consumer reports the same n for the same cell.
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

# (key, label, marker, colour, markersize, linewidth). Sizes DESCEND and are
# drawn in this order, so a series that coincides exactly with an earlier one
# still shows as a smaller marker on top of the bigger one instead of vanishing
# behind it -- TopK-Wei and TopK-Prod coincide on most VLM cells.
SERIES = [
    ("activation", "TopK-Act", "o", "#1b9e77", 8.0, 2.2),
    ("weight", "TopK-Wei", "s", "#d95f02", 5.8, 1.8),
    ("product", "TopK-Prod", "^", "#7570b3", 4.0, 1.5),
    ("gs", "EA", "D", "#e7298a", 2.4, 1.2),
]

# Figures are included at 0.315\linewidth (~1.73in), so anything authored much
# wider than this is scaled down and its text with it. Author near final size.
FIGSIZE = (3.1, 2.5)
FONT_AXIS, FONT_TICK, FONT_LEGEND = 11, 9.5, 7.8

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
    Prop 2's exact-zero condition speaks to, and calibrate_cdf_lambdas.py's
    objective. Reported in each plot's legend."""
    return int(np.sum(np.any(W != 0, axis=0)))


def kstar_path(regime: str, key: str, repr_name: str, penalty: str) -> Path:
    """Per-cell dump of the raw per-instance k*, keyed like fit_cache_path.
    Written alongside the plot so the figures can be restyled or overlaid
    later without recomputing anything."""
    return KSTAR_DIR / f"{regime}_{key}_{repr_name}_{penalty}.csv"


def save_kstar(path: Path, idx: np.ndarray, kstars: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "activation", "weight", "product", "gs", "gs_seed"])
        for i, inst in enumerate(idx):
            w.writerow([int(inst)] + [int(kstars[k][i]) for k in
                        ("activation", "weight", "product", "gs")] + [kstars["gs_seed"][i]])
    print(f"  wrote {path}", flush=True)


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
        gs_size, gs_seed = grow_shrink_best_seed(W, b, y, c, groups=groups, box=box)
        row["gs"] = gs_size
        row["gs_seed"] = gs_seed
        out.append(row)
    return out


def per_instance_kstar(W, b, C, y, groups, box, workers: int = WORKERS) -> dict[str, np.ndarray]:
    """Per-instance k* (three heuristics) and grow-shrink's best-of-3-seed
    size, under the SAME box and groups so the four plot series are
    comparable. "gs_seed" is for algo_compare.py; the plot scripts ignore it.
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


def plot_cdf(kstars: dict[str, np.ndarray], k_total: int, out_path: Path,
             legend_title: str | None = None) -> None:
    """One CDF panel. There is no axes title: the cell's identity and its
    footprint/F1/n/lambda live in the legend title (see `legend_head`), which
    is the only text large enough to read at the size these are included at."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ks = np.arange(0, k_total + 1)
    step = max(1, k_total // 12)
    for i, (key, label, marker, color, size, lw) in enumerate(SERIES):
        arr = kstars[key]
        cdf = np.array([np.mean(arr <= k) for k in ks])
        ax.plot(
            ks, cdf, marker=marker, color=color, label=label, linewidth=lw,
            markersize=size, markeredgewidth=0.6, markeredgecolor="white",
            # stagger the marker positions too, so coinciding curves separate
            # along x as well as by size.
            markevery=(i * max(1, step // 4), step), zorder=2 + i,
        )
    ax.set_xlabel("$k$", fontsize=FONT_AXIS)
    ax.set_ylabel("fraction with $k^\\star \\leq k$", fontsize=FONT_AXIS)
    ax.set_ylim(-0.02, 1.02)
    ax.tick_params(labelsize=FONT_TICK)
    # Lower right, always: a CDF rises from (0,0) to (k,1), so that corner is
    # the one region guaranteed to be free of curve in every cell. Two columns
    # keeps the block short enough not to crowd a panel this small.
    ax.legend(fontsize=FONT_LEGEND, title=legend_title, title_fontsize=FONT_LEGEND,
              loc="lower right", ncol=2, framealpha=0.72, borderpad=0.35,
              labelspacing=0.25, columnspacing=1.0, handlelength=1.4,
              handletextpad=0.4, borderaxespad=0.3)
    ax.grid(True, alpha=0.3)
    fig.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def legend_head(head: str, fp: int, k_total: int, f1: float, n_note: str,
                lam: float) -> str:
    """Legend title: what this cell IS on line 1, what it achieved on line 2.
    `head` is "<dataset> - <representation> (<penalty>)"; `n_note` is the whole
    "n=..." fragment (Q1 may add a distinct-row count)."""
    return (f"{head}\n"
            f"fp {fp}/{k_total} · $F_1$ {f1:.3f} · {n_note} · $\\lambda$={lam:.3g}")


def run_cell(
    *,
    regime: str,
    key: str,
    repr_name: str,
    penalty: str,
    C_tr: np.ndarray,
    y_tr: np.ndarray,
    C_te: np.ndarray,
    groups: list,
    box,
    idx: np.ndarray,
    cache: dict,
    out_path: Path,
    refit: bool,
    tag: str,
    y_te: np.ndarray,
    head: str,
    n_note: str | None = None,
) -> None:
    """One CDF cell: skip-if-plotted -> resolve lambda -> fit (cached on disk)
    -> k*/grow-shrink -> plot. Returns silently if already plotted or if the
    lambda is missing from the cache."""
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

    cache_path = fit_cache_path(regime, key, repr_name, penalty)
    if cache_path.exists() and not refit:
        print(f"[{tag}] loading cached fit from {cache_path}", flush=True)
        W, b = load_or_fit(penalty, C_tr, y_tr, lam, cache_path)
    else:
        print(f"[{tag}] fitting (lam={lam:.6g})...", flush=True)
        W, b = load_or_fit(penalty, C_tr, y_tr, lam, cache_path, refit=True)

    y_hat = np.argmax(C_te @ W.T + b, axis=1)
    fp, f1 = footprint(W), label_f1(y_te, y_hat)
    print(f"[{tag}] footprint={fp}/{k} macro-F1={f1:.4f}; computing k* on "
          f"{len(idx)} instances...", flush=True)
    kstars = per_instance_kstar(W, b, C_te[idx], y_hat[idx], groups, box)
    save_kstar(kstar_path(regime, key, repr_name, penalty), idx, kstars)
    plot_cdf(kstars, k_total=k, out_path=out_path,
             legend_title=legend_head(head, fp, k, f1, n_note or f"n={len(idx)}", lam))
