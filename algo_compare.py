"""How do the three TopK heuristics and grow-shrink compare as ALGORITHMS,
beyond the explanation sizes the CDF plots already show?

Two experiments, one pass (they share every instance and grow-shrink's
"improved" arm is common to both):

  results/algo_heuristics.csv   -- TopK-Act/Wei/Prod vs. grow-shrink:
      per instance, the explanation size, the cost of finding it, and
      whether the result is subset-minimal (a CAXp, not just a weak one).
  results/algo_growshrink.csv   -- original grow-shrink (start from the full
      concept set, shrink) vs. the improved one (start from a heuristic
      ranking, binary-search the shortest valid prefix, shrink; run once per
      heuristic, keep the smallest): per instance, size and cost.

Cost is reported twice: wall-clock, and oracle calls. Oracle calls are the
implementation- and machine-independent number; wall-clock on a contended
box is only indicative. All algorithms for one instance run sequentially
inside the same worker, so contention hits them equally.

Instances are a PREFIX of the same fixed-seed sample the CDF plots use, so
this is a strict subset of what plots/kstar_cdf*.pdf report over. Cells reuse
the CDF lambdas (results/cdf_lambdas.json) and fitted (W, b) (models/cdf_fits/),
and each is certified against its OWN C* -- the same box/groups the CDF plots
give it -- including the subset-minimality check.

LaBo is excluded by default: ~10k concepts puts the shrink-only baseline at
~10k oracle calls per instance. Pass it explicitly to include it.

Usage:
    uv run python algo_compare.py [--regime linear|backbone|vlm ...]
                                  [--penalty dense|lasso|glasso|enet ...]
                                  [--cell KEY ...] [-n 100] [--refit]
    WORKERS=64 uv run python algo_compare.py
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np

from ccbm.cdf import (
    DENSE_LAM,
    GROW_SHRINK_SEEDS,
    WORKERS,
    fit_cache_path,
    lam_key,
    load_lambda_cache,
    load_or_fit,
    n_sample_for,
    sample_idx,
)
from ccbm.experiments import _default_box, load_test_features_and_labels, minimal_heuristic_k
from ccbm.features import feature_path, load_features
from ccbm.heuristics import topk_activation, topk_product, topk_weight
from ccbm.oracle import grow_shrink, oracle, oracle_calls, reset_oracle_calls, shrink
from ccbm.parallel import init_single_threaded_worker

import kstar_cdf as q2
import kstar_cdf_linear as q1
import kstar_cdf_vlm as q3

_HEUR_PATH = Path("results/algo_heuristics.csv")
_GS_PATH = Path("results/algo_growshrink.csv")
# "cell" is the driver's own key and is what identifies a cell for resumption;
# "dataset" is the human-readable label to group and report by. They are
# distinct because two VLM vocabularies can share a display name (LF-CBM ships
# one for CUB and one for CIFAR-100).
_CELL_FIELDS = ["dataset", "cell", "regime", "repr", "penalty", "k_total", "instance"]
_HEUR_FIELDS = _CELL_FIELDS + ["algo", "k", "runtime_s", "n_oracle_calls", "subset_minimal"]
_GS_FIELDS = _CELL_FIELDS + ["variant", "size", "runtime_s", "n_oracle_calls"]

_N_INSTANCES = 100
_REGIMES = ("linear", "backbone", "vlm")
_PENALTIES = ("dense", "glasso")
# ~10k concepts: the shrink-only baseline alone would be ~10k oracle calls
# per instance. Opt in by naming it on the command line.
_SKIP_CELLS = {"labo_cub_filtered", "labo_cifar100_filtered"}

_HEURISTICS = {
    "act": lambda c, w_y: (lambda k: topk_activation(c, k)),
    "wei": lambda c, w_y: (lambda k: topk_weight(w_y, k)),
    "prod": lambda c, w_y: (lambda k: topk_product(c, w_y, k)),
}


# --- cells --------------------------------------------------------------------
def cells(regimes, penalties, only_keys) -> list[tuple[str, str, str, str, str]]:
    """(regime, key, display, repr, penalty) for every requested cell, in the
    drivers' own order. `only_keys` overrides the default skip list."""
    out = []
    for regime in regimes:
        if regime == "linear":
            specs = [(k, ds.display, q1.REPR, ds.penalties) for k, ds in q1._DATASETS.items()]
        elif regime == "backbone":
            specs = [(k, ds.display, "prob", ds.penalties) for k, ds in q2._DATASETS.items()]
        else:
            # a vocabulary's display name alone is ambiguous (LF-CBM ships one
            # for CUB and one for CIFAR-100), so name the dataset alongside it.
            specs = [
                (v, f"{d} / {q3._DATASET_TITLES[ds]}", q3.REPR, q3.PENALTY_LIST)
                for v, (d, ds) in q3.VOCABS.items()
            ]
        for key, display, repr_name, cell_penalties in specs:
            if only_keys and key not in only_keys:
                continue
            if not only_keys and key in _SKIP_CELLS:
                continue
            for penalty in penalties:
                if penalty in cell_penalties:
                    out.append((regime, key, display, repr_name, penalty))
    return out


@lru_cache(maxsize=None)
def load_cell(regime: str, key: str, repr_name: str):
    """(C_tr, y_tr, C_te, groups, box) for one cell, built by the SAME loaders
    the CDF drivers use. Cached so the penalties of one cell share a load."""
    if regime == "linear":
        C_tr, y_tr, _C_va, _y_va, C_te, _y_te, groups = q1.load_split(key)
        return C_tr, y_tr, C_te, groups, None
    if regime == "backbone":
        ds = q2._DATASETS[key]
        feat = load_features(feature_path(ds.key))
        is_train = feat["split"] == 0
        Z_tr = feat["features"][is_train]
        y_tr = feat["labels"][is_train].astype(int)
        Z_te, _y_te = load_test_features_and_labels(feat)
        prob_probe, raw_probe = q2.load_probes(ds, Z_tr, feat["concept_labels"][is_train])
        C_tr = q2.repr_matrices(prob_probe, raw_probe, Z_tr)[repr_name]
        C_te = q2.repr_matrices(prob_probe, raw_probe, Z_te)[repr_name]
        groups, box = q2.cert_geometry(ds, raw_probe.k)[repr_name]
        return C_tr, y_tr, C_te, groups, box
    dataset = q3.VOCABS[key][1]
    C_tr, y_tr, _C_va, _y_va, C_te, _y_te = q3.load_scores(key, dataset)
    k = C_te.shape[1]
    return C_tr, y_tr, C_te, [], (np.full(k, -1.0), np.full(k, 1.0))


# --- per-instance measurement -------------------------------------------------
def _timed(fn):
    """(result, seconds, oracle calls) for one algorithm run."""
    reset_oracle_calls()
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0, oracle_calls()


def _is_subset_minimal(E, W, b, y, c, l, u, groups) -> bool:
    """No single concept can be dropped from E and leave a weak CAXp. Uses the
    cell's own C* (l, u, groups), so the answer is the one that matters for
    this architecture -- an E that is minimal under one C* need not be under
    another. Not timed: it is a property of the output, not of the algorithm."""
    return len(shrink(E, W, b, y, c, l, u, groups)) == len(E)


def _measure(W, b, groups, box, c, y):
    """Every algorithm on one instance, sequentially. -> (heur_rows, gs_rows),
    each row missing only the cell/instance identification."""
    k_dim = c.shape[0]
    l, u = _default_box(k_dim, box)
    heur, gs = [], []

    for name, make in _HEURISTICS.items():
        rank = make(c, W[y])
        k_star, secs, calls = _timed(
            lambda: minimal_heuristic_k(rank, W, b, y, c, l, u, groups, k_dim)
        )
        E = rank(k_star)
        heur.append({"algo": name, "k": k_star, "runtime_s": secs, "n_oracle_calls": calls,
                     "subset_minimal": _is_subset_minimal(E, W, b, y, c, l, u, groups)})

    # improved grow-shrink: one run per heuristic seed, smallest wins. Recorded
    # per seed AND aggregated, so a single-seed variant can be reported too.
    orders = {
        "weight": list(np.argsort(-np.abs(W[y]))),
        "activation": list(np.argsort(-c)),
        "product": list(np.argsort(-np.abs(c * W[y]))),
    }
    best, total_s, total_calls = None, 0.0, 0
    for seed in GROW_SHRINK_SEEDS:
        E, secs, calls = _timed(
            lambda seed=seed: grow_shrink(W, b, y, c, l, u, groups=groups, order=orders[seed])
        )
        gs.append({"variant": f"improved_{seed}", "size": len(E), "runtime_s": secs,
                   "n_oracle_calls": calls})
        total_s, total_calls = total_s + secs, total_calls + calls
        if best is None or len(E) < len(best):
            best = E
    gs.append({"variant": "improved", "size": len(best), "runtime_s": total_s,
               "n_oracle_calls": total_calls})
    heur.append({"algo": "gs", "k": len(best), "runtime_s": total_s,
                 "n_oracle_calls": total_calls,
                 "subset_minimal": _is_subset_minimal(best, W, b, y, c, l, u, groups)})

    # original grow-shrink: start from every concept, remove what is unnecessary.
    E, secs, calls = _timed(lambda: shrink(range(k_dim), W, b, y, c, l, u, groups))
    gs.append({"variant": "original", "size": len(E), "runtime_s": secs,
               "n_oracle_calls": calls})
    return heur, gs


def _chunk(W, b, groups, box, C_chunk, y_chunk, instances):
    out = []
    for c, y, inst in zip(C_chunk, y_chunk, instances):
        out.append((int(inst), *_measure(W, b, groups, box, c, int(y))))
    return out


def run_cell(regime, key, display, repr_name, penalty, lam_cache, n, workers):
    C_tr, y_tr, C_te, groups, box = load_cell(regime, key, repr_name)
    tag = f"{regime}/{key}/{repr_name}/{penalty}"
    if penalty == "dense":
        lam = DENSE_LAM
    else:
        entry = lam_cache.get(lam_key(regime, key, repr_name, penalty))
        if entry is None:
            print(f"[{tag}] no lambda in results/cdf_lambdas.json -- run "
                  f"calibrate_cdf_lambdas.py; skipping", flush=True)
            return [], []
        lam = entry["lam"]
    W, b = load_or_fit(penalty, C_tr, y_tr, lam,
                       fit_cache_path(regime, key, repr_name, penalty))
    y_hat = np.argmax(C_te @ W.T + b, axis=1)
    # prefix of the CDF cell's own sample: a strict subset of the instances
    # plots/kstar_cdf*.pdf report over, not an independent draw.
    idx = sample_idx(len(y_hat), n_sample_for(key))[:n]
    k_total = C_te.shape[1]
    print(f"[{tag}] k={k_total}, {len(idx)} instances across {workers} workers...", flush=True)

    chunks = [ch for ch in np.array_split(idx, workers) if len(ch)]
    heur_rows, gs_rows = [], []
    ident = {"dataset": display, "cell": key, "regime": regime, "repr": repr_name,
             "penalty": penalty, "k_total": k_total}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=init_single_threaded_worker) as ex:
        futs = [
            ex.submit(_chunk, W, b, groups, box, C_te[ch], y_hat[ch], ch) for ch in chunks
        ]
        for fut in as_completed(futs):
            for inst, heur, gs in fut.result():
                heur_rows += [{**ident, "instance": inst, **r} for r in heur]
                gs_rows += [{**ident, "instance": inst, **r} for r in gs]

    by_algo = {r["algo"]: [] for r in heur_rows}
    for r in heur_rows:
        by_algo[r["algo"]].append(r["k"])
    sizes = "  ".join(f"{a}={np.mean(v):.1f}" for a, v in sorted(by_algo.items()))
    print(f"[{tag}] {time.perf_counter() - t0:.1f}s wall; mean size  {sizes}", flush=True)
    return heur_rows, gs_rows


# --- csv ----------------------------------------------------------------------
def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)", flush=True)


def _cell_id(row: dict) -> tuple:
    return (row["regime"], row["cell"], row["repr"], row["penalty"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", nargs="+", default=list(_REGIMES), choices=_REGIMES)
    parser.add_argument("--penalty", nargs="+", default=list(_PENALTIES))
    parser.add_argument("--cell", nargs="+", default=[],
                        help="dataset keys / vocabulary names to restrict to; naming one "
                             "explicitly also overrides the default LaBo skip")
    parser.add_argument("-n", type=int, default=_N_INSTANCES,
                        help="instances per cell (prefix of the CDF sample)")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--refit", action="store_true",
                        help="recompute cells already present in the CSVs")
    args = parser.parse_args()

    lam_cache = load_lambda_cache()
    todo = cells(args.regime, args.penalty, set(args.cell))
    heur_rows, gs_rows = _load(_HEUR_PATH), _load(_GS_PATH)
    done = {_cell_id(r) for r in heur_rows}

    for regime, key, display, repr_name, penalty in todo:
        cell = (regime, key, repr_name, penalty)
        if cell in done and not args.refit:
            print(f"[{regime}/{key}/{repr_name}/{penalty}] already in {_HEUR_PATH}, "
                  f"skipping (--refit to recompute)", flush=True)
            continue
        try:
            new_heur, new_gs = run_cell(regime, key, display, repr_name, penalty,
                                        lam_cache, args.n, args.workers)
        except (FileNotFoundError, NotADirectoryError) as e:
            print(f"  (skipping {regime}/{key} -- {e})", flush=True)
            continue
        if not new_heur:
            continue
        heur_rows = [r for r in heur_rows if _cell_id(r) != cell] + new_heur
        gs_rows = [r for r in gs_rows if _cell_id(r) != cell] + new_gs
        # checkpoint per cell: an interrupted run keeps what it finished.
        _write(_HEUR_PATH, _HEUR_FIELDS, heur_rows)
        _write(_GS_PATH, _GS_FIELDS, gs_rows)


if __name__ == "__main__":
    main()
