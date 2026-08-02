"""Per-instance minimal-k* sweep (binary search per heuristic + grow_shrink's
best-of-3-seeds size), across every cached inference-layer config.

Two regimes (mirrors train.py):
  * no-backbone (default): fits over every ccbm.data.DATASETS entry,
    loading (W, b) tuples from models/<dataset>_no_backbone/, and writes
    results/kstar_sweep.csv.
  * --backbone: loads TrainedCBM models from models/<dataset>_backbone for
    every ccbm.data.BACKBONE_DATASETS entry (cub, celeba, derm7pt, wbcatt),
    computes concepts from the probe's softmax output on real CLIP
    features, additionally reports label/concept F1, and writes
    results/kstar_sweep_backbone.csv.

Concepts under --backbone are *soft* probe outputs (a group's members sum to
1 but aren't {0,1}), so fixing a group's argmax member no longer forces the
rest to zero the way one-hot ground truth does: expect larger, qualitatively
different k*/grow_shrink values than the no-backbone regime.

Usage:
    uv run python sweep.py
    uv run python sweep.py --backbone
"""

from __future__ import annotations

import os

# See train.py's identical block for why: force single-threaded BLAS before
# numpy is imported anywhere, so `run()`'s ProcessPoolExecutor workers below
# don't each spawn their own C-core-wide BLAS thread pool (oversubscription
# that can look like a hang on many-core machines).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ccbm.data import DATASETS
from ccbm.experiments import (
    grow_shrink_best_seed,
    load_test_features_and_labels,
    minimal_k_star,
)
from ccbm.features import DEFAULT_CLIP_MODEL, feature_path, load_features
from ccbm.model import concept_f1_categorical, label_f1
from ccbm.paths import model_dir, model_dir_vlm

_N_SAMPLE = 1000  # per-dataset test-instance subsample size, both regimes
_GROW_SHRINK_SEEDS = ("weight", "activation", "product")
_STAT_COLS = ["act", "wei", "prod", "gs"]


def _process_chunk(W, b, groups, C_chunk, y_chunk):
    out = []
    for c, y in zip(C_chunk, y_chunk):
        y = int(y)
        kstars = minimal_k_star(W, b, y, c, groups=groups)
        gs_size, gs_seed = grow_shrink_best_seed(
            W, b, y, c, groups=groups, seed_names=_GROW_SHRINK_SEEDS
        )
        out.append(
            (
                kstars["activation"],
                kstars["weight"],
                kstars["product"],
                gs_size,
                gs_seed,
            )
        )
    return out


def run(name: str, W, b, C_sub, y_sub, groups, k_total: int, workers: int = 10) -> dict:
    """Parallel per-instance k*/grow_shrink over the (already-subsampled)
    C_sub/y_sub, returning a stats row (mean/median/min/max per metric)."""
    print(
        f"  [{name}] dispatching {len(y_sub)} instances across {workers} workers...",
        flush=True,
    )
    chunks = [c for c in np.array_split(np.arange(len(y_sub)), workers) if len(c)]
    results = [None] * len(y_sub)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_process_chunk, W, b, groups, C_sub[chunk], y_sub[chunk]): chunk
            for chunk in chunks
        }
        done = 0
        for fut in as_completed(futs):
            chunk = futs[fut]
            for local_i, row in zip(chunk, fut.result()):
                results[local_i] = row
            done += len(chunk)
            print(f"  [{name}] {done}/{len(y_sub)} instances done", flush=True)

    arrs = {
        "act": np.array([r[0] for r in results]),
        "wei": np.array([r[1] for r in results]),
        "prod": np.array([r[2] for r in results]),
        "gs": np.array([r[3] for r in results]),
    }
    gs_seeds = [r[4] for r in results]

    print(
        f"\n=== {name} (n={len(y_sub)}, k_total={k_total}, n_groups={len(groups)}) ===",
        flush=True,
    )
    row = {"config": name, "n": len(y_sub), "k_total": k_total, "n_groups": len(groups)}
    labels = {
        "act": "k*(Act)",
        "wei": "k*(Wei)",
        "prod": "k*(Prod)",
        "gs": "grow_shrink",
    }
    for key in _STAT_COLS:
        arr = arrs[key]
        print(
            f"  {labels[key]:26s} mean={arr.mean():6.2f} median={np.median(arr):6.1f} "
            f"min={arr.min():4d} max={arr.max():4d}",
            flush=True,
        )
        row[f"{key}_mean"] = float(arr.mean())
        row[f"{key}_median"] = float(np.median(arr))
        row[f"{key}_min"] = int(arr.min())
        row[f"{key}_max"] = int(arr.max())
    print(
        f"  grow_shrink winning seed distribution: {dict(Counter(gs_seeds))}",
        flush=True,
    )
    return row


def _list_configs(cache_dir: str) -> list[str]:
    stems = [
        p.stem for p in Path(cache_dir).glob("*.pkl") if not p.stem.startswith("_")
    ]
    return sorted(stems, key=lambda n: (n != "dense", n))


# --- no-backbone regime -------------------------------------------------------


def _sweep_no_backbone(name, loader_fn, cache_dir, n_sample, workers=10) -> list[dict]:
    print(f"\nLoading {name}...", flush=True)
    C, y, is_train, groups = loader_fn()
    C_te, y_te = C[~is_train], y[~is_train]
    rows = []
    for config in _list_configs(cache_dir):
        pkl = Path(cache_dir) / f"{config}.pkl"
        if not pkl.exists():
            print(f"  (skipping {config}: {pkl} not found)", flush=True)
            continue
        with open(pkl, "rb") as f:
            W, b = pickle.load(f)
        y_hat = np.argmax(C_te @ W.T + b, axis=1)
        # Fresh rng per config (fixed seed 0): every config draws the SAME
        # subsample of the (per-dataset, config-invariant) test set, so
        # within-dataset comparisons across configs are paired.
        idx = np.random.default_rng(0).choice(
            len(y_hat), size=min(n_sample, len(y_hat)), replace=False
        )
        rows.append(
            run(
                f"{name} / {config}",
                W,
                b,
                C_te[idx],
                y_hat[idx],
                groups,
                k_total=C_te.shape[1],
                workers=workers,
            )
        )
    return rows


def _sweep_or_skip(name: str, fn) -> list[dict]:
    """Run fn() (a _sweep_no_backbone/_sweep_backbone call) and skip that one
    dataset -- instead of aborting the whole sweep -- if its raw data or
    features file isn't present. Needed now that not every dataset is
    guaranteed local (Derm7pt requires manual registration; WBCAtt's images
    are a separate download from its attribute CSVs -- see reproduce.sh)."""
    try:
        return fn()
    except FileNotFoundError as e:
        print(f"\n(skipping {name}: {e})", flush=True)
        return []


def _no_backbone_all(workers: int) -> dict[str, list[dict]]:
    def tab(key: str):
        loader, root = DATASETS[key]
        d = loader(root)
        keep = d.split != 1  # exclude val (a no-op for datasets with none, e.g. all but CelebA)
        return d.concept_labels[keep], d.labels[keep], (d.split == 0)[keep], d.attribute_groups

    # (dataset key, display name) -- sorted fastest -> slowest (by
    # concept/group count, the main cost driver). n_sample=_N_SAMPLE
    # throughout; _sweep_no_backbone caps it at the actual test-set size
    # (e.g. Zoo's 21), so this is safe even for tiny datasets.
    specs = [
        ("celeba", "CelebA"),
        ("zoo", "Zoo"),
        ("car", "Car Eval"),
        ("nursery", "Nursery"),
        ("derm7pt", "Derm7pt"),
        ("mushroom", "Mushroom"),
        ("wbcatt", "WBCAtt"),
        ("cub", "CUB"),
    ]
    return {
        key: _sweep_or_skip(
            name,
            lambda key=key, name=name: _sweep_no_backbone(
                name, lambda key=key: tab(key), model_dir(key, backbone=False), _N_SAMPLE,
                workers=workers,
            ),
        )
        for key, name in specs
    }


# --- with-backbone regime -----------------------------------------------------


def _test_concept_ground_truth(feat: dict) -> np.ndarray:
    """Ground-truth concept labels for the test split, aligned with
    load_test_features_and_labels's own test-split selection."""
    return feat["concept_labels"][feat["split"] == 2]


def _sweep_backbone(
    name, features_path, cache_dir, n_sample, seed=0, workers=10
) -> list[dict]:
    print(f"\nLoading {name} features ({features_path})...", flush=True)
    feat = load_features(features_path)
    Z_te, y_te = load_test_features_and_labels(feat)
    C_true_te = _test_concept_ground_truth(feat)

    rows = []
    for config in _list_configs(cache_dir):
        with open(Path(cache_dir) / f"{config}.pkl", "rb") as f:
            model = pickle.load(f)
        C_hat_te = model.concepts(Z_te)
        y_hat_te = model.predict_batch(C_hat_te)
        groups = model.concept_groups
        probe = model.concept_probe
        lf1 = label_f1(y_te, y_hat_te)
        cf1 = concept_f1_categorical(
            C_true_te,
            probe.hard_labels(Z_te),
            groups=groups,
            ungrouped_idx=probe.ungrouped_idx,
        )
        print(
            f"  [{name}/{config}] label_f1={lf1:.3f} concept_f1={cf1:.3f}", flush=True
        )

        # Fresh rng per config (same seed): every config draws the SAME
        # subsample of the (per-dataset, config-invariant) test set, so
        # within-dataset comparisons across configs are paired -- same
        # pattern as _sweep_no_backbone above.
        idx = np.random.default_rng(seed).choice(
            len(y_hat_te), size=min(n_sample, len(y_hat_te)), replace=False
        )
        row = run(
            f"{name} / {config}",
            model.W,
            model.b,
            C_hat_te[idx],
            y_hat_te[idx],
            groups,
            k_total=C_hat_te.shape[1],
            workers=workers,
        )
        row["label_f1"], row["concept_f1"] = lf1, cf1
        rows.append(row)
    return rows


def _backbone_all(workers: int) -> dict[str, list[dict]]:
    # (dataset key, display name) -- CelebA first (no groups, cheap); CUB
    # last (group-aware, expensive).
    specs = [
        ("celeba", "CelebA"),
        ("derm7pt", "Derm7pt"),
        ("wbcatt", "WBCAtt"),
        ("cub", "CUB"),
    ]
    return {
        key: _sweep_or_skip(
            name,
            lambda key=key, name=name: _sweep_backbone(
                name, feature_path(key), model_dir(key, backbone=True), _N_SAMPLE,
                workers=workers,
            ),
        )
        for key, name in specs
    }


# --- weak-supervision (zero-shot CLIP, train.py --vlm-vocab) regime ----------


def _sweep_weak_vlm(
    name, dataset, vocab, cache_dir, n_sample, seed=0, workers=10
) -> list[dict]:
    """Mirrors _sweep_backbone, but the "concepts" are already exactly the
    calibrated scores train.py cached (see ccbm.vlm) -- there's no probe to
    recompute from (WeakConceptProbe.logits deliberately isn't implemented)
    and no ground-truth concept annotations for this vocabulary, so no
    concept_f1 column here."""
    scores_path = Path(f"features/{dataset}_{DEFAULT_CLIP_MODEL.lower()}_{vocab}_scores.npz")
    print(f"\nLoading {name} scores ({scores_path})...", flush=True)
    with np.load(scores_path, allow_pickle=True) as d:
        scores, labels, split = d["scores"], d["labels"].astype(int), d["split"]
    is_test = split == 2
    scores_te, y_te = scores[is_test], labels[is_test]

    with open(Path(cache_dir) / "_probe.pkl", "rb") as f:
        probe = pickle.load(f)
    C_te = probe.calibrate(scores_te)

    rows = []
    for config in _list_configs(cache_dir):
        with open(Path(cache_dir) / f"{config}.pkl", "rb") as f:
            model = pickle.load(f)
        y_hat_te = model.predict_batch(C_te)
        groups = model.concept_groups
        lf1 = label_f1(y_te, y_hat_te)
        print(f"  [{name}/{config}] label_f1={lf1:.3f}", flush=True)

        idx = np.random.default_rng(seed).choice(
            len(y_hat_te), size=min(n_sample, len(y_hat_te)), replace=False
        )
        row = run(
            f"{name} / {config}",
            model.W,
            model.b,
            C_te[idx],
            y_hat_te[idx],
            groups,
            k_total=C_te.shape[1],
            workers=workers,
        )
        row["label_f1"] = lf1
        rows.append(row)
    return rows


def _weak_vlm_all(workers: int) -> dict[str, list[dict]]:
    # Only CUB has zero-shot CLIP scores computed so far (score_concepts.py);
    # add more (dataset, vocab, name) tuples here as more get scored.
    specs = [
        ("cub", "lfcbm_cub_filtered", "CUB (LF-CBM vocab)"),
        ("cub", "vlgcbm_cub_filtered", "CUB (VLG-CBM vocab)"),
        ("cub", "labo_cub_filtered", "CUB (LaBo vocab)"),
    ]
    return {
        f"{dataset}_{vocab}": _sweep_or_skip(
            name,
            lambda dataset=dataset, vocab=vocab, name=name: _sweep_weak_vlm(
                name, dataset, vocab, model_dir_vlm(dataset, vocab), _N_SAMPLE,
                workers=workers,
            ),
        )
        for dataset, vocab, name in specs
    }


def _stat_fieldnames() -> list[str]:
    return [
        f"{key}_{stat}"
        for key in _STAT_COLS
        for stat in ("mean", "median", "min", "max")
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone", action="store_true", help="sweep real-backbone TrainedCBM models"
    )
    parser.add_argument(
        "--weak-vlm",
        action="store_true",
        help="sweep zero-shot CLIP weak-supervision TrainedCBM models (train.py --vlm-vocab)",
    )
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    if args.backbone and args.weak_vlm:
        parser.error("--backbone and --weak-vlm are mutually exclusive")

    if args.backbone:
        all_rows = _backbone_all(args.workers)
        out_path = Path("results/kstar_sweep_backbone.csv")
        fieldnames = [
            "dataset",
            "config",
            "n",
            "k_total",
            "n_groups",
            "label_f1",
            "concept_f1",
        ] + _stat_fieldnames()
    elif args.weak_vlm:
        all_rows = _weak_vlm_all(args.workers)
        out_path = Path("results/kstar_sweep_weak_vlm.csv")
        fieldnames = [
            "dataset",
            "config",
            "n",
            "k_total",
            "n_groups",
            "label_f1",
        ] + _stat_fieldnames()
    else:
        all_rows = _no_backbone_all(args.workers)
        out_path = Path("results/kstar_sweep.csv")
        fieldnames = [
            "dataset",
            "config",
            "n",
            "k_total",
            "n_groups",
        ] + _stat_fieldnames()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for dataset, rows in all_rows.items():
            for row in rows:
                writer.writerow({"dataset": dataset, **row})
    print(f"\nwrote results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
