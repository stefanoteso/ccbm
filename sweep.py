"""Per-instance minimal-k* sweep (binary search per heuristic + grow_shrink's
best-of-3-seeds size), across every cached inference-layer config.

Two regimes (mirrors train.py):
  * no-backbone (default): fits over the 6 ground-truth-concept datasets,
    loading (W, b) tuples from models/no_backbone*, and writes
    results/kstar_sweep.csv.
  * --backbone: loads TrainedCBM models from models/backbone_full and
    models/celeba_backbone_full/Male, computes concepts from the probe's
    softmax output on real CLIP features, additionally reports label/concept
    F1, and writes results/kstar_sweep_backbone.csv.

Concepts under --backbone are *soft* probe outputs (a group's members sum to
1 but aren't {0,1}), so fixing a group's argmax member no longer forces the
rest to zero the way one-hot ground truth does: expect larger, qualitatively
different k*/grow_shrink values than the no-backbone regime.

Usage:
    uv run python sweep.py
    uv run python sweep.py --backbone
"""

from __future__ import annotations

import argparse
import csv
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ccbm.data import (
    celeba_concept_columns,
    load_car_evaluation,
    load_celeba,
    load_cub,
    load_mushroom,
    load_nursery,
    load_zoo,
)
from ccbm.experiments import (
    grow_shrink_best_seed,
    load_test_features_and_labels,
    minimal_k_star,
)
from ccbm.features import load_features
from ccbm.model import concept_f1_categorical, label_f1

_GROW_SHRINK_SEEDS = ("weight", "activation", "product")
# CUB no-backbone is trimmed to the 8 configs shown in the paper's table; every other
# dataset uses all of its cached configs.
_CUB_TABLE2_CONFIGS = [
    "dense",
    "lasso_lam1.0",
    "lasso_lam10.0",
    "grouplasso_lam0.001",
    "grouplasso_lam0.003",
    "grouplasso_lam0.01",
    "grouplasso_lam0.02",
    "grouplasso_lam0.03",
]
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


def _list_configs(cache_dir: str, explicit: list[str] | None = None) -> list[str]:
    if explicit is not None:
        return explicit
    stems = [
        p.stem for p in Path(cache_dir).glob("*.pkl") if not p.stem.startswith("_")
    ]
    return sorted(stems, key=lambda n: (n != "dense", n))


# --- no-backbone regime -------------------------------------------------------


def _sweep_no_backbone(
    name, loader_fn, cache_dir, n_sample, configs=None, workers=10
) -> list[dict]:
    print(f"\nLoading {name}...", flush=True)
    C, y, is_train, groups = loader_fn()
    C_te, y_te = C[~is_train], y[~is_train]
    rows = []
    for config in _list_configs(cache_dir, configs):
        pkl = Path(cache_dir) / f"{config}.pkl"
        if not pkl.exists():
            print(f"  (skipping {config}: {pkl} not found)", flush=True)
            continue
        with open(pkl, "rb") as f:
            W, b = pickle.load(f)
        y_hat = np.argmax(C_te @ W.T + b, axis=1)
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


def _no_backbone_all(workers: int) -> dict[str, list[dict]]:
    def tab(loader, root):
        d = loader(root)
        return d.concept_labels, d.labels, d.split_is_train, d.attribute_groups

    def celeba():
        d = load_celeba("datasets/CelebA")
        concept_idx, target_idx = celeba_concept_columns(d, "Male")
        keep = (d.split == 0) | (d.split == 2)
        return (
            d.attrs[keep][:, concept_idx],
            d.attrs[keep][:, target_idx].astype(int),
            (d.split == 0)[keep],
            [],
        )

    # sorted fastest -> slowest (by concept/group count, the main cost driver)
    return {
        "celeba": _sweep_no_backbone(
            "CelebA", celeba, "models/celeba_no_backbone/Male", 500, workers=workers
        ),
        "zoo": _sweep_no_backbone(
            "Zoo",
            lambda: tab(load_zoo, "datasets/zoo"),
            "models/no_backbone_zoo",
            21,
            workers=workers,
        ),
        "car": _sweep_no_backbone(
            "Car Eval",
            lambda: tab(load_car_evaluation, "datasets/car_evaluation"),
            "models/no_backbone_car",
            250,
            workers=workers,
        ),
        "nursery": _sweep_no_backbone(
            "Nursery",
            lambda: tab(load_nursery, "datasets/nursery"),
            "models/no_backbone_nursery",
            250,
            workers=workers,
        ),
        "mushroom": _sweep_no_backbone(
            "Mushroom",
            lambda: tab(load_mushroom, "datasets/mushroom"),
            "models/no_backbone_mushroom",
            250,
            workers=workers,
        ),
        "cub": _sweep_no_backbone(
            "CUB",
            lambda: tab(load_cub, "datasets/CUB_200_2011"),
            "models/no_backbone",
            100,
            configs=_CUB_TABLE2_CONFIGS,
            workers=workers,
        ),
    }


# --- with-backbone regime -----------------------------------------------------


def _test_concept_ground_truth(feat: dict, target: str | None) -> np.ndarray:
    """Ground-truth concept labels for the test split, aligned with
    load_test_features_and_labels's own test-split selection."""
    if "labels" in feat:  # CUB-style
        return feat["concept_labels"][~feat["split_is_train"].astype(bool)]
    attribute_names = list(feat["attribute_names"])
    concept_idx = [
        i for i in range(len(attribute_names)) if i != attribute_names.index(target)
    ]
    return feat["attrs"][feat["split"] == 2][:, concept_idx]


def _sweep_backbone(
    name, features_path, target, cache_dir, n_sample, seed=0, workers=10
) -> list[dict]:
    print(f"\nLoading {name} features ({features_path})...", flush=True)
    feat = load_features(features_path)
    Z_te, y_te = load_test_features_and_labels(feat, target=target)
    C_true_te = _test_concept_ground_truth(feat, target)

    rng = np.random.default_rng(seed)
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

        idx = rng.choice(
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
    # CelebA first (no groups, cheap); CUB last (group-aware, expensive).
    return {
        "celeba": _sweep_backbone(
            "CelebA",
            "features/celeba_clip.npz",
            "Male",
            "models/celeba_backbone_full/Male",
            500,
            workers=workers,
        ),
        "cub": _sweep_backbone(
            "CUB",
            "features/cub_clip.npz",
            None,
            "models/backbone_full",
            100,
            workers=workers,
        ),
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
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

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
