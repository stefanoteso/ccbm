"""Fit the (dense/L1-sparse/group-lasso) linear inference layer f, either
directly on ground-truth concept annotations (--no backbone, the default) or
on top of a concept probe over precomputed frozen CLIP features
(--backbone; run embed.py first).

Datasets:
  * no-backbone: cub, celeba, and the UCI sets zoo/car/mushroom/nursery.
  * with-backbone: cub, celeba.

CUB has one-hot-grouped attributes (per ccbm.data.load_cub), so both per-class
L1 and group-lasso variants apply. CelebA predicts one binary attribute
(--target) from the other 39 independent (ungrouped) attributes: no groups, so
no group-lasso sweep. The UCI sets follow CUB's grouped/tabular shape.

The two regimes differ in what they cache and report:
  * no-backbone caches (W, b) tuples under models/no_backbone[_<ds>]/ (or
    models/celeba_no_backbone/<target>/) and writes label F1 / Support /
    Footprint to results/q1_no_backbone[_<ds>].csv (or results/celeba_<t>.csv)
    -- the paper's no-backbone table + the models sweep.py reads.
  * with-backbone caches TrainedCBM models under models/backbone_full/ (or
    models/celeba_backbone_full/<target>/) and prints concept F1.

Usage:
    uv run python train.py --dataset cub
    uv run python train.py --dataset celeba --target Male
    uv run python train.py --backbone --dataset cub
    uv run python train.py --backbone --dataset celeba --target Male
"""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from ccbm.adapter import TrainedCBM
from ccbm.data import (
    celeba_concept_columns,
    load_car_evaluation,
    load_celeba,
    load_cub,
    load_mushroom,
    load_nursery,
    load_zoo,
)
from ccbm.features import load_features
from ccbm.group_lasso import fit_group_lasso_layer
from ccbm.model import concept_f1, fit_concept_probe, fit_inference_layer, label_f1

# no-backbone datasets: (loader, default data-root, default sparse-C sweep, default group-lasso-lambda sweep).
# The UCI sparse-C/group-lasso-lam grids are coarse scans (see find_anchors.py); the anchored subset is
# what the paper reports, so a denser/cruder grid here is fine.
_NO_BACKBONE_DATASETS = {
    "cub": (load_cub, "datasets/CUB_200_2011", [0.003, 0.01, 0.03, 0.1, 0.3], []),
    "zoo": (load_zoo, "datasets/zoo", [3.0, 1.0, 0.3, 0.1, 0.03], []),
    "car": (
        load_car_evaluation,
        "datasets/car_evaluation",
        [3.0, 1.0, 0.3, 0.1, 0.03],
        [0.01, 0.03, 0.1],
    ),
    "mushroom": (load_mushroom, "datasets/mushroom", [1.0, 0.3, 0.1, 0.03, 0.01], []),
    "nursery": (
        load_nursery,
        "datasets/nursery",
        [1.0, 0.3, 0.1, 0.03, 0.01],
        [0.01, 0.03, 0.1],
    ),
}
_BACKBONE_SPARSE_C = {
    "cub": [0.01, 0.03, 0.1, 0.3],
    "celeba": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
}
_CELEBA_NO_BACKBONE_SPARSE_C = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def build_configs(
    sparse_c, group_lasso_lam=(), glmsaga_lam=()
) -> list[tuple[str, str, float]]:
    """The shared (name, kind, param) sweep: always dense, then per-class L1,
    then (optionally) FISTA group-lasso and glm_saga group-lasso."""
    configs: list[tuple[str, str, float]] = [("dense", "dense", 1.0)]
    configs += [(f"sparse_C{c}", "l1", c) for c in sparse_c]
    configs += [(f"grouplasso_lam{lam}", "grouplasso", lam) for lam in group_lasso_lam]
    configs += [
        (f"grouplasso_glmsaga_lam{lam}", "grouplasso_glmsaga", lam)
        for lam in glmsaga_lam
    ]
    return configs


def fit_layer(
    kind: str,
    param: float,
    Chat_tr: np.ndarray,
    y_tr: np.ndarray,
    args: argparse.Namespace,
):
    """Solver dispatch shared by both regimes. L1 uses a lower epoch cap under
    the backbone regime (weak penalties on near-separable data make SAGA very
    slow, and only the sparsity pattern matters); grouplasso and dense use
    --max-iter throughout."""
    if kind == "grouplasso":
        return fit_group_lasso_layer(Chat_tr, y_tr, lam=param, max_iter=args.max_iter)
    if kind == "grouplasso_glmsaga":
        from ccbm.group_lasso_glmsaga import fit_group_lasso_glmsaga_layer

        return fit_group_lasso_glmsaga_layer(
            Chat_tr, y_tr, lam=param, max_epochs=args.max_iter
        )
    max_iter = args.l1_max_iter if (kind == "l1" and args.backbone) else args.max_iter
    return fit_inference_layer(
        Chat_tr,
        y_tr,
        sparse=(kind == "l1"),
        C=param,
        max_iter=max_iter,
        verbose=args.backbone,
    )


def _fit_or_load_wb(
    cache_path: Path, kind: str, param: float, Chat_tr, y_tr, args: argparse.Namespace
):
    if cache_path.exists() and not args.refit:
        print(f"  (loading cached {cache_path})", flush=True)
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    W, b = fit_layer(kind, param, Chat_tr, y_tr, args)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump((W, b), f)
    return W, b


def _train_no_backbone(args: argparse.Namespace) -> None:
    if args.dataset == "celeba":
        data = load_celeba(args.data_root or "datasets/CelebA")
        concept_idx, target_idx = celeba_concept_columns(data, args.target)
        is_train, is_test = data.split == 0, data.split == 2
        C_tr, C_te = (
            data.attrs[is_train][:, concept_idx],
            data.attrs[is_test][:, concept_idx],
        )
        y_tr, y_te = data.attrs[is_train][:, target_idx].astype(int), data.attrs[
            is_test
        ][:, target_idx].astype(int)
        sparse_c = (
            args.sparse_c if args.sparse_c is not None else _CELEBA_NO_BACKBONE_SPARSE_C
        )
        glasso_lam = []
        out_path = Path(args.out or f"results/celeba_{args.target.lower()}.csv")
        cache_dir = Path(args.cache_dir or "models/celeba_no_backbone") / args.target
        extra = {"target": args.target}
        print(
            f"target={args.target!r}  train={C_tr.shape[0]}, test={C_te.shape[0]}, concepts={len(concept_idx)}, "
            f"train positive rate={y_tr.mean():.3f}",
            flush=True,
        )
    else:
        loader, default_root, default_sparse_c, default_glasso_lam = (
            _NO_BACKBONE_DATASETS[args.dataset]
        )
        data = loader(args.data_root or default_root)
        is_train = data.split_is_train
        C_tr, C_te = data.concept_labels[is_train], data.concept_labels[~is_train]
        y_tr, y_te = data.labels[is_train], data.labels[~is_train]
        sparse_c = args.sparse_c if args.sparse_c is not None else default_sparse_c
        glasso_lam = (
            args.group_lasso_lam
            if args.group_lasso_lam is not None
            else default_glasso_lam
        )
        suffix = (
            "" if args.dataset == "cub" else f"_{args.dataset}"
        )  # preserve pre-existing CUB paths
        out_path = Path(args.out or f"results/q1_no_backbone{suffix}.csv")
        cache_dir = Path(args.cache_dir or f"models/no_backbone{suffix}")
        extra = {}
        print(
            f"train={C_tr.shape[0]}, test={C_te.shape[0]}, concepts={C_tr.shape[1]}, "
            f"classes={len(data.class_names)}",
            flush=True,
        )

    configs = build_configs(sparse_c, glasso_lam, args.group_lasso_glmsaga_lam)
    fieldnames = list(extra) + [
        "sparsity",
        "label_f1",
        "avg_nonzero_weights_per_class",
        "global_concept_footprint",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out_path.exists() and not args.refit:
        with open(out_path, newline="") as f:
            done = {r["sparsity"] for r in csv.DictReader(f)}
        if done:
            print(
                f"resuming: {len(done)} configs already in {out_path}: {sorted(done)}",
                flush=True,
            )
    else:
        with open(out_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    for ci, (name, kind, param) in enumerate(configs):
        if name in done:
            print(
                f"[{ci + 1}/{len(configs)}] skipping {name}, already in {out_path}",
                flush=True,
            )
            continue
        print(f"[{ci + 1}/{len(configs)}] fitting {name}...", flush=True)
        W, b = _fit_or_load_wb(cache_dir / f"{name}.pkl", kind, param, C_tr, y_tr, args)
        y_hat = np.argmax(C_te @ W.T + b, axis=1)
        row = {
            **extra,
            "sparsity": name,
            "label_f1": label_f1(y_te, y_hat),
            "avg_nonzero_weights_per_class": float(np.mean(np.sum(W != 0, axis=1))),
            "global_concept_footprint": int(np.any(W != 0, axis=0).sum()),
        }
        print(
            f"{name:14s} F1={row['label_f1']:.3f}  avg support={row['avg_nonzero_weights_per_class']:.1f}  "
            f"global footprint={row['global_concept_footprint']}",
            flush=True,
        )
        with open(out_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

    with open(out_path, newline="") as f:
        n = len(list(csv.DictReader(f)))
    print(f"\n{n} total rows in {out_path}", flush=True)


def _train_backbone(args: argparse.Namespace) -> None:
    feat = load_features(args.features or f"features/{args.dataset}_clip.npz")
    if args.dataset == "celeba":
        data = load_celeba(args.data_root or "datasets/CelebA")
        concept_idx, target_idx = celeba_concept_columns(data, args.target)
        attribute_names = [data.attribute_names[i] for i in concept_idx]
        is_train, is_test = feat["split"] == 0, feat["split"] == 2
        Z_tr, Z_te = feat["features"][is_train], feat["features"][is_test]
        C_tr, C_te = (
            feat["attrs"][is_train][:, concept_idx],
            feat["attrs"][is_test][:, concept_idx],
        )
        y_tr, y_te = (
            feat["attrs"][is_train][:, target_idx].astype(int),
            feat["attrs"][is_test][:, target_idx].astype(int),
        )
        groups: list[np.ndarray] = []
        class_names = [f"not_{args.target}", args.target]
        out_dir = Path(args.out_dir or "models/celeba_backbone_full") / args.target
        probe_desc = (
            f"{len(attribute_names)} independent binary concepts (no one-hot groups)"
        )
        print(
            f"target={args.target!r}  train={Z_tr.shape[0]}, test={Z_te.shape[0]}, "
            f"concepts={len(attribute_names)}, train positive rate={y_tr.mean():.3f}",
            flush=True,
        )
    else:
        data = load_cub(args.data_root or "datasets/CUB_200_2011")
        is_train = feat["split_is_train"].astype(bool)
        Z_tr, Z_te = feat["features"][is_train], feat["features"][~is_train]
        C_tr, C_te = feat["concept_labels"][is_train], feat["concept_labels"][~is_train]
        y_tr, y_te = feat["labels"][is_train], feat["labels"][~is_train]
        groups = data.attribute_groups
        class_names, attribute_names = data.class_names, data.attribute_names
        out_dir = Path(args.out_dir or "models/backbone_full")
        probe_desc = f"{C_tr.shape[1]} concepts ({len(groups)} one-hot groups)"

    out_dir.mkdir(parents=True, exist_ok=True)
    probe_path = out_dir / "_probe.pkl"
    if probe_path.exists() and not args.refit:
        print(f"loading cached concept probe from {probe_path}", flush=True)
        with open(probe_path, "rb") as f:
            probe = pickle.load(f)
    else:
        print(
            f"fitting concept probe on {Z_tr.shape[0]} train images, {probe_desc}...",
            flush=True,
        )
        probe = fit_concept_probe(Z_tr, C_tr, groups=groups)
        with open(probe_path, "wb") as f:
            pickle.dump(probe, f)
    Chat_tr, Chat_te = probe.logits(Z_tr), probe.logits(Z_te)
    print(
        f"concept F1 (test, macro): {concept_f1(C_te, probe.hard_labels(Z_te)):.3f}",
        flush=True,
    )

    sparse_c = (
        args.sparse_c if args.sparse_c is not None else _BACKBONE_SPARSE_C[args.dataset]
    )
    glasso_lam = args.group_lasso_lam if args.group_lasso_lam is not None else []
    configs = build_configs(sparse_c, glasso_lam)
    for ci, (name, kind, param) in enumerate(configs):
        model_path = out_dir / f"{name}.pkl"
        if model_path.exists() and not args.refit:
            print(
                f"skipping {name} ({ci + 1}/{len(configs)}), already cached at {model_path}",
                flush=True,
            )
            continue
        print(f"fitting {name} ({ci + 1}/{len(configs)})...", flush=True)
        W, b = fit_layer(kind, param, Chat_tr, y_tr, args)
        y_hat = np.argmax(Chat_te @ W.T + b, axis=1)
        avg_support = float(np.mean(np.sum(W != 0, axis=1)))
        print(
            f"{name}: label F1={label_f1(y_te, y_hat):.3f}, avg concepts/class with nonzero weight={avg_support:.1f}",
            flush=True,
        )
        model = TrainedCBM(
            concept_probe=probe,
            W=W,
            b=b,
            concept_groups=groups,
            class_names=class_names,
            attribute_names=attribute_names,
        )
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        print(f"  saved to {model_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone",
        action="store_true",
        help="fit on a concept probe over CLIP features (embed.py) instead of ground-truth concepts",
    )
    parser.add_argument(
        "--dataset", choices=list(_NO_BACKBONE_DATASETS) + ["celeba"], default="cub"
    )
    parser.add_argument(
        "--data-root", default=None, help="defaults to the dataset's standard path"
    )
    parser.add_argument(
        "--target",
        default="Male",
        help="CelebA: attribute to predict; the other 39 become concepts",
    )
    parser.add_argument(
        "--features",
        default=None,
        help="--backbone only: defaults to features/<dataset>_clip.npz",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="no-backbone only: results CSV path (per-dataset default)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="--backbone only: models output dir (per-dataset default)",
    )
    parser.add_argument(
        "--cache-dir", default=None, help="no-backbone only: (W, b) cache dir"
    )
    parser.add_argument(
        "--sparse-c",
        type=float,
        nargs="+",
        default=None,
        help="Inverse L1 strength per per-class L1 variant (smaller = sparser). Defaults per dataset.",
    )
    parser.add_argument(
        "--group-lasso-lam",
        type=float,
        nargs="+",
        default=None,
        help="lambda per GLOBAL (across-class) group-lasso variant (ccbm.group_lasso FISTA) -- "
        "larger = sparser. Defaults per dataset (empty where there are no groups).",
    )
    parser.add_argument(
        "--group-lasso-glmsaga-lam",
        type=float,
        nargs="+",
        default=[],
        help="no-backbone only: same, but MadryLab's glm_saga (VLG-CBM's solver). "
        "Requires the `grouplasso` optional dependency group.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=2000,
        help="epoch/iteration cap for dense, group-lasso, and no-backbone L1 fits.",
    )
    parser.add_argument(
        "--l1-max-iter",
        type=int,
        default=300,
        help="--backbone only: SAGA epoch cap for L1 configs (kept modest -- only the sparsity "
        "pattern matters, and weak penalties on near-separable data converge slowly).",
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="ignore cached probe/models and refit from scratch",
    )
    args = parser.parse_args()

    if args.backbone and args.dataset not in _BACKBONE_SPARSE_C:
        parser.error(
            f"--backbone supports only {list(_BACKBONE_SPARSE_C)}, not {args.dataset!r}"
        )

    if args.backbone:
        _train_backbone(args)
    else:
        _train_no_backbone(args)


if __name__ == "__main__":
    main()
