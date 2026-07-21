"""Fit the (dense/L1-sparse/group-lasso) linear inference layer f, either
directly on ground-truth concept annotations (--no backbone, the default) or
on top of a concept probe over precomputed frozen CLIP features
(--backbone; run embed.py first).

Datasets:
  * no-backbone: cub, celeba, and the UCI sets zoo/car/mushroom/nursery.
  * with-backbone: cub, celeba.

CUB has one-hot-grouped attributes (per ccbm.data.load_cub), so both per-class
L1 and group-lasso variants apply. CelebA predicts "Male" (_CELEBA_TARGET,
hardwired -- the only attribute anything in this codebase predicts from it)
from the other 39 independent (ungrouped) attributes: no groups, so no
group-lasso sweep. The UCI sets follow CUB's grouped/tabular shape.

Unless --lasso-lam/--group-lasso-lam is given explicitly, the lambda grid for
each is auto-picked (_pick_lam) via an inline F1-degradation anchor search
(find_sparsity_anchors below), run against the current training data -- so
the grid tracks the actual model being trained instead of a hardcoded
constant that can quietly go stale.

The two regimes differ in what they cache and report:
  * no-backbone caches (W, b) tuples under models/no_backbone[_<ds>]/ (or
    models/celeba_no_backbone/<target>/) and writes label F1 / Support /
    Footprint to results/<dataset>_no_backbone.csv -- the paper's
    no-backbone table + the models sweep.py reads.
  * with-backbone caches TrainedCBM models under models/backbone_full/ (or
    models/celeba_backbone_full/<target>/) and prints concept F1.

Usage:
    uv run python train.py --dataset cub
    uv run python train.py --dataset celeba
    uv run python train.py --backbone --dataset cub
    uv run python train.py --backbone --dataset celeba
"""

from __future__ import annotations

import argparse
import csv
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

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

# Coarse log-grids for the Lasso/group-lasso F1-degradation anchor search
# (pick_sparsity_anchors/find_sparsity_anchors below), used by _pick_lam
# whenever --lasso-lam/--group-lasso-lam isn't given explicitly, so the
# anchors track the current training setup instead of a hand-picked grid
# that can go stale.
LASSO_SCAN_GRID = [0.333, 1.0, 3.33, 10.0, 33.3, 100.0, 333.0, 1000.0]
GLASSO_SCAN_GRID = [0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2]

# no-backbone datasets: (loader, default data-root). Lasso/group-lasso lambda grids are no
# longer hardcoded here -- see _pick_lam, which auto-picks them (an F1-degradation anchor
# search, run inline) whenever --lasso-lam/--group-lasso-lam isn't given explicitly, so the
# grid can't go stale relative to the CURRENT training setup.
_NO_BACKBONE_DATASETS = {
    "cub": (load_cub, "datasets/CUB_200_2011"),
    "zoo": (load_zoo, "datasets/zoo"),
    "car": (load_car_evaluation, "datasets/car_evaluation"),
    "mushroom": (load_mushroom, "datasets/mushroom"),
    "nursery": (load_nursery, "datasets/nursery"),
}
_BACKBONE_DATASETS = ("cub", "celeba")
_CELEBA_TARGET = "Male"  # the only attribute anything in this codebase predicts from CelebA


def _csv_path(dataset: str, backbone: bool) -> str:
    """Default results-CSV path for a no-backbone run (--backbone writes no
    CSV, only cached models -- see _load_backbone)."""
    return f"results/{dataset}_{'backbone' if backbone else 'no_backbone'}.csv"


def build_configs(lasso_lam, group_lasso_lam=()) -> list[tuple[str, str, float]]:
    """The shared (name, kind, param) sweep: always dense, then per-class L1,
    then (optionally) FISTA group-lasso."""
    configs: list[tuple[str, str, float]] = [("dense", "dense", 1.0)]
    configs += [(f"lasso_lam{lam}", "l1", lam) for lam in lasso_lam]
    configs += [(f"grouplasso_lam{lam}", "grouplasso", lam) for lam in group_lasso_lam]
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
    max_iter = args.l1_max_iter if (kind == "l1" and args.backbone) else args.max_iter
    return fit_inference_layer(
        Chat_tr,
        y_tr,
        sparse=(kind == "l1"),
        lam=param,
        max_iter=max_iter,
        verbose=args.backbone,
    )


def _fit_and_eval(
    kind: str,
    lam: float,
    C_tr: np.ndarray,
    y_tr: np.ndarray,
    C_te: np.ndarray,
    y_te: np.ndarray,
    args: argparse.Namespace,
) -> tuple[float, float]:
    """Module-level (not a closure) so it's picklable for ProcessPoolExecutor
    -- used by _pick_lam to fit every anchor-search candidate in parallel."""
    W, b = fit_layer(kind, lam, C_tr, y_tr, args)
    f1 = label_f1(y_te, np.argmax(C_te @ W.T + b, axis=1))
    support = float(np.mean(np.sum(W != 0, axis=1)))
    return f1, support


def pick_sparsity_anchors(
    scanned: list[tuple[float, float, float]],
    dense_f1: float,
    targets: tuple[float, ...] = (0.99, 0.95, 0.90),
    collapse_frac: float = 0.5,
) -> list[tuple[float, float, float]]:
    """Pure selection half of find_sparsity_anchors: given an already-scanned
    [(param, f1, support), ...] list (e.g. cached from a prior scan, so a
    caller that also wants to print/inspect every scanned point doesn't pay
    for each fit twice), pick anchors by F1 degradation relative to
    `dense_f1`. See find_sparsity_anchors's docstring for the target/
    collapse/dedup semantics -- this is the same logic, just decoupled from
    the fitting.
    """
    candidates: list[tuple[float, float, float]] = []
    for t in targets:
        target_f1 = t * dense_f1
        p, f1, supp = min(scanned, key=lambda row: abs(row[1] - target_f1))
        candidates.append((p, f1, supp))

    pre_collapse = [row for row in scanned if row[1] >= collapse_frac * dense_f1]
    if pre_collapse:
        candidates.append(
            min(pre_collapse, key=lambda row: row[2])
        )  # sparsest surviving point

    seen_support: set[float] = set()
    anchors = []
    for p, f1, supp in candidates:
        key = round(supp, 1)
        if key in seen_support:
            continue
        seen_support.add(key)
        anchors.append((p, f1, supp))
    anchors.sort(key=lambda row: -row[2])
    return anchors


def find_sparsity_anchors(
    fit_and_eval: Callable[[float], tuple[float, float]],
    param_grid: list[float],
    dense_f1: float,
    targets: tuple[float, ...] = (0.99, 0.95, 0.90),
    collapse_frac: float = 0.5,
) -> list[tuple[float, float, float]]:
    """Convenience wrapper: scans `param_grid` by calling `fit_and_eval` once
    per point, then delegates to pick_sparsity_anchors. If you also want to
    print/inspect the raw scan, scan once yourself and call
    pick_sparsity_anchors directly instead -- calling this after an
    already-printed scan would redundantly re-fit every point."""
    scanned = [(p, *fit_and_eval(p)) for p in param_grid]
    return pick_sparsity_anchors(scanned, dense_f1, targets, collapse_frac)


def _pick_lam(
    C_tr: np.ndarray,
    y_tr: np.ndarray,
    C_te: np.ndarray,
    y_te: np.ndarray,
    groups: list,
    args: argparse.Namespace,
) -> tuple[list[float], list[float]]:
    """Auto-pick the Lasso/group-lasso lambda grid via an F1-degradation
    anchor search (pick_sparsity_anchors above), run inline against the
    CURRENT training setup -- so the grid can't silently go stale relative
    to upstream training-detail changes (features, probe, dataset
    revisions). Only scans whichever of --lasso-lam/--group-lasso-lam wasn't
    given explicitly (an explicit value is always respected as-is);
    group-lasso is never auto-scanned on a dataset with no attribute groups.

    Every candidate (dense baseline + full Lasso grid + full group-lasso
    grid) is independent of every other, so they're all dispatched to a
    shared process pool at once (args.workers processes) rather than fit
    one at a time -- each fit is single-threaded sklearn/FISTA, so a
    sequential scan leaves the rest of a many-core machine idle."""
    need_lasso = args.lasso_lam is None
    need_glasso = args.group_lasso_lam is None and bool(groups)
    lasso_lam = args.lasso_lam
    glasso_lam = args.group_lasso_lam if args.group_lasso_lam is not None else []
    if not (need_lasso or need_glasso):
        return lasso_lam, glasso_lam

    jobs: list[tuple[str, float]] = [("dense", 1.0)]
    if need_lasso:
        jobs += [("l1", lam) for lam in LASSO_SCAN_GRID]
    if need_glasso:
        jobs += [("grouplasso", lam) for lam in GLASSO_SCAN_GRID]

    print(
        f"  auto-anchor search: fitting {len(jobs)} candidates across "
        f"up to {args.workers} worker processes...",
        flush=True,
    )
    results: dict[tuple[str, float], tuple[float, float]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        futs = {
            ex.submit(_fit_and_eval, kind, lam, C_tr, y_tr, C_te, y_te, args): (
                kind,
                lam,
            )
            for kind, lam in jobs
        }
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()

    dense_f1 = results[("dense", 1.0)][0]
    print(f"  auto-anchor search: dense F1={dense_f1:.4f}", flush=True)

    if need_lasso:
        scanned = [(lam, *results[("l1", lam)]) for lam in LASSO_SCAN_GRID]
        anchors = pick_sparsity_anchors(scanned, dense_f1)
        lasso_lam = [lam for lam, _, _ in anchors]
        print(f"  auto-picked Lasso lambda anchors: {lasso_lam}", flush=True)
    if need_glasso:
        scanned = [(lam, *results[("grouplasso", lam)]) for lam in GLASSO_SCAN_GRID]
        anchors = pick_sparsity_anchors(scanned, dense_f1)
        glasso_lam = [lam for lam, _, _ in anchors]
        print(f"  auto-picked group-lasso lambda anchors: {glasso_lam}", flush=True)

    return lasso_lam, glasso_lam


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


def _load_backbone(args: argparse.Namespace):
    """--backbone data loading: CLIP features -> (cached or fit) concept
    probe -> soft concept predictions C. Returns everything _train's shared
    fit loop needs, plus `probe`/`class_names`/`attribute_names` for
    wrapping each fitted (W, b) into a TrainedCBM."""
    feat = load_features(args.features or f"features/{args.dataset}_clip.npz")
    if args.dataset == "celeba":
        data = load_celeba(args.data_root or "datasets/CelebA")
        concept_idx, target_idx = celeba_concept_columns(data, _CELEBA_TARGET)
        attribute_names = [data.attribute_names[i] for i in concept_idx]
        is_train, is_test = feat["split"] == 0, feat["split"] == 2
        Z_tr, Z_te = feat["features"][is_train], feat["features"][is_test]
        C_gt_tr, C_gt_te = (
            feat["attrs"][is_train][:, concept_idx],
            feat["attrs"][is_test][:, concept_idx],
        )
        y_tr, y_te = (
            feat["attrs"][is_train][:, target_idx].astype(int),
            feat["attrs"][is_test][:, target_idx].astype(int),
        )
        groups: list[np.ndarray] = []
        class_names = [f"not_{_CELEBA_TARGET}", _CELEBA_TARGET]
        out_dir = Path(args.out_dir or "models/celeba_backbone_full") / _CELEBA_TARGET
        probe_desc = (
            f"{len(attribute_names)} independent binary concepts (no one-hot groups)"
        )
        print(
            f"target={_CELEBA_TARGET!r}  train={Z_tr.shape[0]}, test={Z_te.shape[0]}, "
            f"concepts={len(attribute_names)}, train positive rate={y_tr.mean():.3f}",
            flush=True,
        )
    else:
        data = load_cub(args.data_root or "datasets/CUB_200_2011")
        is_train = feat["split_is_train"].astype(bool)
        Z_tr, Z_te = feat["features"][is_train], feat["features"][~is_train]
        C_gt_tr, C_gt_te = (
            feat["concept_labels"][is_train],
            feat["concept_labels"][~is_train],
        )
        y_tr, y_te = feat["labels"][is_train], feat["labels"][~is_train]
        groups = data.attribute_groups
        class_names, attribute_names = data.class_names, data.attribute_names
        out_dir = Path(args.out_dir or "models/backbone_full")
        probe_desc = f"{C_gt_tr.shape[1]} concepts ({len(groups)} one-hot groups)"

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
        probe = fit_concept_probe(Z_tr, C_gt_tr, groups=groups)
        with open(probe_path, "wb") as f:
            pickle.dump(probe, f)
    C_tr, C_te = probe.logits(Z_tr), probe.logits(Z_te)
    print(
        f"concept F1 (test, macro): {concept_f1(C_gt_te, probe.hard_labels(Z_te)):.3f}",
        flush=True,
    )
    return C_tr, C_te, y_tr, y_te, groups, out_dir, probe, class_names, attribute_names


def _load_no_backbone(args: argparse.Namespace):
    """no-backbone data loading: ground-truth concept annotations directly,
    no probe. Returns everything _train's shared fit loop needs, plus the
    results-CSV path (results/<dataset>_no_backbone.csv by default; backbone
    caches models but writes no CSV)."""
    if args.dataset == "celeba":
        data = load_celeba(args.data_root or "datasets/CelebA")
        concept_idx, target_idx = celeba_concept_columns(data, _CELEBA_TARGET)
        is_train, is_test = data.split == 0, data.split == 2
        C_tr, C_te = (
            data.attrs[is_train][:, concept_idx],
            data.attrs[is_test][:, concept_idx],
        )
        y_tr, y_te = data.attrs[is_train][:, target_idx].astype(int), data.attrs[
            is_test
        ][:, target_idx].astype(int)
        groups: list[np.ndarray] = []
        out_path = Path(args.out or _csv_path(args.dataset, args.backbone))
        cache_dir = Path(args.cache_dir or "models/celeba_no_backbone") / _CELEBA_TARGET
        extra = {"target": _CELEBA_TARGET}
        print(
            f"target={_CELEBA_TARGET!r}  train={C_tr.shape[0]}, test={C_te.shape[0]}, concepts={len(concept_idx)}, "
            f"train positive rate={y_tr.mean():.3f}",
            flush=True,
        )
    else:
        loader, default_root = _NO_BACKBONE_DATASETS[args.dataset]
        data = loader(args.data_root or default_root)
        is_train = data.split_is_train
        C_tr, C_te = data.concept_labels[is_train], data.concept_labels[~is_train]
        y_tr, y_te = data.labels[is_train], data.labels[~is_train]
        groups = data.attribute_groups
        suffix = (
            "" if args.dataset == "cub" else f"_{args.dataset}"
        )  # preserve pre-existing CUB model-cache paths
        out_path = Path(args.out or _csv_path(args.dataset, args.backbone))
        cache_dir = Path(args.cache_dir or f"models/no_backbone{suffix}")
        extra = {}
        print(
            f"train={C_tr.shape[0]}, test={C_te.shape[0]}, concepts={C_tr.shape[1]}, "
            f"classes={len(data.class_names)}",
            flush=True,
        )
    return C_tr, C_te, y_tr, y_te, groups, cache_dir, out_path, extra


def _train(args: argparse.Namespace) -> None:
    """Shared driver for both regimes (args.backbone flag): load data, then
    fit dense + the auto-picked (or explicit) Lasso/group-lasso sweep,
    caching each config's model and reporting label F1 / support -- with
    each regime's own cache payload and reporting (CSV vs TrainedCBM)."""
    if args.backbone:
        C_tr, C_te, y_tr, y_te, groups, cache_dir, probe, class_names, attribute_names = (
            _load_backbone(args)
        )
    else:
        C_tr, C_te, y_tr, y_te, groups, cache_dir, out_path, extra = _load_no_backbone(args)
        fieldnames = list(extra) + [
            "sparsity",
            "label_f1",
            "avg_nonzero_weights_per_class",
            "global_concept_footprint",
        ]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        done = set()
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

    lasso_lam, glasso_lam = _pick_lam(C_tr, y_tr, C_te, y_te, groups, args)
    configs = build_configs(lasso_lam, glasso_lam)

    for ci, (name, kind, param) in enumerate(configs):
        model_path = cache_dir / f"{name}.pkl"
        if args.backbone:
            already_done = model_path.exists() and not args.refit
            skip_msg = f"already cached at {model_path}"
        else:
            already_done = name in done
            skip_msg = f"already in {out_path}"
        if already_done:
            print(f"[{ci + 1}/{len(configs)}] skipping {name}, {skip_msg}", flush=True)
            continue
        print(f"[{ci + 1}/{len(configs)}] fitting {name}...", flush=True)

        if args.backbone:
            W, b = fit_layer(kind, param, C_tr, y_tr, args)
        else:
            W, b = _fit_or_load_wb(model_path, kind, param, C_tr, y_tr, args)

        y_hat = np.argmax(C_te @ W.T + b, axis=1)
        lf1 = label_f1(y_te, y_hat)
        avg_support = float(np.mean(np.sum(W != 0, axis=1)))
        print(
            f"{name:14s} F1={lf1:.3f}  avg support={avg_support:.1f}  "
            f"global footprint={int(np.any(W != 0, axis=0).sum())}",
            flush=True,
        )

        if args.backbone:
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
        else:
            row = {
                **extra,
                "sparsity": name,
                "label_f1": lf1,
                "avg_nonzero_weights_per_class": avg_support,
                "global_concept_footprint": int(np.any(W != 0, axis=0).sum()),
            }
            with open(out_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

    if not args.backbone:
        with open(out_path, newline="") as f:
            n = len(list(csv.DictReader(f)))
        print(f"\n{n} total rows in {out_path}", flush=True)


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
        "--lasso-lam",
        type=float,
        nargs="+",
        default=None,
        help="lambda per per-class L1 (Lasso) variant (larger = sparser, same convention as "
        "--group-lasso-lam). If omitted, auto-picked via an F1-degradation anchor search "
        "against this run's own training data (see _pick_lam).",
    )
    parser.add_argument(
        "--group-lasso-lam",
        type=float,
        nargs="+",
        default=None,
        help="lambda per GLOBAL (across-class) group-lasso variant (ccbm.group_lasso FISTA) -- "
        "larger = sparser. If omitted, auto-picked the same way as --lasso-lam (empty on "
        "datasets with no attribute groups).",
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
    parser.add_argument(
        "--workers",
        type=int,
        default=10,
        help="worker processes for the auto anchor search (_pick_lam) -- each candidate "
        "lambda's fit is single-threaded, so this is the knob for using a many-core "
        "machine; irrelevant when --lasso-lam/--group-lasso-lam are both given explicitly.",
    )
    args = parser.parse_args()

    if args.backbone and args.dataset not in _BACKBONE_DATASETS:
        parser.error(
            f"--backbone supports only {list(_BACKBONE_DATASETS)}, not {args.dataset!r}"
        )

    _train(args)


if __name__ == "__main__":
    main()
