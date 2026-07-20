"""Pick Lasso-lambda / group-lasso-lambda values for a no-backbone dataset by
F1 degradation relative to the dense model (99%/95%/90% of dense F1, plus the
last pre-collapse point), instead of an ad hoc log-grid -- see
ccbm.experiments.find_sparsity_anchors's docstring for why.

Prints the chosen anchors; pass them to train.py via --lasso-lam /
--group-lasso-lam by hand (this script only picks the grid, it doesn't run
the (much more expensive) group-aware certification sweep).

Usage:
    uv run python find_anchors.py --dataset car
"""

from __future__ import annotations

import argparse

import numpy as np

from ccbm.data import (
    load_car_evaluation,
    load_cub,
    load_mushroom,
    load_nursery,
    load_zoo,
)
from ccbm.experiments import pick_sparsity_anchors
from ccbm.group_lasso import fit_group_lasso_layer
from ccbm.model import fit_inference_layer, label_f1

_DATASETS = {
    "cub": (load_cub, "datasets/CUB_200_2011"),
    "zoo": (load_zoo, "datasets/zoo"),
    "car": (load_car_evaluation, "datasets/car_evaluation"),
    "mushroom": (load_mushroom, "datasets/mushroom"),
    "nursery": (load_nursery, "datasets/nursery"),
}

_LASSO_GRID = [0.333, 1.0, 3.33, 10.0, 33.3, 100.0, 333.0, 1000.0]
_GLASSO_GRID = [0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(_DATASETS), required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument(
        "--glasso-max-iter",
        type=int,
        default=5000,
        help="FISTA cap for the anchor SCAN only (not the final anchored fit): exact convergence "
        "doesn't matter for picking a sparsity level, only the F1/support trend does, so this "
        "is kept modest to make the (up to 8-point) scan tractable on larger datasets.",
    )
    parser.add_argument(
        "--skip-glasso", action="store_true", help="dataset has no attribute groups"
    )
    args = parser.parse_args()

    loader, default_root = _DATASETS[args.dataset]
    data = loader(args.data_root or default_root)
    C, y = data.concept_labels, data.labels
    is_train = data.split_is_train
    C_tr, C_te = C[is_train], C[~is_train]
    y_tr, y_te = y[is_train], y[~is_train]
    print(
        f"{args.dataset}: train={C_tr.shape[0]}, test={C_te.shape[0]}, concepts={C_tr.shape[1]}, "
        f"classes={len(data.class_names)}, groups={len(data.attribute_groups)}",
        flush=True,
    )

    W_dense, b_dense = fit_inference_layer(
        C_tr, y_tr, sparse=False, lam=1.0, max_iter=args.max_iter
    )
    dense_f1 = label_f1(y_te, np.argmax(C_te @ W_dense.T + b_dense, axis=1))
    dense_support = float(np.mean(np.sum(W_dense != 0, axis=1)))
    print(f"dense: F1={dense_f1:.4f}, support={dense_support:.1f}", flush=True)

    def lasso_eval(lam: float) -> tuple[float, float]:
        W, b = fit_inference_layer(C_tr, y_tr, sparse=True, lam=lam, max_iter=args.max_iter)
        f1 = label_f1(y_te, np.argmax(C_te @ W.T + b, axis=1))
        support = float(np.mean(np.sum(W != 0, axis=1)))
        return f1, support

    print("\n--- Lasso (per-class L1) scan ---", flush=True)
    lasso_scanned = []
    for lam in _LASSO_GRID:
        f1, supp = lasso_eval(lam)
        lasso_scanned.append((lam, f1, supp))
        print(f"  lam={lam:<8g} F1={f1:.4f} support={supp:.1f}", flush=True)
    anchors = pick_sparsity_anchors(lasso_scanned, dense_f1)
    print(f"chosen Lasso lambda anchors: {[round(p, 4) for p, _, _ in anchors]}", flush=True)
    for p, f1, supp in anchors:
        print(
            f"  lam={p:<8g} F1={f1:.4f} ({f1 / dense_f1:.1%} of dense) support={supp:.1f}",
            flush=True,
        )

    if args.skip_glasso or not data.attribute_groups:
        return

    def glasso_eval(lam: float) -> tuple[float, float]:
        W, b = fit_group_lasso_layer(C_tr, y_tr, lam=lam, max_iter=args.glasso_max_iter)
        f1 = label_f1(y_te, np.argmax(C_te @ W.T + b, axis=1))
        support = float(np.mean(np.sum(W != 0, axis=1)))
        return f1, support

    print("\n--- Group-lasso scan ---", flush=True)
    glasso_scanned = []
    for lam in _GLASSO_GRID:
        f1, supp = glasso_eval(lam)
        glasso_scanned.append((lam, f1, supp))
        print(f"  lam={lam:<8g} F1={f1:.4f} support={supp:.1f}", flush=True)
    anchors = pick_sparsity_anchors(glasso_scanned, dense_f1)
    print(
        f"chosen group-lasso lambda anchors: {[round(p, 4) for p, _, _ in anchors]}",
        flush=True,
    )
    for p, f1, supp in anchors:
        print(
            f"  lam={p:<8g} F1={f1:.4f} ({f1 / dense_f1:.1%} of dense) support={supp:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
