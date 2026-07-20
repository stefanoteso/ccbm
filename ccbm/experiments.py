"""Shared helpers for the k*/grow_shrink experiment driver (sweep.py) and for
the Support/Footprint anchor search used by train.py."""

from __future__ import annotations

from typing import Callable

import numpy as np

from ccbm.heuristics import topk_activation, topk_product, topk_weight
from ccbm.oracle import grow_shrink, oracle

_INF = np.inf

# Coarse log-grids for the Lasso/group-lasso F1-degradation anchor search
# (pick_sparsity_anchors/find_sparsity_anchors below), used by train.py's
# _pick_lam whenever --lasso-lam/--group-lasso-lam isn't given explicitly, so
# the anchors track the current training setup instead of a hand-picked grid
# that can go stale.
LASSO_SCAN_GRID = [0.333, 1.0, 3.33, 10.0, 33.3, 100.0, 333.0, 1000.0]
GLASSO_SCAN_GRID = [0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2]


def load_test_features_and_labels(
    feat: dict, target: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (Z_te, y_te): test-split features and integer labels, from a
    features .npz dict produced by embed.py (CUB or CelebA) -- the two
    schemas differ:
      - CUB-style: "labels" (int, multiclass 0..199) + "split_is_train" (bool).
      - CelebA-style: "attrs" (float 0/1, one column per attribute) +
        "attribute_names" + "split" (0=train, 1=val, 2=test). `target` picks
        which attribute column is the label (required for this schema, since
        there is no single fixed "label" column).
    """
    Z = feat["features"]
    if "labels" in feat:
        is_train = feat["split_is_train"].astype(bool)
        return Z[~is_train], feat["labels"][~is_train]
    if target is None:
        raise ValueError(
            "this features file is CelebA-style (has 'attrs'/'attribute_names'/'split', not "
            "'labels'/'split_is_train') -- pass --target to pick which attribute is the label"
        )
    attribute_names = list(feat["attribute_names"])
    target_idx = attribute_names.index(target)
    is_test = feat["split"] == 2
    y = feat["attrs"][:, target_idx].astype(int)
    return Z[is_test], y[is_test]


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


def minimal_heuristic_k(
    heuristic_fn: Callable[[int], frozenset[int]],
    W: np.ndarray,
    b: np.ndarray,
    y: int,
    c: np.ndarray,
    l: np.ndarray,
    u: np.ndarray,
    groups: list[np.ndarray] | None,
    k_max: int,
) -> int | None:
    """Smallest k in [0, k_max] such that heuristic_fn(k) (e.g. topk_weight
    at that k) is a valid universal weak-CAXp, found by binary search.

    Exploits two monotonicity facts, not an approximation: (1) each
    heuristic's top-k set is a nested prefix of one fixed global ranking, so
    heuristic_fn(k) subseteq heuristic_fn(k+1); (2) weak-CAXp validity is
    monotone under superset (fixing MORE concepts can only shrink the
    adversary's feasible region, never enlarge it -- grow_shrink's own grow
    phase relies on the same fact). Together these make validity(k) a
    monotone-nondecreasing boolean function of k, so binary search finds the
    minimal validating k in O(log k_max) oracle() calls instead of an O(k_max)
    or fixed-multi-k sweep.

    Returns None if not even heuristic_fn(k_max) validates (should not
    happen when k_max = total concept count, since fixing everything always
    reproduces c exactly -- kept as an explicit signal rather than silently
    returning k_max, in case a caller passes a smaller k_max on purpose).
    """
    if not oracle(heuristic_fn(k_max), W, b, y, c, l, u, groups).is_weak_caxp:
        return None
    lo, hi = 0, k_max
    while lo < hi:
        mid = (lo + hi) // 2
        if oracle(heuristic_fn(mid), W, b, y, c, l, u, groups).is_weak_caxp:
            hi = mid
        else:
            lo = mid + 1
    return lo


def minimal_k_star(
    W: np.ndarray,
    b: np.ndarray,
    y: int,
    c: np.ndarray,
    groups: list[np.ndarray] | None = None,
) -> dict[str, int]:
    """minimal_heuristic_k for all three heuristics (universal certificate:
    unbounded box). Returns {"activation": k*, "weight": k*, "product": k*}."""
    k_dim = c.shape[0]
    l_inf, u_inf = np.full(k_dim, -_INF), np.full(k_dim, _INF)
    return {
        "activation": minimal_heuristic_k(
            lambda k: topk_activation(c, k), W, b, y, c, l_inf, u_inf, groups, k_dim
        ),
        "weight": minimal_heuristic_k(
            lambda k: topk_weight(W[y], k), W, b, y, c, l_inf, u_inf, groups, k_dim
        ),
        "product": minimal_heuristic_k(
            lambda k: topk_product(c, W[y], k), W, b, y, c, l_inf, u_inf, groups, k_dim
        ),
    }


def grow_shrink_best_seed(
    W: np.ndarray,
    b: np.ndarray,
    y: int,
    c: np.ndarray,
    groups: list[np.ndarray] | None = None,
    seed_names: tuple[str, ...] = ("index", "weight", "activation", "product"),
) -> tuple[int, str]:
    """Runs grow_shrink once per seed order in `seed_names` (subset of
    index/weight/activation/product) and returns (smallest size, name of the
    winning seed). Unlike minimal_k_star, this is NOT a search over k --
    grow_shrink already constructs a subset-minimal weak CAXp directly (with
    its own grow-then-shrink procedure) for a GIVEN seed order; different
    seeds can land on different subset-minimal sets of different sizes, so
    taking the min over a handful of natural seeds tightens the (#P-hard-to-
    compute-exactly) true-minimum estimate without changing what makes
    grow_shrink's output categorically smaller than any raw heuristic prefix
    -- the shrink phase's local irreducibility check, present regardless of
    seed. "index" (plain concept-index order, no model information at all)
    is the most expensive seed to run -- its grow phase has no guidance, so
    it can take many more oracle() calls to reach a first valid weak-CAXp
    than a model-informed seed -- drop it from seed_names for a faster,
    still-informative approximation when compute is tight."""
    k_dim = c.shape[0]
    l_inf, u_inf = np.full(k_dim, -_INF), np.full(k_dim, _INF)
    all_seeds = {
        "index": list(range(k_dim)),
        "weight": list(np.argsort(-np.abs(W[y]))),
        "activation": list(np.argsort(-c)),
        "product": list(np.argsort(-np.abs(c * W[y]))),
    }
    seeds = {name: all_seeds[name] for name in seed_names}
    sizes = {
        name: len(grow_shrink(W, b, y, c, l_inf, u_inf, groups=groups, order=order))
        for name, order in seeds.items()
    }
    best_name = min(sizes, key=sizes.get)
    return sizes[best_name], best_name
