"""Shared helpers for the k*/grow_shrink drivers (ccbm.cdf)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from ccbm.heuristics import topk_activation, topk_product, topk_weight
from ccbm.oracle import grow_shrink, oracle


def load_test_features_and_labels(feat: dict) -> tuple[np.ndarray, np.ndarray]:
    """(Z_te, y_te) from an embed.py features dict (split: 0=train/1=val/2=test)."""
    is_test = feat["split"] == 2
    return feat["features"][is_test], feat["labels"][is_test].astype(int)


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
    """Smallest k where heuristic_fn(k) is a valid weak-CAXp, by binary
    search. Exact, not an approximation: top-k sets are nested prefixes and
    validity is monotone under superset, so validity(k) is monotone.

    None if even heuristic_fn(k_max) fails -- impossible when k_max is the
    full concept count, so it only signals a deliberately small k_max.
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


def _default_box(k_dim: int, box: tuple[np.ndarray, np.ndarray] | None):
    """(l, u), defaulting to [0, 1] -- concepts are probabilities by
    construction, so even a "universal" certificate should respect that.

    Shared by minimal_k_star and grow_shrink_best_seed, which MUST get the
    same box: they are reported side by side for the same instance.
    """
    if box is None:
        return np.full(k_dim, 0.0), np.full(k_dim, 1.0)
    return box


def minimal_k_star(
    W: np.ndarray,
    b: np.ndarray,
    y: int,
    c: np.ndarray,
    groups: list[np.ndarray] | None = None,
    box: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, int]:
    """minimal_heuristic_k for all three heuristics -> {"activation": k*,
    "weight": k*, "product": k*}. Pass box=(-inf, +inf) for the
    concepts-as-logits ablation."""
    k_dim = c.shape[0]
    l_box, u_box = _default_box(k_dim, box)
    return {
        "activation": minimal_heuristic_k(
            lambda k: topk_activation(c, k), W, b, y, c, l_box, u_box, groups, k_dim
        ),
        "weight": minimal_heuristic_k(
            lambda k: topk_weight(W[y], k), W, b, y, c, l_box, u_box, groups, k_dim
        ),
        "product": minimal_heuristic_k(
            lambda k: topk_product(c, W[y], k), W, b, y, c, l_box, u_box, groups, k_dim
        ),
    }


def seed_orders(W: np.ndarray, y: int, c: np.ndarray) -> dict[str, list[int]]:
    """Concept orders to seed grow_shrink's grow phase with, one per
    heuristic ranking. Single source of truth for GROW_SHRINK_SEEDS: the CDF
    plots and algo_compare.py must seed grow-shrink identically, or their
    numbers aren't about the same algorithm."""
    return {
        "weight": list(np.argsort(-np.abs(W[y]))),
        "activation": list(np.argsort(-c)),
        "product": list(np.argsort(-np.abs(c * W[y]))),
    }


GROW_SHRINK_SEEDS = ("weight", "activation", "product")


def grow_shrink_best_seed(
    W: np.ndarray,
    b: np.ndarray,
    y: int,
    c: np.ndarray,
    groups: list[np.ndarray] | None = None,
    box: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[int, str]:
    """grow_shrink once per seed order -> (smallest size, winning seed).
    Different seeds reach different subset-minimal sets, so the min over a
    few tightens the (#P-hard) true minimum.

    `box` must match the one given to minimal_k_star; see _default_box.
    """
    l_box, u_box = _default_box(c.shape[0], box)
    sizes = {
        name: len(grow_shrink(W, b, y, c, l_box, u_box, groups=groups, order=order))
        for name, order in seed_orders(W, y, c).items()
    }
    best_name = min(sizes, key=sizes.get)
    return sizes[best_name], best_name
