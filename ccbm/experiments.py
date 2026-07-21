"""Shared helpers for the k*/grow_shrink experiment driver (sweep.py)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from ccbm.heuristics import topk_activation, topk_product, topk_weight
from ccbm.oracle import grow_shrink, oracle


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
    each concept free within its own admissible range -- [0, 1] per concept,
    plus the simplex sum=1 for grouped ones). Returns {"activation": k*,
    "weight": k*, "product": k*}."""
    k_dim = c.shape[0]
    # [0, 1] per concept, not +-inf: every concept -- grouped (softmax) or
    # ungrouped (sigmoid) -- is a probability by construction (ccbm.model.
    # ConceptProbe), so "universal" (no assumption about the input
    # distribution) should still respect the representation's own admissible
    # range, the same way oracle()'s group handling already clamps grouped
    # members to the simplex regardless of what box is passed in. Grouped
    # concepts are unaffected either way (that clamp already forces [0, 1]);
    # this only changes ungrouped concepts, which previously got a literal
    # +-inf box despite being sigmoid-bounded.
    l_box, u_box = np.full(k_dim, 0.0), np.full(k_dim, 1.0)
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
    # [0, 1] per concept, not +-inf: every concept -- grouped (softmax) or
    # ungrouped (sigmoid) -- is a probability by construction (ccbm.model.
    # ConceptProbe), so "universal" (no assumption about the input
    # distribution) should still respect the representation's own admissible
    # range, the same way oracle()'s group handling already clamps grouped
    # members to the simplex regardless of what box is passed in. Grouped
    # concepts are unaffected either way (that clamp already forces [0, 1]);
    # this only changes ungrouped concepts, which previously got a literal
    # +-inf box despite being sigmoid-bounded.
    l_box, u_box = np.full(k_dim, 0.0), np.full(k_dim, 1.0)
    all_seeds = {
        "index": list(range(k_dim)),
        "weight": list(np.argsort(-np.abs(W[y]))),
        "activation": list(np.argsort(-c)),
        "product": list(np.argsort(-np.abs(c * W[y]))),
    }
    seeds = {name: all_seeds[name] for name in seed_names}
    sizes = {
        name: len(grow_shrink(W, b, y, c, l_box, u_box, groups=groups, order=order))
        for name, order in seeds.items()
    }
    best_name = min(sizes, key=sizes.get)
    return sizes[best_name], best_name
