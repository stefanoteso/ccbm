"""Tests for ccbm.experiments's k*/grow_shrink helpers (minimal_heuristic_k,
minimal_k_star, grow_shrink_best_seed)."""

import numpy as np


def test_minimal_heuristic_k_matches_brute_force_scan():
    """Binary search's result must match a plain linear scan for the smallest
    validating k, since validity(k) is monotone and the two should agree
    exactly (not just approximately)."""
    from ccbm.experiments import minimal_heuristic_k
    from ccbm.heuristics import topk_weight
    from ccbm.oracle import oracle

    rng = np.random.default_rng(0)
    W = rng.normal(size=(5, 10))
    b = rng.normal(size=5)
    c = rng.normal(size=10)
    y = int(np.argmax(c @ W.T + b))
    k_dim = 10
    l_inf, u_inf = np.full(k_dim, -np.inf), np.full(k_dim, np.inf)

    found = minimal_heuristic_k(lambda k: topk_weight(W[y], k), W, b, y, c, l_inf, u_inf, None, k_dim)

    # brute-force linear scan for ground truth
    brute = None
    for k in range(k_dim + 1):
        if oracle(topk_weight(W[y], k), W, b, y, c, l_inf, u_inf, None).is_weak_caxp:
            brute = k
            break
    assert found == brute


def test_minimal_heuristic_k_full_set_always_validates():
    """k_max = total concept count must always validate (fixing everything
    reproduces c exactly), so the function should never return None there."""
    from ccbm.experiments import minimal_heuristic_k
    from ccbm.heuristics import topk_activation

    rng = np.random.default_rng(1)
    W = rng.normal(size=(3, 6))
    b = rng.normal(size=3)
    c = rng.normal(size=6)
    y = int(np.argmax(c @ W.T + b))
    k_dim = 6
    l_inf, u_inf = np.full(k_dim, -np.inf), np.full(k_dim, np.inf)

    found = minimal_heuristic_k(lambda k: topk_activation(c, k), W, b, y, c, l_inf, u_inf, None, k_dim)
    assert found is not None
    assert 0 <= found <= k_dim


def test_grow_shrink_best_seed_never_exceeds_any_single_seed():
    from ccbm.experiments import grow_shrink_best_seed
    from ccbm.oracle import grow_shrink

    rng = np.random.default_rng(2)
    W = rng.normal(size=(4, 8))
    b = rng.normal(size=4)
    c = rng.normal(size=8)
    y = int(np.argmax(c @ W.T + b))
    k_dim = 8
    l_inf, u_inf = np.full(k_dim, -np.inf), np.full(k_dim, np.inf)

    best_size, best_name = grow_shrink_best_seed(W, b, y, c, groups=None)
    weight_order = list(np.argsort(-np.abs(W[y])))
    weight_size = len(grow_shrink(W, b, y, c, l_inf, u_inf, groups=None, order=weight_order))
    assert best_size <= weight_size
    assert best_name in {"index", "weight", "activation", "product"}
