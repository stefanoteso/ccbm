"""Tests for ccbm.experiments's Support/Footprint anchor search and the
k*/grow_shrink helpers (minimal_heuristic_k, minimal_k_star, grow_shrink_best_seed)."""

import numpy as np


def test_find_sparsity_anchors_picks_distinct_targets():
    from ccbm.experiments import find_sparsity_anchors

    # synthetic monotone degradation: param in [0,1] denser->sparser
    curve = {0.0: (1.00, 10.0), 0.2: (0.99, 8.0), 0.4: (0.95, 6.0),
             0.6: (0.90, 4.0), 0.8: (0.60, 2.0), 1.0: (0.10, 1.0)}

    anchors = find_sparsity_anchors(lambda p: curve[p], list(curve), dense_f1=1.0)
    supports = [supp for _, _, supp in anchors]
    assert supports == sorted(supports, reverse=True)  # densest -> sparsest
    assert len(set(supports)) == len(supports)  # no duplicate-support rows


def test_find_sparsity_anchors_handles_flat_then_cliff():
    """When F1 is flat until a sharp collapse (no scanned point near some
    target), the anchor search must not silently return a point deep inside
    the collapsed region for a target that was never actually reached."""
    from ccbm.experiments import find_sparsity_anchors

    curve = {0.0: (0.93, 20.0), 0.3: (0.93, 15.0), 0.6: (0.90, 6.0), 1.0: (0.05, 1.0)}
    anchors = find_sparsity_anchors(lambda p: curve[p], list(curve), dense_f1=0.93,
                                     targets=(0.99, 0.95, 0.90))
    # the "last pre-collapse" point (support=6.0, f1=0.90) must be present
    assert any(abs(supp - 6.0) < 1e-9 for _, _, supp in anchors)
    # the fully-collapsed point (support=1.0) must not be chosen for any of the 3 targets
    assert not any(abs(supp - 1.0) < 1e-9 for _, _, supp in anchors)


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
