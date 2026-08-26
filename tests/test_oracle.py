import itertools

import numpy as np
import pytest

from ccbm.certify import min_universal_caxp
from ccbm.oracle import (
    _min_affine_over_bounded_simplex,
    grow_shrink,
    oracle,
    oracle_calls,
    reset_oracle_calls,
    shrink,
)


def _brute_force_box_contrib(A_row, l, u, free_indices):
    """Brute-force min, over just `free_indices`, of sum A_row[i] * c'_i,
    by vertex enumeration (valid since the optimum of a linear functional
    over a box is attained at a vertex). Contribution from other indices is
    NOT included -- callers add fixed/group contributions separately."""
    if not free_indices:
        return 0.0
    best = None
    for bits in itertools.product([0, 1], repeat=len(free_indices)):
        val = sum(A_row[idx] * (u[idx] if bit else l[idx]) for idx, bit in zip(free_indices, bits))
        best = val if best is None else min(best, val)
    return best


def test_oracle_box_matches_brute_force():
    rng = np.random.default_rng(1)
    m, k = 3, 4
    W = rng.normal(size=(m, k))
    b = rng.normal(size=m)
    c = rng.uniform(-1, 1, size=k)
    y = int(np.argmax(W @ c + b))
    l = np.full(k, -1.0)
    u = np.full(k, 1.0)

    for E in [set(), {0}, {0, 1}, {1, 2, 3}, set(range(k))]:
        res = oracle(E, W, b, y, c, l, u)
        free = [i for i in range(k) if i not in E]
        rivals = [yp for yp in range(m) if yp != y]
        worst = None
        for yp in rivals:
            A_row = W[y] - W[yp]
            b0_row = b[y] - b[yp]
            fixed = sum(A_row[i] * c[i] for i in E)
            free_min = _brute_force_box_contrib(A_row, l, u, free)
            margin = fixed + free_min + b0_row
            worst = margin if worst is None else min(worst, margin)
        assert res.worst_margin == pytest.approx(worst)
        assert res.is_weak_caxp == (worst >= 0)


def test_oracle_full_set_always_weak_caxp():
    rng = np.random.default_rng(2)
    m, k = 4, 5
    W = rng.normal(size=(m, k))
    b = rng.normal(size=m)
    c = rng.normal(size=k)
    y = int(np.argmax(W @ c + b))
    l = np.full(k, -np.inf)
    u = np.full(k, np.inf)
    res = oracle(set(range(k)), W, b, y, c, l, u)
    assert res.is_weak_caxp


def test_oracle_universal_matches_min_support():
    rng = np.random.default_rng(3)
    m, k = 3, 6
    W = rng.normal(size=(m, k))
    # zero out one concept's weight across all classes so it's irrelevant.
    W[:, -1] = 0.0
    b = rng.normal(size=m)
    c = rng.normal(size=k)
    y = int(np.argmax(W @ c + b))
    l = np.full(k, -np.inf)
    u = np.full(k, np.inf)

    E = grow_shrink(W, b, y, c, l, u)
    assert E == frozenset(min_universal_caxp(W, b, y))


def test_grow_shrink_is_subset_minimal():
    rng = np.random.default_rng(4)
    m, k = 5, 8
    W = rng.normal(size=(m, k))
    b = rng.normal(size=m)
    c = rng.normal(size=k)
    y = int(np.argmax(W @ c + b))
    l = c - 0.5
    u = c + 0.5

    E = grow_shrink(W, b, y, c, l, u)
    assert oracle(E, W, b, y, c, l, u).is_weak_caxp
    for i in E:
        assert not oracle(E - {i}, W, b, y, c, l, u).is_weak_caxp


def _brute_force_simplex_contrib(a, remaining):
    """Vertices of the simplex {x >= 0, sum x = r} are the r * e_i, so the
    min of a linear functional over it is attained by putting all the mass
    on the cheapest coordinate."""
    if a.size == 0:
        return 0.0
    return float(remaining * np.min(a))


def test_bounded_simplex_spreads_budget_across_multiple_coordinates():
    """Forces the greedy to spread budget across multiple coordinates (too
    small a per-coordinate capacity for one), unlike the pure-vertex case in
    test_oracle_group_matches_brute_force_simplex. Checked against a
    brute-force grid search."""
    a = np.array([1.0, 2.0, 3.0])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([0.3, 0.3, 0.3])
    total = 0.7

    got = _min_affine_over_bounded_simplex(a, lo, hi, total)

    best = None
    n_steps = 300
    for i in range(n_steps + 1):
        x0 = lo[0] + (hi[0] - lo[0]) * i / n_steps
        for j in range(n_steps + 1):
            x1 = lo[1] + (hi[1] - lo[1]) * j / n_steps
            x2 = total - x0 - x1
            if lo[2] - 1e-9 <= x2 <= hi[2] + 1e-9:
                val = a[0] * x0 + a[1] * x1 + a[2] * x2
                best = val if best is None else min(best, val)
    assert got == pytest.approx(best, abs=1e-3)
    # sanity: the analytic optimum (cheapest coordinates saturated first).
    assert got == pytest.approx(1.0 * 0.3 + 2.0 * 0.3 + 3.0 * 0.1)


def test_grow_shrink_partial_order_does_not_crash():
    """Regression: `order` used to raise RuntimeError if the subset alone
    never reached a weak CAXp, even though it's an initializer, not a
    mandate to only try those concepts."""
    rng = np.random.default_rng(6)
    m, k = 4, 10
    W = rng.normal(size=(m, k))
    b = rng.normal(size=m)
    c = rng.normal(size=k)
    y = int(np.argmax(W @ c + b))
    l, u = c - 0.1, c + 0.1  # tight box: a small heuristic subset likely won't suffice alone

    E = grow_shrink(W, b, y, c, l, u, order=[0, 1])  # a deliberately tiny/insufficient initializer
    assert oracle(set(E), W, b, y, c, l, u).is_weak_caxp


def test_oracle_group_matches_brute_force_simplex():
    rng = np.random.default_rng(5)
    m, k = 3, 5
    W = rng.normal(size=(m, k))
    b = rng.normal(size=m)
    # concepts 1,2,3 form a one-hot group; concepts 0 and 4 are ungrouped
    # box variables (finite bounds, so both box and group logic are
    # exercised together).
    c = np.zeros(k)
    active = rng.integers(1, 4)
    c[active] = 1.0
    y = int(np.argmax(W @ c + b))
    l = np.full(k, -2.0)
    u = np.full(k, 2.0)
    groups = [np.array([1, 2, 3])]

    for E in [set(), {0}, {active}, {0, active}]:
        res = oracle(E, W, b, y, c, l, u, groups=groups)
        rivals = [yp for yp in range(m) if yp != y]
        worst = None
        for yp in rivals:
            A_row = W[y] - W[yp]
            b0_row = b[y] - b[yp]
            fixed = sum(A_row[i] * c[i] for i in E)

            free_ungrouped = [i for i in (0, 4) if i not in E]
            box_min = _brute_force_box_contrib(A_row, l, u, free_ungrouped)

            group_free = [i for i in (1, 2, 3) if i not in E]
            if group_free:
                fixed_group = [i for i in (1, 2, 3) if i in E]
                remaining = 1.0 - sum(c[i] for i in fixed_group)
                # bounds intersected with [0,1] as in the oracle, but
                # remaining <= 1 here so the box bound [-2,2]/[0,2] never
                # binds -- the pure-simplex vertex formula applies.
                group_min = _brute_force_simplex_contrib(A_row[group_free], remaining)
            else:
                group_min = 0.0

            margin = fixed + box_min + group_min + b0_row
            worst = margin if worst is None else min(worst, margin)
        assert res.worst_margin == pytest.approx(worst, rel=1e-6, abs=1e-6)
        assert res.is_weak_caxp == (worst >= 0)


def _grow_shrink_linear_reference(W, b, y, c, l, u, groups=None, order=None):
    """The pre-binary-search grow phase, verbatim, as a reference oracle for
    test_grow_shrink_binary_grow_matches_the_linear_scan below."""
    k = c.shape[0]
    if order is None:
        idx_order = list(range(k))
    else:
        seen = set(order)
        idx_order = list(order) + [i for i in range(k) if i not in seen]

    E = set()
    if not oracle(E, W, b, y, c, l, u, groups).is_weak_caxp:
        for i in idx_order:
            E.add(i)
            if oracle(E, W, b, y, c, l, u, groups).is_weak_caxp:
                break
        else:
            raise RuntimeError("no weak CAXp")
    for i in sorted(E):
        candidate = E - {i}
        if oracle(candidate, W, b, y, c, l, u, groups).is_weak_caxp:
            E = candidate
    return frozenset(E)


def test_grow_shrink_binary_grow_matches_the_linear_scan():
    """Binary search and linear scan must find the same prefix (validity is
    monotone under superset) and hence the identical CAXp after shrink. An
    off-by-one here would silently return a wrong explanation."""
    rng = np.random.default_rng(0)
    for trial in range(25):
        k, m = int(rng.integers(3, 12)), int(rng.integers(2, 5))
        W = rng.normal(0, 1, (m, k))
        b = rng.normal(0, 0.5, m)
        c = rng.uniform(0, 1, k)
        l, u = np.zeros(k), np.ones(k)
        y = int(np.argmax(W @ c + b))
        orders = [None, list(rng.permutation(k)), list(rng.permutation(k))[: k // 2]]
        for order in orders:
            got = grow_shrink(W, b, y, c, l, u, order=order)
            want = _grow_shrink_linear_reference(W, b, y, c, l, u, order=order)
            assert got == want, f"trial {trial}, order={order}: {sorted(got)} != {sorted(want)}"


def test_grow_shrink_binary_grow_matches_the_linear_scan_with_groups():
    """Same equivalence, with simplex groups active -- the group clamp changes
    the oracle's feasible region, so monotonicity has to hold there too."""
    rng = np.random.default_rng(1)
    groups = [np.array([0, 1, 2]), np.array([3, 4])]
    k = 7
    for _ in range(20):
        m = int(rng.integers(2, 5))
        W = rng.normal(0, 1, (m, k))
        b = rng.normal(0, 0.5, m)
        c = np.zeros(k)
        for g in groups:
            p = rng.dirichlet(np.ones(len(g)))
            c[g] = p
        c[5], c[6] = rng.uniform(0, 1, 2)
        l, u = np.zeros(k), np.ones(k)
        y = int(np.argmax(W @ c + b))
        got = grow_shrink(W, b, y, c, l, u, groups=groups)
        want = _grow_shrink_linear_reference(W, b, y, c, l, u, groups=groups)
        assert got == want, f"{sorted(got)} != {sorted(want)}"


def test_shrink_from_full_set_is_subset_minimal_and_no_larger():
    """algo_compare.py's "original" grow-shrink: start from every concept and
    remove what is unnecessary. Must land on a genuine CAXp -- weak, and
    subset-minimal by brute-force check over every single removal -- and never
    need more concepts than the full set it started from."""
    rng = np.random.default_rng(7)
    m, k = 5, 8
    W = rng.normal(size=(m, k))
    b = rng.normal(size=m)
    l, u = np.zeros(k), np.ones(k)

    for _ in range(20):
        c = rng.uniform(0, 1, size=k)
        y = int(np.argmax(W @ c + b))
        E = shrink(range(k), W, b, y, c, l, u)
        assert oracle(E, W, b, y, c, l, u).is_weak_caxp
        assert len(E) <= k
        for i in E:
            assert not oracle(E - {i}, W, b, y, c, l, u).is_weak_caxp


def test_oracle_call_counter_tracks_calls():
    """algo_compare.py reports oracle calls as the machine-independent cost
    measure, so the counter must count every call and reset cleanly."""
    rng = np.random.default_rng(8)
    m, k = 3, 4
    W, b = rng.normal(size=(m, k)), rng.normal(size=m)
    c = rng.uniform(0, 1, size=k)
    y = int(np.argmax(W @ c + b))
    l, u = np.zeros(k), np.ones(k)

    reset_oracle_calls()
    assert oracle_calls() == 0
    for E in (set(), {0}, {0, 1}):
        oracle(E, W, b, y, c, l, u)
    assert oracle_calls() == 3
    reset_oracle_calls()
    assert oracle_calls() == 0
