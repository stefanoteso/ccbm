"""Closed-form oracle for weak-CAXp feasibility, and the grow-shrink CAXp
algorithm built on top of it.

The oracle decides, for a candidate explanation E and a certificate given by
a per-concept box [l, u] (possibly +-inf, i.e. universal) plus optional
disjoint one-hot concept groups, whether a counterfactual c' exists that
keeps c'_E = c_E, satisfies the certificate, and flips the hard-class
prediction. Because the certificate's free-concept region is always either a
box or a box-bounded simplex (per group), the per-rival-class feasibility
check reduces to a separable min/max of a linear functional -- solved in
closed form (no LP solver needed), following an approach cross-checked
against LP/brute-force in tests/test_oracle.py.

The box (l, u) is passed in explicitly rather than baked into the model, so
callers are free to choose whatever box the experiment calls for (e.g. the
[0,1] box used throughout for the universal certificate).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ccbm.certify import rival_diffs


@dataclass(frozen=True)
class OracleResult:
    is_weak_caxp: bool
    worst_margin: float
    violating_class: int | None


def _min_affine_over_box(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Row-wise min of a @ x over box [lo, hi], for each row of `a`.

    a: (n_rows, n_vars); lo, hi: (n_vars,). Returns (n_rows,).

    Coefficients that are exactly zero contribute zero regardless of the
    bound value, even when the bound is +-inf (0 * inf would otherwise be
    nan under plain elementwise multiplication).
    """
    pos = a >= 0
    bound = np.where(pos, lo, hi)
    safe_a = np.where(a == 0, 0.0, a)
    safe_bound = np.where(a == 0, 0.0, bound)
    return (safe_a * safe_bound).sum(axis=1)


def _min_affine_over_bounded_simplex(
    a: np.ndarray, lo: np.ndarray, hi: np.ndarray, total: float
) -> float:
    """Minimize a . x s.t. sum(x) = total, lo_i <= x_i <= hi_i (single row `a`).

    Closed-form greedy solution to this bounded-transportation LP: start at
    the lower bounds, then push the remaining budget onto the
    smallest-coefficient coordinates first (each up to its own upper bound).
    """
    base = float(np.dot(a, lo))
    remaining = total - float(lo.sum())
    capacity = hi - lo
    # 1e-9 is tighter than float32 summation noise (concept probabilities
    # from a real, float32-backed probe can be off from an exact simplex sum
    # by ~1e-8, e.g. 2**-26) -- observed in practice as a false "infeasible"
    # ValueError on perfectly legitimate real-backbone data.
    tol = 1e-6
    if remaining < -tol or remaining > capacity.sum() + tol:
        raise ValueError(
            f"infeasible bounded-simplex: total={total} not reachable with "
            f"lo={lo.tolist()}, hi={hi.tolist()} (remaining={remaining}, capacity={capacity.sum()})"
        )
    remaining = min(max(remaining, 0.0), capacity.sum())
    if remaining == 0:
        return base
    order = np.argsort(a)  # ascending: cheapest coordinates first
    extra = 0.0
    budget = remaining
    for i in order:
        if budget <= 0:
            break
        take = min(capacity[i], budget)
        extra += a[i] * take
        budget -= take
    return base + extra


def oracle(
    E: set[int],
    W: np.ndarray,
    b: np.ndarray,
    y: int,
    c: np.ndarray,
    l: np.ndarray,
    u: np.ndarray,
    groups: list[np.ndarray] | None = None,
) -> OracleResult:
    """Oracle(E, PreCond, PostCond=hard-class): does a violating c' exist?

    PreCond is given by the box [l, u] intersected, on each group in
    `groups`, with the one-hot simplex sum_{i in group} c'_i = 1, c'_i >= 0.

    `c` must be representation-consistent with this: for every group, its
    values must already sum to 1 (as produced by e.g.
    ccbm.model.ConceptProbe.logits when the probe was fit with matching
    groups) -- a raw per-concept logit vector does not satisfy this and will
    be rejected, since fixed (observed) and free (counterfactual) group
    values must live in the same space for the simplex constraint to be
    meaningful.
    """
    k = c.shape[0]
    A, b0 = rival_diffs(W, b, y)  # (m-1, k), (m-1,)
    groups = groups or []

    grouped = np.zeros(k, dtype=bool)
    for g in groups:
        grouped[g] = True
        group_sum = float(c[g].sum())
        if abs(group_sum - 1.0) > 1e-3:
            raise ValueError(
                f"concept vector c is not representation-consistent with groups: "
                f"group {g.tolist()} sums to {group_sum}, expected 1 "
                f"(concepts must be probabilities summing to 1 within each one-hot group, not raw logits)"
            )

    E_idx = np.array(sorted(E), dtype=int)
    free_mask = np.ones(k, dtype=bool)
    if E_idx.size:
        free_mask[E_idx] = False

    fixed_contrib = A[:, E_idx] @ c[E_idx] if E_idx.size else np.zeros(A.shape[0])

    free_ungrouped = np.nonzero(free_mask & ~grouped)[0]
    box_contrib = (
        _min_affine_over_box(A[:, free_ungrouped], l[free_ungrouped], u[free_ungrouped])
        if free_ungrouped.size
        else np.zeros(A.shape[0])
    )

    group_contrib = np.zeros(A.shape[0])
    for g in groups:
        free_g = g[free_mask[g]]
        if free_g.size == 0:
            continue
        fixed_g = g[~free_mask[g]]
        remaining = 1.0 - float(c[fixed_g].sum()) if fixed_g.size else 1.0
        lo_g = np.maximum(0.0, l[free_g])
        hi_g = np.minimum(1.0, u[free_g])
        for row in range(A.shape[0]):
            group_contrib[row] += _min_affine_over_bounded_simplex(
                A[row, free_g], lo_g, hi_g, remaining
            )

    margins = fixed_contrib + box_contrib + group_contrib + b0  # (m-1,)
    worst = int(np.argmin(margins))
    worst_margin = float(margins[worst])
    if worst_margin < 0:
        rivals = [yp for yp in range(W.shape[0]) if yp != y]
        return OracleResult(
            is_weak_caxp=False, worst_margin=worst_margin, violating_class=rivals[worst]
        )
    return OracleResult(
        is_weak_caxp=True, worst_margin=worst_margin, violating_class=None
    )


def grow_shrink(
    W: np.ndarray,
    b: np.ndarray,
    y: int,
    c: np.ndarray,
    l: np.ndarray,
    u: np.ndarray,
    groups: list[np.ndarray] | None = None,
    order: list[int] | None = None,
) -> frozenset[int]:
    """Grow-shrink CAXp construction (paper Sec 5).

    `order` optionally supplies an initializer (e.g. a heuristic-selected
    subset) for the grow phase; concepts are otherwise tried in index order.
    `order` need not cover all k concepts -- any remaining ones are appended
    (in index order) so grow always has the full concept set available; the
    full set is always a weak CAXp (fixing every concept reproduces c
    exactly), so grow is guaranteed to terminate. The result is a
    subset-minimal weak CAXp (a CAXp) under the given certificate.

    The grow phase is a BINARY search, not a linear scan, and returns exactly
    the set the scan would have. Growing along `idx_order` only ever asks
    which is the shortest valid PREFIX of one fixed sequence, and those
    prefixes are nested, so validity is monotone non-decreasing in prefix
    length (fixing more concepts can only shrink the adversary's feasible
    region -- the same fact ccbm.experiments.minimal_heuristic_k already
    exploits for k*). Both find the minimal validating prefix length; the
    scan needs one oracle call per concept it adds, the binary search
    O(log k). This is what makes grow_shrink affordable on large concept
    banks: on the LaBo vocabulary (k=10000, with k* at ~95% of it) the scan
    spent ~9500 oracle calls per seed reaching a first valid set, roughly
    half of grow_shrink's total cost there.
    """
    k = c.shape[0]
    if order is None:
        idx_order = list(range(k))
    else:
        seen = set(order)
        idx_order = list(order) + [i for i in range(k) if i not in seen]

    E: set[int] = set()
    if not oracle(E, W, b, y, c, l, u, groups).is_weak_caxp:
        if not oracle(set(idx_order), W, b, y, c, l, u, groups).is_weak_caxp:
            raise RuntimeError(
                "grow phase exhausted all concepts without reaching a weak CAXp; "
                "check that y is truly argmax at c"
            )
        lo, hi = 1, len(idx_order)  # hi is known valid by the check above
        while lo < hi:
            mid = (lo + hi) // 2
            if oracle(set(idx_order[:mid]), W, b, y, c, l, u, groups).is_weak_caxp:
                hi = mid
            else:
                lo = mid + 1
        E = set(idx_order[:lo])

    for i in sorted(E):
        candidate = E - {i}
        if oracle(candidate, W, b, y, c, l, u, groups).is_weak_caxp:
            E = candidate

    return frozenset(E)
