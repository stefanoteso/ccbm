"""Closed-form oracle for weak-CAXp feasibility, plus grow-shrink on top.

Given a candidate explanation E and a certificate (per-concept box [l, u],
possibly infinite, intersected with a one-hot simplex on each group), decides
whether some c' matching c on E satisfies the certificate and flips the
prediction. The free region is a box or a box-bounded simplex, so each rival
class reduces to a separable min of a linear functional -- closed form, no LP
solver. Cross-checked against brute force in tests/test_oracle.py.

The box is passed in, not baked into the model, so callers pick the one their
experiment calls for.

Also holds Prop 2's closed-form minimum-support universal CAXp, which shares
the per-rival half-space coefficients with the oracle and is what the tests
check the oracle against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def rival_diffs(W: np.ndarray, b: np.ndarray, y: int) -> tuple[np.ndarray, np.ndarray]:
    """(A, b0), one row per rival y' != y in class order. "y stays predicted"
    is exactly A @ c' + b0 >= 0 elementwise."""
    m = W.shape[0]
    rivals = [yp for yp in range(m) if yp != y]
    A = W[y] - W[rivals]
    b0 = b[y] - b[rivals]
    return A, b0


def min_universal_caxp(W: np.ndarray, b: np.ndarray, y: int) -> set[int]:
    """Minimum-support universal CAXp: the union over rivals of concepts with
    nonzero (w_y - w_y')_i. E is a universal CAXp iff it is a superset.

    Group-UNAWARE -- assumes the adversary moves every concept independently,
    so it is not size-comparable to a group-aware grow_shrink result. For a
    group-aware universal endpoint use grow_shrink with an unbounded box.
    """
    A, _ = rival_diffs(W, b, y)
    nonzero_cols = np.any(A != 0, axis=0)
    return set(np.nonzero(nonzero_cols)[0].tolist())


@dataclass(frozen=True)
class OracleResult:
    is_weak_caxp: bool
    worst_margin: float
    violating_class: int | None


# Oracle calls since the last reset -- the implementation-independent cost
# measure algo_compare.py reports alongside wall-clock. Process-local, so
# each worker in a ProcessPoolExecutor counts only its own work.
_CALLS = 0


def reset_oracle_calls() -> None:
    global _CALLS
    _CALLS = 0


def oracle_calls() -> int:
    return _CALLS


def _min_affine_over_box(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Row-wise min of a @ x over box [lo, hi]. a: (rows, vars) -> (rows,).

    Zero coefficients contribute zero even against an infinite bound
    (0 * inf would be nan).
    """
    pos = a >= 0
    bound = np.where(pos, lo, hi)
    safe_a = np.where(a == 0, 0.0, a)
    safe_bound = np.where(a == 0, 0.0, bound)
    return (safe_a * safe_bound).sum(axis=1)


def _min_affine_over_bounded_simplex(
    a: np.ndarray, lo: np.ndarray, hi: np.ndarray, total: float
) -> float:
    """Minimize a . x s.t. sum(x) = total, lo <= x <= hi (single row `a`).

    Greedy: start at the lower bounds, then spend the remaining budget on the
    smallest coefficients first.
    """
    base = float(np.dot(a, lo))
    remaining = total - float(lo.sum())
    capacity = hi - lo
    # Loose enough to absorb float32 summation noise from a real probe --
    # a tighter tol raised false "infeasible" errors on legitimate data.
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
    """Does a c' exist that matches c on E, stays in the certificate, and
    flips the prediction?

    `c` must be representation-consistent with `groups`: each group's values
    must already sum to 1. Raw logits do not, and are rejected -- fixed and
    counterfactual group values have to live in the same space.
    """
    global _CALLS
    _CALLS += 1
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


def shrink(
    E,
    W: np.ndarray,
    b: np.ndarray,
    y: int,
    c: np.ndarray,
    l: np.ndarray,
    u: np.ndarray,
    groups: list[np.ndarray] | None = None,
) -> frozenset[int]:
    """Drop concepts from `E` one at a time, keeping it a weak CAXp. The
    result is subset-minimal: no single further removal is possible.

    Called on a grown prefix by grow_shrink, and on the full concept set by
    algo_compare.py's shrink-only baseline -- one implementation, so the two
    arms of that comparison differ only in where they start.
    """
    E = set(E)
    for i in sorted(E):
        candidate = E - {i}
        if oracle(candidate, W, b, y, c, l, u, groups).is_weak_caxp:
            E = candidate
    return frozenset(E)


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

    Grow binary-searches for the shortest valid prefix of `idx_order` rather
    than scanning it: prefixes are nested and validity is monotone under
    superset, so both find the same prefix, in O(log k) calls instead of one
    per concept added. Shrink is still O(|E|) and dominates.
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

    return shrink(E, W, b, y, c, l, u, groups)
