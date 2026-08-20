"""Prop 2 (closed-form minimum-support universal CAXp), plus the per-rival
half-space coefficients shared with ccbm.oracle.

W is (m, k), b is (m,), y is the predicted class index.
"""

from __future__ import annotations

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
