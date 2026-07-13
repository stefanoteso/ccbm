"""Closed-form post-hoc certification for linear CBM inference layers.

Implements Proposition 2 (closed-form minimum-support universal CAXp) from
the paper, plus the per-rival half-space coefficients (rival_diffs) shared
with ccbm.oracle.

Notation follows the paper: W has shape (m, k) (one weight row per class),
b has shape (m,), and y is the index of the predicted class
(y = argmax_y' W[y'] . c + b[y']).
"""

from __future__ import annotations

import numpy as np


def rival_diffs(W: np.ndarray, b: np.ndarray, y: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-rival-class half-space coefficients (w_y - w_y', b_y - b_y').

    Returns (A, b0) with A of shape (m-1, k) and b0 of shape (m-1,), one row
    per rival class y' != y, in class-index order. The predicate
    "y stays predicted" is A @ c' + b0 >= 0 (elementwise, all rows).
    """
    m = W.shape[0]
    rivals = [yp for yp in range(m) if yp != y]
    A = W[y] - W[rivals]
    b0 = b[y] - b[rivals]
    return A, b0


def min_universal_caxp(W: np.ndarray, b: np.ndarray, y: int) -> set[int]:
    """Closed-form minimum-support universal CAXp (Prop 2's necessary condition).

    Union, over rival classes y', of the concepts with nonzero
    (w_y - w_y')_i -- equivalently the "footprint" of the decision boundary.
    This is the smallest E that can possibly satisfy Proposition 2 exactly
    (it doesn't check minimality beyond that necessary condition, but for the
    union-of-supports set the condition is also sufficient by construction).
    E is a universal CAXp iff it is a superset of this set.

    NOTE: this is group-UNAWARE. It computes the universal CAXp against an
    adversary that can move every free concept independently, ignoring
    one-hot simplex constraints. It is therefore not directly size-comparable
    to a group-aware natural CAXp (e.g. from ccbm.oracle.grow_shrink with
    groups=...); for a group-aware universal endpoint, use grow_shrink with
    an unbounded box (l=-inf, u=+inf) and the same groups instead.
    """
    A, _ = rival_diffs(W, b, y)
    nonzero_cols = np.any(A != 0, axis=0)
    return set(np.nonzero(nonzero_cols)[0].tolist())
