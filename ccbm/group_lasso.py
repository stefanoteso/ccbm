"""Group-lasso-penalized multinomial logistic regression, solved with FISTA.

No mainstream Python library (sklearn, skglm, groupyr, group-lasso) supports
a *multinomial* (>2 class) softmax loss with a group-L2 penalty -- they only
support binary logistic loss with group penalties (see the code review
discussion this module resolves). This implements it directly.

Problem:
    minimize_{W,b}  (1/n) sum_i CE(softmax(C_i @ W.T + b), y_i)
                     + lam * sum_j || W[:, j] ||_2

W has shape (m, k) (m classes, k concepts), b has shape (m,). The penalty
groups each concept's weight *across all classes* (column j of W) into one
group -- NOT the one-hot categorical concept-groups used elsewhere in ccbm
(ccbm.oracle's simplex groups). Driving a whole column to exactly zero means
no class uses that concept at all: this is the "global" sparsity lever the
paper's empirical Q2 results say is needed to shrink the universal
certificate, as opposed to per-class (row-wise) L1, which only zeros
class-concept pairs independently.

Solver: FISTA (Beck & Teboulle 2009), a proximal gradient method with
Nesterov-style momentum. The loss's smooth part (multinomial cross-entropy)
has a known Lipschitz-continuous gradient; the non-smooth part (the group
penalty) has a closed-form proximal operator (block soft-thresholding), so
no generic solver/LP/QP is needed -- consistent with the rest of ccbm's
"closed-form where possible" approach.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    expZ = np.exp(Z)
    return expZ / expZ.sum(axis=1, keepdims=True)


def multinomial_loss_and_grad(
    W: np.ndarray, b: np.ndarray, C: np.ndarray, Y_onehot: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Mean multinomial cross-entropy loss and its gradient w.r.t. (W, b).

    C: (n, k), Y_onehot: (n, m), W: (m, k), b: (m,).
    Returns (loss, grad_W (m,k), grad_b (m,)).
    """
    n = C.shape[0]
    Z = C @ W.T + b  # (n, m)
    P = _softmax(Z)
    # mean cross-entropy = -(1/n) sum_i log P[i, y_i]
    loss = float(-np.sum(Y_onehot * np.log(np.clip(P, 1e-12, 1.0))) / n)
    residual = (P - Y_onehot) / n  # (n, m), dL/dZ
    grad_W = residual.T @ C  # (m, k)
    grad_b = residual.sum(axis=0)  # (m,)
    return loss, grad_W, grad_b


def _group_soft_threshold(W: np.ndarray, thresh: float) -> np.ndarray:
    """Proximal operator of thresh * sum_j ||W[:, j]||_2: block soft-
    thresholding, applied independently to each column."""
    col_norms = np.linalg.norm(W, axis=0)  # (k,)
    scale = np.maximum(0.0, 1.0 - thresh / np.maximum(col_norms, 1e-12))
    return W * scale  # broadcasts (m,k) * (k,)


@dataclass
class GroupLassoResult:
    W: np.ndarray
    b: np.ndarray
    n_iter: int
    objective_history: list[float]
    converged: bool


def fit_group_lasso_multinomial(
    C: np.ndarray,
    y: np.ndarray,
    lam: float,
    max_iter: int = 500,
    tol: float = 1e-7,
    W_init: np.ndarray | None = None,
    b_init: np.ndarray | None = None,
) -> GroupLassoResult:
    """Fit W (m, k), b (m,) minimizing multinomial CE + lam * group-L2(W).

    Step size is a fixed 1/L, with L an analytic Lipschitz bound on the
    multinomial loss's gradient: the per-sample logit Hessian
    diag(p) - p p^T is PSD with eigenvalues in [0, 1) (it's the covariance
    of a one-hot categorical draw), so the Hessian of the mean loss w.r.t.
    vec(W, b) is bounded in operator norm by (1/n) * sigma_max([C, 1])^2 --
    computed on C augmented with a constant column of ones, since b is also
    updated by a gradient step every iteration and its "feature" (the ones
    column) must be included in the bound, not just C's. This bound can be
    loose (no problem-specific tightening), but it is always a valid upper
    bound, so plain (non-backtracking) FISTA with step = 1/L is guaranteed
    to converge.
    """
    n, k = C.shape
    m = int(y.max()) + 1
    Y_onehot = np.zeros((n, m))
    Y_onehot[np.arange(n), y] = 1.0

    C_aug = np.hstack([C, np.ones((n, 1))])
    L = float(np.linalg.eigvalsh(C_aug.T @ C_aug)[-1]) / n
    L = max(L, 1e-12)
    step = 1.0 / L

    W = np.zeros((m, k)) if W_init is None else W_init.copy()
    b = np.zeros(m) if b_init is None else b_init.copy()
    W_prev = W.copy()
    V_W, V_b = W.copy(), b.copy()
    t = 1.0

    history = []
    converged = False
    for it in range(1, max_iter + 1):
        loss, grad_W, grad_b = multinomial_loss_and_grad(V_W, V_b, C, Y_onehot)
        penalty = lam * float(np.linalg.norm(V_W, axis=0).sum())
        history.append(loss + penalty)

        W_new = _group_soft_threshold(V_W - step * grad_W, step * lam)
        b_new = V_b - step * grad_b  # b is unpenalized: plain gradient step

        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        momentum = (t - 1.0) / t_new
        V_W = W_new + momentum * (W_new - W_prev)
        V_b = b_new + momentum * (b_new - b)

        if np.max(np.abs(W_new - W_prev)) < tol and np.max(np.abs(b_new - b)) < tol:
            W_prev, W, b, t = W_new, W_new, b_new, t_new
            converged = True
            break

        W_prev, W, b, t = W_new, W_new, b_new, t_new

    return GroupLassoResult(
        W=W, b=b, n_iter=it, objective_history=history, converged=converged
    )


def fit_group_lasso_layer(
    C_train: np.ndarray,
    y_train: np.ndarray,
    lam: float,
    max_iter: int = 500,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """ccbm.model.fit_inference_layer-compatible entry point.

    Warns (loudly, since a non-converged fit silently under-sparsifies and
    can invert the conclusion of a global-vs-per-class sparsity comparison)
    if the solver hit max_iter without reaching its convergence tolerance.
    """
    result = fit_group_lasso_multinomial(C_train, y_train, lam, max_iter=max_iter)
    if not result.converged:
        msg = (
            f"fit_group_lasso_layer(lam={lam}): did NOT converge in {max_iter} iterations "
            f"(objective history tail: {result.objective_history[-5:]}); "
            f"the reported support size may be an overestimate (under-sparsified). "
            f"Increase max_iter."
        )
        if verbose:
            print(f"WARNING: {msg}")
        import warnings

        warnings.warn(msg, stacklevel=2)
    return result.W, result.b
