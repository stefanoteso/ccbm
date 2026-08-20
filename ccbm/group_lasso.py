"""Sparse multinomial logistic regression (lasso / group lasso / elastic net),
all on one FISTA engine -- only the prox differs.

    minimize_{W,b}  (1/n) sum_i CE(softmax(C_i @ W.T + b), y_i) + lam * pen(W)

W is (m, k): m classes, k concepts. A group here is one concept's weight
column ACROSS ALL classes -- not ccbm.oracle's one-hot simplex groups, which
this module never reads. Zeroing a column means no class uses that concept.

Written by hand because no mainstream library does multinomial softmax with a
group-L2 penalty (they only do binary logistic).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.sparse.linalg import ArpackError, svds

# Above this many columns, get the Lipschitz bound from a single Lanczos pass
# rather than a full eigendecomposition -- see _spectral_norm_sq. Below it the
# dense path is already sub-second and Lanczos' setup overhead isn't worth it.
_LANCZOS_MIN_COLS = 1024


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
    """Prox of thresh * sum_j ||W[:, j]||_2: block soft-threshold per column."""
    col_norms = np.linalg.norm(W, axis=0)  # (k,)
    scale = np.maximum(0.0, 1.0 - thresh / np.maximum(col_norms, 1e-12))
    return W * scale  # broadcasts (m,k) * (k,)


def _l1_soft_threshold(W: np.ndarray, thresh: float) -> np.ndarray:
    """Prox of thresh * ||W||_1: entrywise soft-thresholding."""
    return np.sign(W) * np.maximum(np.abs(W) - thresh, 0.0)


def _elastic_net_soft_threshold(W: np.ndarray, thresh: float, alpha: float) -> np.ndarray:
    """Prox of thresh * (alpha*||W||_1 + (1-alpha)/2*||W||_2^2): soft-threshold
    at alpha*thresh, then a uniform ridge shrink.

    Same objective as madrylab's glm_saga (vendored by LF-CBM/VLG-CBM), so
    lambdas are comparable to theirs. PCBM scales differently -- its lambdas
    are not.
    """
    shrunk = np.sign(W) * np.maximum(np.abs(W) - alpha * thresh, 0.0)
    return shrunk / (1.0 + (1.0 - alpha) * thresh)


def _spectral_norm_sq(A: np.ndarray) -> float:
    """Largest squared singular value of A (== top eigenvalue of A.T @ A).

    Lanczos on big matrices, dense eigendecomposition on small ones. `v0` is
    pinned, NOT random: L sets FISTA's step size, so a random start would
    make every cached fit irreproducible.
    """
    if A.shape[1] < _LANCZOS_MIN_COLS or min(A.shape) < 2:
        return float(np.linalg.eigvalsh(A.T @ A)[-1])
    try:
        s = svds(A, k=1, return_singular_vectors=False, v0=np.ones(min(A.shape)))
        return float(s[0] ** 2)
    except ArpackError:
        return float(np.linalg.eigvalsh(A.T @ A)[-1])


@dataclass
class GroupLassoResult:
    W: np.ndarray
    b: np.ndarray
    n_iter: int
    objective_history: list[float]
    converged: bool


def _fista_multinomial(
    C: np.ndarray,
    y: np.ndarray,
    lam: float,
    prox: Callable[[np.ndarray, float], np.ndarray],
    penalty_value: Callable[[np.ndarray], float],
    max_iter: int,
    tol: float,
    W_init: np.ndarray | None,
    b_init: np.ndarray | None,
) -> GroupLassoResult:
    """FISTA for multinomial CE + lam * penalty(W). `penalty_value` only feeds
    the reported objective history, not the update.

    Step is a fixed 1/L with L = sigma_max([C, 1])^2 / n, a valid upper bound
    on the loss's Lipschitz constant (hence no backtracking needed). C is
    augmented with a ones column because b takes a gradient step too.
    """
    n, k = C.shape
    m = int(y.max()) + 1
    Y_onehot = np.zeros((n, m))
    Y_onehot[np.arange(n), y] = 1.0

    C_aug = np.hstack([C, np.ones((n, 1))])
    L = _spectral_norm_sq(C_aug) / n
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
        history.append(loss + lam * penalty_value(V_W))

        W_new = prox(V_W - step * grad_W, step * lam)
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


def fit_group_lasso_multinomial(
    C: np.ndarray,
    y: np.ndarray,
    lam: float,
    max_iter: int = 500,
    tol: float = 1e-7,
    W_init: np.ndarray | None = None,
    b_init: np.ndarray | None = None,
) -> GroupLassoResult:
    """CE + lam * sum_j ||W[:, j]||_2 (one group per concept)."""
    return _fista_multinomial(
        C, y, lam,
        prox=_group_soft_threshold,
        penalty_value=lambda W: float(np.linalg.norm(W, axis=0).sum()),
        max_iter=max_iter, tol=tol, W_init=W_init, b_init=b_init,
    )


def fit_lasso_multinomial(
    C: np.ndarray,
    y: np.ndarray,
    lam: float,
    max_iter: int = 500,
    tol: float = 1e-7,
    W_init: np.ndarray | None = None,
    b_init: np.ndarray | None = None,
) -> GroupLassoResult:
    """CE + lam * ||W||_1 (entrywise)."""
    return _fista_multinomial(
        C, y, lam,
        prox=_l1_soft_threshold,
        penalty_value=lambda W: float(np.abs(W).sum()),
        max_iter=max_iter, tol=tol, W_init=W_init, b_init=b_init,
    )


def fit_elastic_net_multinomial(
    C: np.ndarray,
    y: np.ndarray,
    lam: float,
    alpha: float = 0.99,
    max_iter: int = 500,
    tol: float = 1e-7,
    W_init: np.ndarray | None = None,
    b_init: np.ndarray | None = None,
) -> GroupLassoResult:
    """CE + lam * (alpha*||W||_1 + (1-alpha)/2*||W||_2^2), the VLM-CBM
    penalty (LF-CBM/VLG-CBM/PCBM). alpha=1 degenerates to plain lasso."""
    pen = lambda W: float(alpha * np.abs(W).sum() + 0.5 * (1.0 - alpha) * (W**2).sum())
    return _fista_multinomial(
        C, y, lam,
        prox=lambda W, t: _elastic_net_soft_threshold(W, t, alpha),
        penalty_value=pen,
        max_iter=max_iter, tol=tol, W_init=W_init, b_init=b_init,
    )


def _warn_if_not_converged(
    name: str, lam: float, max_iter: int, result: GroupLassoResult, verbose: bool
) -> None:
    if result.converged:
        return
    msg = (
        f"{name}(lam={lam}): did NOT converge in {max_iter} iterations "
        f"(objective history tail: {result.objective_history[-5:]}); "
        f"the reported support size may be an overestimate (under-sparsified). "
        f"Increase max_iter."
    )
    if verbose:
        print(f"WARNING: {msg}")
    warnings.warn(msg, stacklevel=3)


def _fit_layer(
    fit_fn: Callable[..., GroupLassoResult],
    name: str,
    C_train: np.ndarray,
    y_train: np.ndarray,
    lam: float,
    max_iter: int,
    verbose: bool,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """fit_inference_layer-compatible entry point: fit, then warn if the
    solver hit max_iter (a non-converged fit under-sparsifies silently)."""
    result = fit_fn(C_train, y_train, lam, max_iter=max_iter, **kwargs)
    _warn_if_not_converged(name, lam, max_iter, result, verbose)
    return result.W, result.b


def fit_group_lasso_layer(
    C_train: np.ndarray,
    y_train: np.ndarray,
    lam: float,
    max_iter: int = 500,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    return _fit_layer(fit_group_lasso_multinomial, "fit_group_lasso_layer",
                       C_train, y_train, lam, max_iter, verbose)


def fit_lasso_layer(
    C_train: np.ndarray,
    y_train: np.ndarray,
    lam: float,
    max_iter: int = 500,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    return _fit_layer(fit_lasso_multinomial, "fit_lasso_layer",
                       C_train, y_train, lam, max_iter, verbose)


def fit_elastic_net_layer(
    C_train: np.ndarray,
    y_train: np.ndarray,
    lam: float,
    alpha: float = 0.99,
    max_iter: int = 500,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """The ridge term makes this converge in far fewer iterations than the
    pure-L1 path at comparable sparsity."""
    return _fit_layer(fit_elastic_net_multinomial, f"fit_elastic_net_layer(alpha={alpha})",
                       C_train, y_train, lam, max_iter, verbose, alpha=alpha)
