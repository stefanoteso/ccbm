"""Group-lasso- and Lasso-penalized multinomial logistic regression, both
solved with the same FISTA engine.

No mainstream Python library (sklearn, skglm, groupyr, group-lasso) supports
a *multinomial* (>2 class) softmax loss with a group-L2 penalty -- they only
support binary logistic loss with group penalties (see the code review
discussion this module resolves). This implements it directly, and reuses
the same solver for plain per-entry L1 (train.py's "l1"/Lasso configs)
instead of sklearn's SAGA: SAGA has no principled early-stopping check here
(see fit_inference_layer's historical note about it rarely converging
within max_iter on near-separable --backbone data) and its own verbose
per-epoch logging can print a `change: inf` when a strong penalty drives
every weight to exactly zero (the reported max_change/max_weight ratio is
then 0/0-adjacent) -- cosmetic, but this FISTA engine's tol-based
convergence check (shared with the group-lasso path below) doesn't have
that quirk.

Problem (group-lasso):
    minimize_{W,b}  (1/n) sum_i CE(softmax(C_i @ W.T + b), y_i)
                     + lam * sum_j || W[:, j] ||_2

Problem (lasso): same loss, penalty replaced with lam * sum_{j,c} |W[c, j]|
(plain entrywise L1).

W has shape (m, k) (m classes, k concepts), b has shape (m,). The group
penalty groups each concept's weight *across all classes* (column j of W)
into one group -- NOT the one-hot categorical concept-groups used elsewhere
in ccbm (ccbm.oracle's simplex groups). Driving a whole column to exactly
zero means no class uses that concept at all: this is the "global" sparsity
lever the paper's empirical Q2 results say is needed to shrink the universal
certificate, as opposed to per-class (row-wise) L1, which only zeros
class-concept pairs independently.

Solver: FISTA (Beck & Teboulle 2009), a proximal gradient method with
Nesterov-style momentum. The loss's smooth part (multinomial cross-entropy)
has a known Lipschitz-continuous gradient; the non-smooth part (either
penalty) has a closed-form proximal operator (block soft-thresholding for
group-L2, plain soft-thresholding for L1), so no generic solver/LP/QP is
needed -- consistent with the rest of ccbm's "closed-form where possible"
approach. Only the prox operator differs between the two penalties; the
loss/gradient/step-size/momentum loop below is shared.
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
    """Proximal operator of thresh * sum_j ||W[:, j]||_2: block soft-
    thresholding, applied independently to each column."""
    col_norms = np.linalg.norm(W, axis=0)  # (k,)
    scale = np.maximum(0.0, 1.0 - thresh / np.maximum(col_norms, 1e-12))
    return W * scale  # broadcasts (m,k) * (k,)


def _l1_soft_threshold(W: np.ndarray, thresh: float) -> np.ndarray:
    """Proximal operator of thresh * ||W||_1 (entrywise): plain scalar
    soft-thresholding per entry -- the per-class-L1 (Lasso) analogue of
    _group_soft_threshold's per-concept-column group-L2 threshold."""
    return np.sign(W) * np.maximum(np.abs(W) - thresh, 0.0)


def _elastic_net_soft_threshold(W: np.ndarray, thresh: float, alpha: float) -> np.ndarray:
    """Proximal operator of thresh * (alpha*||W||_1 + (1-alpha)/2*||W||_2^2):
    soft-thresholding at alpha*thresh followed by a uniform ridge shrinkage
    factor 1/(1 + (1-alpha)*thresh).

    Only the L1 part zeros entries, so the SUPPORT is governed by
    alpha*thresh; the ridge factor rescales the survivors. Footprint is
    nonetheless NOT a function of alpha*lam alone -- shrinking the survivors
    changes the cross-entropy gradient, so more entries stay nonzero at
    smaller alpha (empirically, on wbcatt at fixed alpha*lam=0.0198:
    footprint 9 at alpha=1.0 rising monotonically to 29 at alpha=0.1).
    (lam, alpha) is therefore identifiable from a footprint target plus one
    more criterion, not degenerate along alpha*lam = const.

    Matches the objective of madrylab's glm_saga (the solver LF-CBM/VLG-CBM
    both vendor: `l1 = lam*alpha*|W|_1; l2 = 0.5*lam*(1-alpha)*|W|_2^2`), so
    lambdas are directly comparable to the values reported there. NOTE that
    PCBM's paper states a different scaling -- lam/(n_concepts*n_classes) *
    (alpha*|w|_1 + (1-alpha)*|w|_2^2), with no 1/2 -- so PCBM lambdas are
    NOT comparable to these without converting.
    """
    shrunk = np.sign(W) * np.maximum(np.abs(W) - alpha * thresh, 0.0)
    return shrunk / (1.0 + (1.0 - alpha) * thresh)


def _spectral_norm_sq(A: np.ndarray) -> float:
    """Largest squared singular value of A, i.e. the largest eigenvalue of
    A.T @ A -- the only part of that spectrum _fista_multinomial's Lipschitz
    bound actually reads.

    Computing it as `eigvalsh(A.T @ A)[-1]` (as this did originally) throws
    away almost all of its own work: forming the Gram matrix is O(n*k^2) and
    the full eigendecomposition another O(k^3), to keep one number. A single
    Lanczos pass (scipy's svds with k=1) gets the same value without ever
    forming the Gram. On the LaBo vocabulary (n=5394, k=5711) that is ~20s ->
    ~4s per fit, agreeing with the dense result to a relative 7e-15 -- and
    it is paid once per fit, on every candidate of the anchor search and the
    lambda calibration grid alike.

    Two deliberate details:
      * `v0` is fixed rather than left to svds' default random start. The
        step size 1/L determines the whole FISTA trajectory, so a random
        start would make fits -- and therefore results/cdf_lambdas.json and
        every cached model -- irreproducible between runs.
      * Small matrices keep the dense path: Lanczos has no advantage there,
        and k=1 must stay below the matrix rank for svds to be well-posed.
    Falls back to the dense path if ARPACK fails to converge, so a hard
    Lanczos case degrades in speed rather than breaking the fit.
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
    """Shared FISTA loop for both penalties below: fit W (m, k), b (m,)
    minimizing multinomial CE + lam * penalty(W), where `prox` is the
    penalty's proximal operator and `penalty_value` its scalar value (used
    only for the reported objective history, not the update itself).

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
    to converge, for either penalty (the bound doesn't depend on which one
    is used, only on C).

    sigma_max itself comes from _spectral_norm_sq, which reads just the top
    of the spectrum instead of computing all of it.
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
    """Fit W (m, k), b (m,) minimizing multinomial CE + lam * group-L2(W)
    (each concept-column of W is one group) -- see module docstring."""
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
    """Fit W (m, k), b (m,) minimizing multinomial CE + lam * ||W||_1
    (plain per-class-per-concept L1, i.e.\\ train.py's "l1"/Lasso configs) --
    same FISTA engine as fit_group_lasso_multinomial, only the prox differs.
    Replaces sklearn's SAGA (see module docstring for why)."""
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
    """Fit W (m, k), b (m,) minimizing multinomial CE + lam * (alpha*||W||_1
    + (1-alpha)/2*||W||_2^2) -- the penalty actually used by the mainstream
    VLM-CBM line (LF-CBM, VLG-CBM, PCBM), none of which uses pure Lasso.
    alpha=0.99 is their common default; alpha=1.0 degenerates to
    fit_lasso_multinomial. Same FISTA engine, only the prox differs."""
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
    """ccbm.model.fit_inference_layer-compatible entry point shared by the
    three fit_*_layer wrappers below: fit, then warn (loudly, since a
    non-converged fit silently under-sparsifies and can invert the
    conclusion of a global-vs-per-class sparsity comparison) if the solver
    hit max_iter without reaching its convergence tolerance."""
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
    """Plain L1 (train.py's "l1" configs)."""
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
    """Note the ridge term makes the objective strongly convex, so this
    typically converges in FAR fewer iterations than the pure-L1 path at
    comparable sparsity (on wbcatt: alpha=0.99 hit max_iter=5000 without
    converging, alpha=0.5 converged in ~4.5k, alpha=0.1 in ~1.6k). Prefer
    this over fit_lasso_layer where the literature allows it."""
    return _fit_layer(fit_elastic_net_multinomial, f"fit_elastic_net_layer(alpha={alpha})",
                       C_train, y_train, lam, max_iter, verbose, alpha=alpha)
