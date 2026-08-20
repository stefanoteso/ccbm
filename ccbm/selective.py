"""Selective CBM (UCBM, Schrodi et al. 2025) -- the ReLU concept-selector
variant, reimplemented on frozen concept activations.

Their objective (their Eq. 2-3), with the ReLU selector:

    min_{W, b, o}  (1/n) sum_i CE(softmax(W pi(c_i) + b), y_i)
                   + lam_pi * R_alpha(pi(c_i))
                   + lam_w  * R_alpha(W)

    pi(c)_j := max(0, c_j - o_j),   o in R_+^k trainable

R_alpha is elastic net in ccbm.group_lasso's form. alpha=0.99 and dropout
0.2 are the paper's; lam_w/lam_pi are NOT -- theirs were tuned against
cosine similarities in [-1,1], and lam_pi penalizes pi's output magnitude,
so it is scale-dependent. Both go through the usual F1-budget calibration.

Only the ReLU selector is implemented (JumpReLU/TopK are the same idea and
perform within a point of it). Dropout is train-time only.

Certification stays EXACT because pi is coordinatewise monotone, so it maps
a box onto a box:

    {pi(c) : c in [l, u]} = prod_j [max(0, l_j - o_j), max(0, u_j - o_j)]

so certifying (W, b) in pi-space over that box (via `gate_box`) is equivalent
to certifying W . pi(.) over the original -- the existing oracle applies
unchanged. This needs a PURE box: a simplex is not preserved by pi, so only
use this with groups=[].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ccbm.group_lasso import _elastic_net_soft_threshold, _softmax

ALPHA = 0.99
DROPOUT = 0.2  # their CUB setting


@dataclass
class SelectiveResult:
    W: np.ndarray  # (m, k)
    b: np.ndarray  # (m,)
    o: np.ndarray  # (k,), >= 0
    objective_history: list[float]


def gate(C: np.ndarray, o: np.ndarray) -> np.ndarray:
    """pi(C) = max(0, C - o), broadcast over rows."""
    return np.maximum(0.0, C - o)


def gate_box(
    box: tuple[np.ndarray, np.ndarray], o: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Push a per-concept box through the gate. Exact because pi is
    coordinatewise monotone increasing -- see the module docstring."""
    l, u = box
    return np.maximum(0.0, l - o), np.maximum(0.0, u - o)


def _elastic_net_value(A: np.ndarray, alpha: float) -> float:
    return float(alpha * np.abs(A).sum() + 0.5 * (1.0 - alpha) * (A**2).sum())


def smooth_loss_and_grads(
    W: np.ndarray,
    b: np.ndarray,
    o: np.ndarray,
    C: np.ndarray,
    Y: np.ndarray,
    lam_pi: float,
    alpha: float = ALPHA,
    mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    """The gradient-optimized part of the objective, plus its gradients.
    Split out so tests can finite-difference check it (no autodiff here).

    Excludes lam_w * R_alpha(W) on purpose -- that is the prox's job.
    Returns (loss, gW, gb, go, ce); `ce` is the bare cross-entropy.
    """
    n = C.shape[0]
    P = gate(C, o)
    active = C > o
    P_fwd = P if mask is None else P * mask
    Z = P_fwd @ W.T + b
    S = _softmax(Z)
    ce = float(-np.sum(Y * np.log(np.clip(S, 1e-12, 1.0))) / n)
    pi_pen = lam_pi * _elastic_net_value(P, alpha) / n

    G = (S - Y) / n
    gW = G.T @ P_fwd
    gb = G.sum(axis=0)
    gP = G @ W
    if mask is not None:
        gP = gP * mask
    go = -np.sum(gP * active, axis=0)
    go -= (lam_pi / n) * np.sum((alpha + (1.0 - alpha) * P) * active, axis=0)
    return ce + pi_pen, gW, gb, go, ce


def fit_selective_layer(
    C: np.ndarray,
    y: np.ndarray,
    lam_w: float,
    lam_pi: float,
    alpha: float = ALPHA,
    dropout: float = DROPOUT,
    max_iter: int = 2000,
    lr: float = 0.05,
    seed: int = 0,
    verbose: bool = False,
) -> SelectiveResult:
    """Jointly fit (W, b, o) by proximal Adam: Adam on the smooth part, then
    the elastic-net prox on W. Gradients are hand-written (no autodiff).

    With P = pi(C), Z = P W^T + b, S = softmax(Z), G = (S - Y)/n:
        dL/dW = G^T P,  dL/db = G.sum(0),  dL/dP = G W
        dP_ij/do_j = -1[C_ij > o_j]
        dL/do_j += -(lam_pi/n) sum_i (alpha + (1-alpha) P_ij) 1[C_ij > o_j]

    `o` is projected onto o >= 0 after each step (their constraint). The
    lam_pi term is averaged over instances so its scale is comparable to the
    mean cross-entropy, matching how lam_w multiplies a non-averaged R(W).
    """
    rng = np.random.default_rng(seed)
    n, k = C.shape
    m = int(y.max()) + 1
    Y = np.zeros((n, m))
    Y[np.arange(n), y] = 1.0

    W = np.zeros((m, k))
    b = np.zeros(m)
    # Start the offsets just below the smallest activation so the gate begins
    # essentially open (nothing zeroed) and sparsity is learned, not imposed.
    o = np.full(k, max(0.0, float(C.min())))

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    mo, vo = np.zeros_like(o), np.zeros_like(o)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    history: list[float] = []
    for t in range(1, max_iter + 1):
        mask = None
        if dropout > 0.0:
            # Inverted dropout, per concept per instance, on the selector's
            # OUTPUT -- their placement. Train-time only, so it plays no part
            # in certification. The same mask is used in the forward and
            # backward pass of this iteration.
            mask = (rng.random((n, k)) >= dropout) / (1.0 - dropout)

        loss, gW, gb, go, _ce = smooth_loss_and_grads(
            W, b, o, C, Y, lam_pi, alpha=alpha, mask=mask
        )
        history.append(loss + lam_w * _elastic_net_value(W, alpha))

        for param, grad, mm, vv in ((W, gW, mW, vW), (b, gb, mb, vb), (o, go, mo, vo)):
            mm *= beta1
            mm += (1.0 - beta1) * grad
            vv *= beta2
            vv += (1.0 - beta2) * grad * grad
            mhat = mm / (1.0 - beta1**t)
            vhat = vv / (1.0 - beta2**t)
            param -= lr * mhat / (np.sqrt(vhat) + eps)

        # Elastic-net prox on W (the only non-smooth term in W), and the
        # o >= 0 projection.
        W = _elastic_net_soft_threshold(W, lr * lam_w, alpha)
        np.maximum(o, 0.0, out=o)

        if verbose and (t % 500 == 0 or t == 1):
            print(f"    selective iter {t}: obj={history[-1]:.6f} "
                  f"active_frac={float((C > o).mean()):.3f}", flush=True)

    return SelectiveResult(W=W, b=b, o=o, objective_history=history)
