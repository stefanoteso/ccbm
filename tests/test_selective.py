"""Selective CBM: hand-written gradients, and the pi-space certification
equivalence its CDF plots depend on.

Both tests guard claims that would silently produce wrong science if they
broke: there is no autodiff behind fit_selective_layer, and kstar_cdf.py
certifies Selective CBM in pi-space rather than c-space.
"""

import numpy as np
import pytest

from ccbm.oracle import oracle
from ccbm.selective import (
    ALPHA,
    _elastic_net_value,
    fit_selective_layer,
    gate,
    gate_box,
    smooth_loss_and_grads,
)


def _toy(seed=7, n=40, k=6, m=3):
    rng = np.random.default_rng(seed)
    C = rng.normal(0, 1.5, (n, k))
    y = rng.integers(0, m, n)
    Y = np.zeros((n, m))
    Y[np.arange(n), y] = 1.0
    W = rng.normal(0, 0.4, (m, k))
    b = rng.normal(0, 0.2, m)
    # o chosen off any kink: ReLU/L1 are non-differentiable exactly at c == o,
    # where a finite difference is meaningless.
    o = np.full(k, 0.37211)
    return C, y, Y, W, b, o


def _fd(f, X, eps=1e-6):
    g = np.zeros_like(X)
    it = np.nditer(X, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        old = X[i]
        X[i] = old + eps
        hi = f()
        X[i] = old - eps
        lo = f()
        X[i] = old
        g[i] = (hi - lo) / (2 * eps)
        it.iternext()
    return g


def test_gradients_match_finite_differences():
    C, _y, Y, W, b, o = _toy()
    lam_pi = 0.05
    _loss, gW, gb, go, _ce = smooth_loss_and_grads(W, b, o, C, Y, lam_pi, alpha=ALPHA)

    # gW/gb target the cross-entropy alone: lam_w is handled by the prox (so it
    # must NOT be in the gradient) and the lam_pi term does not depend on W, b.
    ce = lambda: smooth_loss_and_grads(W, b, o, C, Y, lam_pi, alpha=ALPHA)[4]
    # go targets CE + the lam_pi penalty, whose derivative runs through the
    # gate's indicator 1[c > o].
    total = lambda: smooth_loss_and_grads(W, b, o, C, Y, lam_pi, alpha=ALPHA)[0]

    for analytic, numeric in ((gW, _fd(ce, W)), (gb, _fd(ce, b)), (go, _fd(total, o))):
        assert np.max(np.abs(analytic - numeric)) < 1e-6 * max(
            1.0, float(np.max(np.abs(numeric)))
        )


def test_lam_pi_gradient_term_alone():
    """Isolate the lam_pi contribution to d/do, the piece most easily got wrong
    (it needs both the elastic-net derivative and the gate indicator)."""
    C, _y, _Y, _W, _b, o = _toy()
    n, lam_pi = C.shape[0], 0.05
    pen = lambda: lam_pi * _elastic_net_value(gate(C, o), ALPHA) / n
    active = C > o
    analytic = -(lam_pi / n) * np.sum(
        (ALPHA + (1.0 - ALPHA) * gate(C, o)) * active, axis=0
    )
    assert np.allclose(analytic, _fd(pen, o), atol=1e-8)


def test_gate_box_is_exact_image_of_the_c_box():
    """pi maps the c-box ONTO gate_box: contained AND both endpoints attained.
    Containment alone would leave the certificates merely conservative; the
    surjectivity is what makes pi-space certification exact."""
    rng = np.random.default_rng(3)
    k = 7
    o = np.abs(rng.normal(0.5, 0.3, k))
    l_c, u_c = np.full(k, -2.0), np.full(k, 3.0)
    gl, gu = gate_box((l_c, u_c), o)
    P = gate(rng.uniform(l_c, u_c, (50000, k)), o)
    assert np.all(P >= gl - 1e-12) and np.all(P <= gu + 1e-12)
    assert np.allclose(P.min(axis=0), gl, atol=1e-9)
    assert np.allclose(P.max(axis=0), gu, atol=0.05)


def test_pi_space_certification_equals_c_space():
    """The claim kstar_cdf.py's Selective CBM cell rests on: running the oracle
    in pi-space over gate_box gives EXACTLY the verdict of certifying
    W . pi(.) over the original c-box -- including for the fixed (explained)
    coordinates, where pi is many-to-one."""
    rng = np.random.default_rng(3)
    m, k = 4, 7
    W = rng.normal(0, 1.0, (m, k))
    b = rng.normal(0, 0.3, m)
    o = np.abs(rng.normal(0.5, 0.3, k))
    l_c, u_c = np.full(k, -2.0), np.full(k, 3.0)
    gl, gu = gate_box((l_c, u_c), o)

    def c_space_worst_rival_margin(c_hat, yhat, E):
        P_hat = gate(c_hat, o)
        best = -np.inf
        for yp in range(m):
            if yp == yhat:
                continue
            d = W[yp] - W[yhat]
            val = float(b[yp] - b[yhat])
            for j in range(k):
                val += d[j] * P_hat[j] if j in E else max(d[j] * gl[j], d[j] * gu[j])
            best = max(best, val)
        return best

    for _ in range(400):
        c_hat = rng.uniform(l_c, u_c, k)
        P_hat = gate(c_hat, o)
        yhat = int(np.argmax(W @ P_hat + b))
        E = frozenset(np.flatnonzero(rng.random(k) < 0.5).tolist())
        res = oracle(E, W, b, yhat, P_hat, gl, gu, None)
        mine = c_space_worst_rival_margin(c_hat, yhat, E)
        assert res.is_weak_caxp == (mine < 0)
        # oracle reports min over rivals of (yhat - rival); ours is the max
        # rival advantage, so they are negatives of each other.
        assert abs(res.worst_margin + mine) < 1e-9


def test_fit_learns_a_usable_gate():
    rng = np.random.default_rng(0)
    n, k, m = 400, 8, 3
    y = rng.integers(0, m, n)
    C = rng.normal(0, 1, (n, k))
    C[np.arange(n), y % 3] += 3.0
    res = fit_selective_layer(C, y, lam_w=1e-3, lam_pi=1e-3, max_iter=300)
    acc = float(np.mean(np.argmax(gate(C, res.o) @ res.W.T + res.b, axis=1) == y))
    assert acc > 0.8
    assert np.all(res.o >= 0.0)  # their o >= 0 constraint
    assert res.objective_history[-1] < res.objective_history[0]
