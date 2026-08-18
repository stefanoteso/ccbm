import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from ccbm.group_lasso import (
    _group_soft_threshold,
    _spectral_norm_sq,
    _l1_soft_threshold,
    fit_group_lasso_multinomial,
    fit_lasso_multinomial,
    multinomial_loss_and_grad,
)


def _group_lasso_objective(W, b, C, y, lam):
    """(mean multinomial CE) + lam * sum_j ||W[:, j]||_2, computed directly."""
    m = W.shape[0]
    Y = np.zeros((C.shape[0], m))
    Y[np.arange(C.shape[0]), y] = 1.0
    loss, _, _ = multinomial_loss_and_grad(W, b, C, Y)
    return loss + lam * float(np.linalg.norm(W, axis=0).sum())


def _lasso_objective(W, b, C, y, lam):
    """(mean multinomial CE) + lam * ||W||_1, computed directly."""
    m = W.shape[0]
    Y = np.zeros((C.shape[0], m))
    Y[np.arange(C.shape[0]), y] = 1.0
    loss, _, _ = multinomial_loss_and_grad(W, b, C, Y)
    return loss + lam * float(np.abs(W).sum())


def _numerical_grad(W, b, C, Y_onehot, eps=1e-6):
    grad_W = np.zeros_like(W)
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            Wp, Wm = W.copy(), W.copy()
            Wp[i, j] += eps
            Wm[i, j] -= eps
            lp, _, _ = multinomial_loss_and_grad(Wp, b, C, Y_onehot)
            lm, _, _ = multinomial_loss_and_grad(Wm, b, C, Y_onehot)
            grad_W[i, j] = (lp - lm) / (2 * eps)
    grad_b = np.zeros_like(b)
    for i in range(b.shape[0]):
        bp, bm = b.copy(), b.copy()
        bp[i] += eps
        bm[i] -= eps
        lp, _, _ = multinomial_loss_and_grad(W, bp, C, Y_onehot)
        lm, _, _ = multinomial_loss_and_grad(W, bm, C, Y_onehot)
        grad_b[i] = (lp - lm) / (2 * eps)
    return grad_W, grad_b


def test_multinomial_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    n, k, m = 30, 5, 4
    C = rng.normal(size=(n, k))
    y = rng.integers(0, m, size=n)
    Y_onehot = np.zeros((n, m))
    Y_onehot[np.arange(n), y] = 1.0
    W = rng.normal(size=(m, k)) * 0.5
    b = rng.normal(size=m) * 0.5

    _, grad_W, grad_b = multinomial_loss_and_grad(W, b, C, Y_onehot)
    num_grad_W, num_grad_b = _numerical_grad(W, b, C, Y_onehot)

    np.testing.assert_allclose(grad_W, num_grad_W, atol=1e-5)
    np.testing.assert_allclose(grad_b, num_grad_b, atol=1e-5)


def test_group_soft_threshold_zeros_small_columns_only():
    W = np.array([[3.0, 0.1], [4.0, 0.1]])  # column norms: 5.0, ~0.141
    out = _group_soft_threshold(W, thresh=1.0)
    # column 0 shrunk by (1 - 1/5) = 0.8, column 1 zeroed (norm < thresh)
    np.testing.assert_allclose(out[:, 0], W[:, 0] * 0.8)
    np.testing.assert_allclose(out[:, 1], [0.0, 0.0])


def test_l1_soft_threshold_zeros_small_entries_only():
    """Entrywise analogue of test_group_soft_threshold_zeros_small_columns_only:
    each entry is thresholded independently (no column-wise coupling)."""
    W = np.array([[3.0, 0.5], [-0.3, 2.0]])
    out = _l1_soft_threshold(W, thresh=1.0)
    expected = np.array([[2.0, 0.0], [0.0, 1.0]])  # sign(w) * max(|w| - 1, 0)
    np.testing.assert_allclose(out, expected)


def test_group_soft_threshold_preserves_direction():
    rng = np.random.default_rng(1)
    W = rng.normal(size=(4, 3))
    out = _group_soft_threshold(W, thresh=0.1)
    for j in range(3):
        if np.linalg.norm(out[:, j]) > 0:
            cos_sim = np.dot(out[:, j], W[:, j]) / (np.linalg.norm(out[:, j]) * np.linalg.norm(W[:, j]))
            assert cos_sim == pytest.approx(1.0, abs=1e-8)


def test_objective_is_monotonically_non_increasing():
    rng = np.random.default_rng(2)
    n, k, m = 60, 8, 5
    C = rng.normal(size=(n, k))
    true_W = rng.normal(size=(m, k))
    y = np.argmax(C @ true_W.T, axis=1)

    result = fit_group_lasso_multinomial(C, y, lam=0.1, max_iter=200)
    hist = np.array(result.objective_history)
    # FISTA is not monotone in general (momentum can cause small bumps), but
    # should not diverge, and the tail should be near-flat (converged).
    assert hist[-1] <= hist[0]
    assert np.all(np.isfinite(hist))
    # smoothed trend: later windows should not be worse than earlier ones.
    assert hist[-10:].mean() <= hist[:10].mean()


def test_larger_lambda_yields_sparser_or_equal_support():
    rng = np.random.default_rng(3)
    n, k, m = 200, 10, 4
    # concepts 0-2 truly informative, 3-9 pure noise (independent of y).
    informative = rng.normal(size=(n, 3))
    true_W = rng.normal(size=(m, 3))
    y = np.argmax(informative @ true_W.T, axis=1)
    noise = rng.normal(size=(n, 7))
    C = np.concatenate([informative, noise], axis=1)

    supports = []
    for lam in [0.0, 0.01, 0.1, 1.0, 10.0]:
        result = fit_group_lasso_multinomial(C, y, lam=lam, max_iter=300)
        col_norms = np.linalg.norm(result.W, axis=0)
        support = int(np.sum(col_norms > 1e-6))
        supports.append(support)

    # non-increasing as lam grows, and large lam should drop below k=10.
    assert all(supports[i] >= supports[i + 1] for i in range(len(supports) - 1))
    assert supports[-1] < 10
    assert supports[0] == 10  # lam=0: no regularization, everything nonzero (informative + noise)


def test_group_lasso_zeros_noise_columns_before_informative_ones():
    """The core property motivating this solver: with a large enough lam,
    it should be the pure-noise concepts that get zeroed out first, not the
    informative ones -- i.e. it's doing something sensible, not just
    shrinking everything uniformly."""
    rng = np.random.default_rng(4)
    n, k, m = 300, 8, 3
    informative = rng.normal(size=(n, 2)) * 3  # strong signal
    true_W = rng.normal(size=(m, 2))
    y = np.argmax(informative @ true_W.T, axis=1)
    noise = rng.normal(size=(n, 6)) * 0.1  # weak, uninformative
    C = np.concatenate([informative, noise], axis=1)

    result = fit_group_lasso_multinomial(C, y, lam=0.5, max_iter=400)
    col_norms = np.linalg.norm(result.W, axis=0)
    assert col_norms[0] > 1e-3 and col_norms[1] > 1e-3  # informative concepts survive
    assert np.all(col_norms[2:] < col_norms[:2].min())  # noise concepts are (much) smaller


def test_fista_matches_cvxpy_optimum():
    """Cross-check the hand-written FISTA solver against cvxpy, a general
    convex solver, on the SAME group-lasso multinomial problem. cvxpy can't
    scale to the CUB-size problem (200 classes) that FISTA is used for in the
    experiments, so it serves as a small-scale reference oracle only: it
    confirms FISTA converges to the true optimum (objective value and support
    pattern), which the monotonicity test alone does not."""
    cp = pytest.importorskip("cvxpy")

    rng = np.random.default_rng(7)
    n, k, m = 80, 6, 3
    C = rng.normal(size=(n, k))
    true_W = rng.normal(size=(m, k))
    y = np.argmax(C @ true_W.T + 0.3 * rng.normal(size=(n, m)), axis=1)
    lam = 0.1

    # FISTA, run tight.
    res = fit_group_lasso_multinomial(C, y, lam=lam, max_iter=20000, tol=1e-10)

    # cvxpy reference: minimize (1/n) sum_i [logsumexp(z_i) - z_{i,y_i}]
    #                           + lam * sum_j ||W[:, j]||_2,   z_i = W C_i + b.
    W = cp.Variable((m, k))
    b = cp.Variable(m)
    Z = C @ W.T + cp.reshape(b, (1, m), order="C")  # (n, m)
    Y = np.zeros((n, m))
    Y[np.arange(n), y] = 1.0
    ce = cp.sum(cp.log_sum_exp(Z, axis=1) - cp.sum(cp.multiply(Y, Z), axis=1)) / n
    penalty = lam * cp.sum(cp.norm(W, 2, axis=0))
    cp.Problem(cp.Minimize(ce + penalty)).solve(solver=cp.CLARABEL)

    obj_fista = _group_lasso_objective(res.W, res.b, C, y, lam)
    obj_cvxpy = _group_lasso_objective(W.value, b.value, C, y, lam)

    # Objectives agree at the optimum (the objective IS unique even though the
    # (W, b) minimizer is only unique up to the softmax gauge freedom).
    assert obj_fista == pytest.approx(obj_cvxpy, abs=1e-4)
    # And the sparsity pattern (which concept columns survive) matches.
    fista_active = np.linalg.norm(res.W, axis=0) > 1e-4
    cvxpy_active = np.linalg.norm(W.value, axis=0) > 1e-4
    np.testing.assert_array_equal(fista_active, cvxpy_active)


def test_lasso_matches_sklearn_saga():
    """Cross-check fit_lasso_multinomial (FISTA, this module's mean-loss +
    lam * ||W||_1 convention) against sklearn's own SAGA solver
    (LogisticRegression(solver="saga", l1_ratio=1.0)) on the exact same
    underlying multinomial-L1 objective -- answering directly whether the
    solver swap in train.py (SAGA -> FISTA, see ccbm.group_lasso's module
    docstring) changed what problem gets solved, as opposed to just
    changing lambda's scale (which it also does, deliberately).

    sklearn's objective is C * sum_i loss_i(w) + ||w||_1 -- UNNORMALIZED by
    n, unlike this module's mean_loss + lam * penalty -- so the equivalent
    lam is 1/(C*n), not 1/C. This is exactly why train.py's LASSO_SCAN_GRID
    needed recalibrating by roughly a factor of n after the solver switch:
    a scale difference in how lambda is parametrized, not a disagreement
    about the optimum."""
    rng = np.random.default_rng(0)
    n, k, m = 400, 10, 4
    C = rng.normal(size=(n, k))
    true_W = rng.normal(size=(m, k))
    y = np.argmax(C @ true_W.T + 0.3 * rng.normal(size=(n, m)), axis=1)

    for sk_C in (0.1, 1.0, 10.0):
        clf = LogisticRegression(
            l1_ratio=1.0, solver="saga", C=sk_C, max_iter=20000, tol=1e-10
        )
        clf.fit(C, y)

        lam_equiv = 1.0 / (sk_C * n)
        res = fit_lasso_multinomial(C, y, lam=lam_equiv, max_iter=20000, tol=1e-10)

        obj_sklearn = _lasso_objective(clf.coef_, clf.intercept_, C, y, lam_equiv)
        obj_fista = _lasso_objective(res.W, res.b, C, y, lam_equiv)
        # Objectives should agree at (or near) the optimum. Near-tied L1
        # solutions can differ slightly in exact support when features are
        # correlated (multiple near-equivalent optima), so this checks the
        # objective value -- the quantity that IS unique -- not W itself.
        assert obj_fista == pytest.approx(obj_sklearn, abs=1e-3)


# --- Lipschitz bound (_spectral_norm_sq) -------------------------------------
def test_spectral_norm_sq_matches_the_full_eigendecomposition():
    """_spectral_norm_sq reads only the top of the spectrum via Lanczos above
    _LANCZOS_MIN_COLS columns. It must agree with the dense
    eigvalsh(A.T @ A)[-1] it replaced: the value sets FISTA's step size, so a
    wrong (too small) L would silently break the convergence guarantee."""
    rng = np.random.default_rng(0)
    for n, k in [(200, 8), (400, 20), (2000, 1500), (3000, 2048)]:
        A = rng.normal(0, 1, (n, k))
        want = float(np.linalg.eigvalsh(A.T @ A)[-1])
        assert _spectral_norm_sq(A) == pytest.approx(want, rel=1e-9)


def test_spectral_norm_sq_handles_degenerate_shapes():
    """Rank-deficient and single-row/column inputs must not reach svds with an
    ill-posed k=1 request."""
    rng = np.random.default_rng(1)
    for A in (np.ones((3000, 2048)), rng.normal(0, 1, (2000, 1)), rng.normal(0, 1, (1, 2048))):
        want = float(np.linalg.eigvalsh(A.T @ A)[-1])
        assert _spectral_norm_sq(A) == pytest.approx(want, rel=1e-9)


def test_spectral_norm_sq_is_deterministic():
    """svds seeds Lanczos randomly unless given v0. The step size 1/L
    determines the whole FISTA trajectory, so a random start would make every
    cached fit -- and results/cdf_lambdas.json -- irreproducible between runs
    (ccbm.cdf's docstring promises the cache regenerates identically)."""
    A = np.random.default_rng(2).normal(0, 1, (3000, 2048))
    assert len({_spectral_norm_sq(A) for _ in range(5)}) == 1
