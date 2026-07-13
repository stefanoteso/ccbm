"""Tests for the glm_saga-backed group-lasso wrapper. Skipped entirely if the
optional `grouplasso` dependency group (torch + glm-saga) isn't installed."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("glm_saga")

from ccbm.group_lasso_glmsaga import fit_group_lasso_glmsaga_layer  # noqa: E402


def test_zeros_noise_columns_before_informative_ones():
    rng = np.random.default_rng(3)
    n, k, m = 200, 10, 4
    informative = rng.normal(size=(n, 3))
    true_W = rng.normal(size=(m, 3))
    y = np.argmax(informative @ true_W.T, axis=1)
    noise = rng.normal(size=(n, 7))
    C = np.concatenate([informative, noise], axis=1)

    W, b = fit_group_lasso_glmsaga_layer(C, y, lam=0.1, lr=0.05, max_epochs=3000, tol=1e-8)
    col_norms = np.linalg.norm(W, axis=0)
    assert np.all(col_norms[:3] > 1e-3)  # informative concepts survive
    assert np.all(col_norms[3:] < 1e-6)  # noise concepts fully zeroed


def test_larger_lambda_yields_sparser_or_equal_support():
    rng = np.random.default_rng(3)
    n, k, m = 200, 10, 4
    informative = rng.normal(size=(n, 3))
    true_W = rng.normal(size=(m, 3))
    y = np.argmax(informative @ true_W.T, axis=1)
    noise = rng.normal(size=(n, 7))
    C = np.concatenate([informative, noise], axis=1)

    supports = []
    for lam in [0.0, 0.01, 0.1, 1.0, 10.0]:
        W, b = fit_group_lasso_glmsaga_layer(C, y, lam=lam, lr=0.05, max_epochs=3000, tol=1e-8)
        supports.append(int(np.sum(np.linalg.norm(W, axis=0) > 1e-4)))

    assert all(supports[i] >= supports[i + 1] for i in range(len(supports) - 1))
    assert supports[0] == 10
    assert supports[-1] == 0


def test_output_shapes():
    rng = np.random.default_rng(0)
    n, k, m = 50, 4, 3
    C = rng.normal(size=(n, k))
    y = rng.integers(0, m, size=n)
    W, b = fit_group_lasso_glmsaga_layer(C, y, lam=0.01, max_epochs=200)
    assert W.shape == (m, k)
    assert b.shape == (m,)
