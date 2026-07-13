import numpy as np

from ccbm.certify import min_universal_caxp, rival_diffs


def test_rival_diffs_binary():
    # "Sleeping giant" example: c=(1,0,0), predicted class 1 beats class 0.
    W = np.array([[0.0, 0.0, 0.0], [3.0, -2.0, -2.0]])
    b = np.array([0.0, 0.0])
    A, b0 = rival_diffs(W, b, y=1)
    assert A.shape == (1, 3)
    np.testing.assert_allclose(A[0], [3.0, -2.0, -2.0])
    np.testing.assert_allclose(b0, [0.0])


def test_min_universal_caxp_and_support():
    W = np.array([[0.0, 0.0, 0.0], [3.0, -2.0, -2.0]])
    b = np.array([0.0, 0.0])
    mu = min_universal_caxp(W, b, y=1)
    assert mu == {0, 1, 2}
    # E is a universal CAXp iff it is a superset of min_universal_caxp.
    assert not mu.issubset({0})
    assert not mu.issubset({0, 1})
    assert mu.issubset({0, 1, 2})


def test_universal_ignores_zero_weight_concepts():
    # Concept 2 has identical weight in both classes -> irrelevant to the
    # decision boundary, so it need not appear in a universal CAXp.
    W = np.array([[0.0, 0.0, 5.0], [3.0, -2.0, 5.0]])
    b = np.array([0.0, 0.0])
    mu = min_universal_caxp(W, b, y=1)
    assert mu == {0, 1}
    assert mu.issubset({0, 1})
    assert not mu.issubset({0})


def test_multiclass_rival_diffs_shape_and_hard_class():
    rng = np.random.default_rng(0)
    m, k = 5, 4
    W = rng.normal(size=(m, k))
    b = rng.normal(size=m)
    c = rng.normal(size=k)
    y = int(np.argmax(W @ c + b))
    A, b0 = rival_diffs(W, b, y)
    assert A.shape == (m - 1, k)
    assert b0.shape == (m - 1,)
    # y should stay predicted at c' = c: every half-space should hold.
    assert bool(np.all(A @ c + b0 >= 0))
