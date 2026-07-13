import numpy as np

from ccbm.oracle import oracle
from ccbm.outer_approx import empirical_box


def test_empirical_box_groups_get_trivial_bounds():
    C = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.1, 0.7]])
    l, u = empirical_box(C, groups=[np.array([0, 1, 2])])
    np.testing.assert_allclose(l, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(u, [1.0, 1.0, 1.0])


def test_empirical_box_group_bounds_never_make_oracle_infeasible():
    """Regression test (found by an independent Opus code review): fitting a
    per-coordinate empirical box on a one-hot group and then intersecting it
    with the group's simplex constraint could be infeasible at test time --
    e.g. a group member barely active in training (empirical lower bound
    close to but above 0) leaves too little of the [lo, hi] box to
    accommodate a test instance's actual remaining probability mass, and
    oracle() raised ValueError even though c is representation-consistent
    (sums to 1). empirical_box must hand back trivial [0, 1] bounds for
    grouped concepts so this can't happen."""
    group = np.array([0, 1, 2])
    # training data: member 2 is only ever weakly active (small, nonzero
    # lower bound if empirical_box were applied to grouped concepts).
    C_train = np.array([
        [0.9, 0.08, 0.02],
        [0.85, 0.1, 0.05],
        [0.05, 0.9, 0.05],
        [0.1, 0.85, 0.05],
    ])
    l, u = empirical_box(C_train, groups=[group])

    # test instance: member 2 (index 2) is fixed at 0.999, leaving almost no
    # budget for member 1 (free) -- well below its "training" range.
    c_test = np.array([0.0, 0.001, 0.999])
    W = np.zeros((2, 3))
    b = np.array([0.0, 0.0])

    res = oracle({2}, W, b, y=0, c=c_test, l=l, u=u, groups=[group])
    assert res.is_weak_caxp  # W is all-zero, so nothing can ever flip the prediction


def test_empirical_box_minmax():
    C = np.array([[0.0, 5.0], [2.0, 1.0], [-1.0, 3.0]])
    l, u = empirical_box(C)
    np.testing.assert_allclose(l, [-1.0, 1.0])
    np.testing.assert_allclose(u, [2.0, 5.0])


def test_empirical_box_percentile_is_tighter_than_minmax():
    rng = np.random.default_rng(0)
    C = rng.normal(size=(1000, 3))
    l0, u0 = empirical_box(C, percentile=0)
    l1, u1 = empirical_box(C, percentile=5)
    assert np.all(l1 >= l0)
    assert np.all(u1 <= u0)
