"""Invariants established by the codebase audit, pinned so they cannot regress
silently.

Each test here corresponds to something that was verified by hand once and
would compromise the validity of the reported results if it broke. They are
deliberately about CORRECTNESS of the experimental setup, not about the
behaviour of any single function.
"""

import numpy as np
import pytest

from ccbm.cdf import ALPHA, DENSE_LAM, PENALTIES, footprint, lam_key
from ccbm.data import DATASETS, ensure_val_split
from ccbm.group_lasso import (
    _elastic_net_soft_threshold,
    _l1_soft_threshold,
    fit_elastic_net_multinomial,
    fit_lasso_multinomial,
)

_TABULAR = ("car", "mushroom", "nursery")
_BACKBONE = ("cub", "celeba", "derm7pt", "wbcatt")


def _load(key):
    loader, root = DATASETS[key]
    try:
        return loader(root)
    except (FileNotFoundError, NotADirectoryError):
        pytest.skip(f"{key} data not present")


# --- splits ------------------------------------------------------------------
@pytest.mark.parametrize("key", _TABULAR + _BACKBONE)
def test_every_dataset_has_a_val_split(key):
    """Lambda is selected on validation; a dataset silently lacking one would
    make calibrate_cdf_lambdas.py fall back to test."""
    d = _load(key)
    assert (d.split == 1).sum() > 0, f"{key} has no validation instances"


@pytest.mark.parametrize("key", _TABULAR + _BACKBONE)
def test_splits_are_disjoint_and_total(key):
    d = _load(key)
    n = len(d.labels)
    counts = [(d.split == s).sum() for s in (0, 1, 2)]
    assert sum(counts) == n
    assert set(np.unique(d.split)) <= {0, 1, 2}


@pytest.mark.parametrize("key", _TABULAR + _BACKBONE)
def test_labels_are_contiguous_and_present_in_train_and_test(key):
    """ccbm.group_lasso's FISTA builds its one-hot as Y[arange(n), y] with
    m = y.max()+1, so a non-contiguous or 1-indexed label set would silently
    create phantom all-zero classes that still act as rivals in the oracle."""
    d = _load(key)
    y = d.labels.astype(int)
    uniq = np.unique(y)
    assert uniq.min() == 0
    assert np.array_equal(uniq, np.arange(uniq.max() + 1))
    assert len(np.unique(y[d.split == 0])) == len(uniq)
    assert len(np.unique(y[d.split == 2])) == len(uniq)


def test_ensure_val_split_is_idempotent_and_preserves_test():
    labels = np.repeat(np.arange(5), 40)
    base = np.where(np.arange(200) % 4 == 0, 2, 0)
    once = ensure_val_split(base, labels)
    twice = ensure_val_split(once, labels)
    assert np.array_equal(once, twice), "not idempotent"
    assert np.array_equal(base == 2, once == 2), "test bucket was modified"
    assert (once == 1).sum() > 0
    # never carved out of test, only out of train
    assert np.all(once[base == 2] == 2)


def test_ensure_val_split_respects_a_native_val_bucket():
    labels = np.repeat(np.arange(3), 30)
    native = np.tile([0, 1, 2], 30)
    assert np.array_equal(ensure_val_split(native, labels), native)


def test_ensure_val_split_keeps_every_class_in_train():
    labels = np.repeat(np.arange(10), 6)  # only 6 per class
    split = np.zeros(60, dtype=int)
    out = ensure_val_split(split, labels)
    for cls in np.unique(labels):
        assert ((labels == cls) & (out == 0)).sum() >= 1, f"class {cls} wiped from train"


def test_features_npz_split_agrees_with_the_loader():
    """The split reaches consumers by two routes -- ccbm.data's loaders and the
    cached feature .npz that embed.py wrote. They must agree, or the backbone
    regime would train/select on a different split than Q1 does."""
    from ccbm.features import feature_path, load_features

    for key in _BACKBONE:
        path = feature_path(key)
        if not path.exists():
            continue
        feat = load_features(path)
        d = _load(key)
        assert np.array_equal(feat["split"], d.split), f"{key}: npz split != loader split"


# --- penalties ---------------------------------------------------------------
def test_elastic_net_prox_reduces_to_lasso_at_alpha_one():
    rng = np.random.default_rng(0)
    W = rng.normal(0, 1, (4, 9))
    for t in (0.01, 0.1, 1.0):
        assert np.allclose(_elastic_net_soft_threshold(W, t, 1.0), _l1_soft_threshold(W, t))


def test_elastic_net_prox_matches_its_closed_form():
    """prox of t*(a|w|_1 + (1-a)/2 w^2) = soft_threshold(w, t*a)/(1 + t*(1-a))."""
    rng = np.random.default_rng(1)
    W = rng.normal(0, 1, (3, 7))
    for a in (0.1, 0.5, 0.99):
        t = 0.3
        expected = _l1_soft_threshold(W, t * a) / (1.0 + t * (1.0 - a))
        assert np.allclose(_elastic_net_soft_threshold(W, t, a), expected)


def test_elastic_net_solver_reduces_to_lasso_at_alpha_one():
    rng = np.random.default_rng(2)
    n, k, m = 200, 8, 3
    y = rng.integers(0, m, n)
    C = rng.normal(0, 1, (n, k))
    C[np.arange(n), y % k] += 2.0
    a = fit_lasso_multinomial(C, y, 0.02, max_iter=800)
    b = fit_elastic_net_multinomial(C, y, 0.02, alpha=1.0, max_iter=800)
    assert np.allclose(a.W, b.W, atol=1e-10)
    assert np.allclose(a.b, b.b, atol=1e-10)


def test_ridge_term_keeps_more_concepts_than_pure_l1():
    """The elastic-net footprint premium is a real effect the calibration
    relies on (enet consistently lands at a larger footprint than lasso at
    equal F1 budget), not a bug -- pin the direction."""
    rng = np.random.default_rng(3)
    n, k, m = 400, 20, 4
    y = rng.integers(0, m, n)
    C = rng.normal(0, 1, (n, k))
    C[np.arange(n), y] += 2.0
    lam = 0.05
    fp_l1 = footprint(fit_lasso_multinomial(C, y, lam, max_iter=2000).W)
    fp_en = footprint(fit_elastic_net_multinomial(C, y, lam, alpha=0.5, max_iter=2000).W)
    assert fp_en >= fp_l1


def test_dense_penalty_is_not_sparsifying():
    rng = np.random.default_rng(4)
    n, k, m = 200, 10, 3
    y = rng.integers(0, m, n)
    C = rng.normal(0, 1, (n, k))
    C[np.arange(n), y] += 2.0
    W, _b = PENALTIES["dense"](C, y, DENSE_LAM)
    assert footprint(W) == k


# --- lambda cache keys -------------------------------------------------------
def test_lambda_cache_keys_cannot_collide_across_regimes():
    """~60 cells share one JSON file; a collision would make one regime read
    another's lambda."""
    import kstar_cdf as q2
    import kstar_cdf_linear as q1
    import kstar_cdf_vlm as q3

    keys = []
    for key, ds in q1._DATASETS.items():
        for p in ds.penalties:
            keys.append(lam_key(q1.REGIME, key, q1.REPR, p))
    for key, ds in q2._DATASETS.items():
        for r in ("prob", "logit", "relu", "selective"):
            for p in ds.penalties:
                keys.append(lam_key(q2.REGIME, key, r, p))
    for vocab in q3.VOCABS:
        for p in q3.PENALTY_LIST:
            keys.append(lam_key(q3.REGIME, vocab, q3.REPR, p))
    assert len(keys) == len(set(keys)), "duplicate lambda-cache key"
    assert q1.REGIME != q2.REGIME != q3.REGIME


def test_plot_scripts_read_the_keys_the_calibrator_writes():
    """A key-schema mismatch between writer and reader would silently skip
    every affected cell (the missing-lambda path just prints and continues)."""
    import calibrate_cdf_lambdas as cal
    import kstar_cdf as q2
    import kstar_cdf_linear as q1
    import kstar_cdf_vlm as q3

    # all four modules must agree on the regime/repr tokens
    assert (q1.REGIME, q1.REPR) == ("linear", "gt")
    assert q2.REGIME == "backbone"
    assert (q3.REGIME, q3.REPR) == ("vlm", "sim")
    # and the calibrator must build keys through the same helper
    assert cal.lam_key is lam_key


# --- certification geometry --------------------------------------------------
def test_every_repr_places_the_explained_instance_inside_its_own_box():
    """A fixed coordinate outside C* would be incoherent: the oracle would be
    certifying against a set the observed instance does not belong to."""
    import kstar_cdf as q2

    k = 6
    for ds in q2._DATASETS.values():
        geom = q2.cert_geometry(ds, k)
        for repr_name, (_groups, box) in geom.items():
            if box is None:
                lo, hi = np.zeros(k), np.ones(k)
            else:
                lo, hi = box
            if repr_name == "prob":
                c = np.full(k, 0.5)
            elif repr_name == "logit":
                c = np.array([-5.0, 0.0, 3.0, -1.0, 7.0, 2.0])
            else:  # relu
                c = np.array([0.0, 0.0, 3.0, 0.0, 7.0, 2.0])
            assert np.all(c >= lo) and np.all(c <= hi), f"{ds.key}/{repr_name}"


def test_relu_and_prob_boxes_are_bounded_below_logit_is_not():
    import kstar_cdf as q2

    geom = q2.cert_geometry(q2._DATASETS["cub"], 5)
    assert np.all(np.isfinite(geom["relu"][1][0]))  # relu lower bound finite (0)
    assert not np.any(np.isfinite(geom["logit"][1][0]))  # logit lower bound -inf
    assert geom["prob"][1] is None  # default [0,1] + simplex
    assert len(geom["prob"][0]) > 0  # CUB really does have groups


# --- worker thread pinning ---------------------------------------------------
def _worker_thread_counts(_):
    import threadpoolctl

    import scipy.sparse.linalg  # noqa: F401  (force the OpenMP runtime to load)
    import sklearn.linear_model  # noqa: F401
    return [d["num_threads"] for d in threadpoolctl.threadpool_info()]


def test_pool_workers_are_pinned_to_a_single_thread(monkeypatch):
    """Every ProcessPoolExecutor here runs `workers` processes that are each
    only single-job parallel, so each MUST stay single-threaded internally:
    workers x (core-wide BLAS/OpenMP pool) oversubscribes badly enough to
    hang the machine (64 workers x 6 OpenMP threads on 64 cores did exactly
    that). The scripts' top-of-file os.environ.setdefault does not prevent
    it -- setdefault respects a value the environment already exports, which
    is the case this pins."""
    from concurrent.futures import ProcessPoolExecutor

    from ccbm.parallel import init_single_threaded_worker

    monkeypatch.setenv("OMP_NUM_THREADS", "6")  # the machine-exports-6 case
    with ProcessPoolExecutor(
        max_workers=2, initializer=init_single_threaded_worker
    ) as ex:
        counts = list(ex.map(_worker_thread_counts, range(2)))
    for per_worker in counts:
        assert per_worker, "no BLAS/OpenMP runtime seen; test would be vacuous"
        assert set(per_worker) == {1}, f"worker not single-threaded: {per_worker}"


# --- per-cell sample size ----------------------------------------------------
def test_n_sample_override_applies_only_to_the_cells_that_declare_it():
    """LaBo is certified over fewer instances than the other cells because its
    10000-concept bottleneck makes grow_shrink ~24 min/instance. Every other
    cell must be unaffected, and the override must be reachable from BOTH
    consumers (sweep.py and kstar_cdf_vlm.py) so the two cannot report
    different n for the same cell."""
    from ccbm.cdf import N_SAMPLE, N_SAMPLE_OVERRIDES, n_sample_for

    assert n_sample_for("labo_cub_filtered") < N_SAMPLE
    for key in ("lfcbm_cub_filtered", "vlgcbm_cub_filtered", "cub", "celeba", "car"):
        assert n_sample_for(key) == N_SAMPLE, f"{key} should not be overridden"
    # the override keys must be real cells, or they silently do nothing
    import kstar_cdf_vlm as q3

    for key in N_SAMPLE_OVERRIDES:
        assert key in q3.VOCABS, f"override key {key!r} matches no known vocabulary"
