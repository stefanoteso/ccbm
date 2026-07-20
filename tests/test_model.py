"""Lightweight, torch-free sanity tests for the sklearn-based concept probe
and inference layer, on tiny synthetic data (no CUB/CLIP involved)."""

import numpy as np
import pytest

from ccbm.adapter import TrainedCBM
from ccbm.model import concept_f1, concept_f1_categorical, fit_concept_probe, fit_inference_layer, label_f1


def _synthetic_problem(n=2000, d=8, k=6, m=4, seed=0):
    rng = np.random.default_rng(seed)
    true_concept_W = rng.normal(size=(k, d))
    true_concept_b = rng.normal(size=k) * 0.1
    Z = rng.normal(size=(n, d))
    C = (Z @ true_concept_W.T + true_concept_b > 0).astype(float)

    true_W = rng.normal(size=(m, k))
    true_b = rng.normal(size=m) * 0.1
    y = np.argmax(C @ true_W.T + true_b, axis=1)
    return Z, C, y


def test_concept_probe_recovers_separable_concepts():
    Z, C, _ = _synthetic_problem()
    n = Z.shape[0]
    split = n * 3 // 4
    probe = fit_concept_probe(Z[:split], C[:split])
    f1 = concept_f1(C[split:], probe.hard_labels(Z[split:]))
    assert f1 > 0.9


def test_inference_layer_dense_vs_sparse():
    Z, C, y = _synthetic_problem()
    n = Z.shape[0]
    split = n * 3 // 4
    probe = fit_concept_probe(Z[:split], C[:split])
    Chat_tr, Chat_te = probe.logits(Z[:split]), probe.logits(Z[split:])

    W_dense, b_dense = fit_inference_layer(Chat_tr, y[:split], sparse=False)
    assert W_dense.shape == (4, 6)
    y_hat = np.argmax(Chat_te @ W_dense.T + b_dense, axis=1)
    # sanity check: clearly better than the 0.25 chance level for m=4, not a
    # tight bound (this is a smoke test for the sklearn plumbing, not an
    # accuracy benchmark).
    assert label_f1(y[split:], y_hat) > 0.4

    W_sparse, b_sparse = fit_inference_layer(Chat_tr, y[:split], sparse=True, lam=20.0)
    assert W_sparse.shape == (4, 6)
    # A strong L1 penalty must produce genuine EXACT zeros. Asserting a
    # strictly-positive exact-zero count (not just ">= dense") is deliberate:
    # it fails if the sparse fit silently degrades to L2 (no exact zeros),
    # which is the failure mode if the sklearn>=1.8 pin is lost and l1_ratio
    # stops implying L1 -- see fit_inference_layer.
    assert np.sum(W_sparse == 0) > 0
    assert np.sum(W_sparse == 0) > np.sum(W_dense == 0)


def test_concept_f1_categorical_equals_concept_f1_when_ungrouped():
    """With no one-hot groups, concept_f1_categorical degenerates to per-
    column binary F1 macro-averaged over all columns -- the same thing
    concept_f1 computes -- since every concept is standalone (as in CelebA,
    which has no one-hot groups at all)."""
    Z, C, _ = _synthetic_problem()
    n = Z.shape[0]
    split = n * 3 // 4
    probe = fit_concept_probe(Z[:split], C[:split], groups=[])
    hard = probe.hard_labels(Z[split:])
    C_te = C[split:]

    f1_plain = concept_f1(C_te, hard)
    f1_cat = concept_f1_categorical(C_te, hard, groups=[], ungrouped_idx=probe.ungrouped_idx)
    assert f1_cat == pytest.approx(f1_plain)


def test_concept_f1_categorical_weights_groups_equally_regardless_of_size():
    """A one-hot group's multiclass F1 counts once in the average, unlike
    concept_f1's per-column macro F1 which counts a group's error once per
    member -- so a big group's errors don't drown out a small group's."""
    rng = np.random.default_rng(0)
    n = 200
    # group A: 2 members, always predicted correctly.
    # group B: 8 members, always predicted WRONG (always predicts member 0
    # when the truth is member 1, and vice versa is impossible since there
    # are only 2 "active" members ever used -- so its multiclass F1 is low).
    true_a = rng.integers(0, 2, size=n)
    true_b = rng.integers(0, 2, size=n)  # only ever activates member 0 or 1 of the 8
    C_true = np.zeros((n, 10))
    C_true[np.arange(n), true_a] = 1.0          # group A = columns 0-1
    C_true[np.arange(n), 2 + true_b] = 1.0       # group B = columns 2-9

    C_pred = np.zeros((n, 10))
    C_pred[np.arange(n), true_a] = 1.0           # group A predicted perfectly
    C_pred[np.arange(n), 2 + (1 - true_b)] = 1.0  # group B always predicted wrong

    groups = [np.array([0, 1]), np.array(list(range(2, 10)))]
    f1_cat = concept_f1_categorical(C_true, C_pred, groups=groups, ungrouped_idx=np.array([], dtype=int))
    # group A contributes 1.0, group B contributes ~0.0 -> average ~0.5,
    # REGARDLESS of group B having 4x as many one-hot columns as group A.
    assert f1_cat == pytest.approx(0.5, abs=0.05)


def test_adapter_predict_matches_manual_argmax():
    Z, C, y = _synthetic_problem()
    probe = fit_concept_probe(Z, C)
    W, b = fit_inference_layer(probe.logits(Z), y, sparse=False)
    adapter = TrainedCBM(concept_probe=probe, W=W, b=b)

    c0 = adapter.concepts(Z[0])
    pred = adapter.predict(c0)
    expected = int(np.argmax(W @ c0 + b))
    assert pred == expected

    batch_preds = adapter.predict_batch(adapter.concepts(Z[:10]))
    np.testing.assert_array_equal(batch_preds, np.argmax(adapter.concepts(Z[:10]) @ W.T + b, axis=1))
