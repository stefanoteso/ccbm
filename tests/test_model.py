"""Lightweight, torch-free sanity tests for the sklearn-based concept probe
and inference layer, on tiny synthetic data (no CUB/CLIP involved)."""

import numpy as np
from sklearn.metrics import f1_score

from ccbm.group_lasso import fit_lasso_layer
from ccbm.model import fit_concept_probe, fit_inference_layer, label_f1
from ccbm.tables import hard_by_groups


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
    hard = hard_by_groups(probe.logits(Z[split:]), probe.groups, probe.ungrouped_idx)
    f1 = f1_score(C[split:], hard, average="macro", zero_division=0)
    assert f1 > 0.9


def test_inference_layer_dense_vs_sparse():
    Z, C, y = _synthetic_problem()
    n = Z.shape[0]
    split = n * 3 // 4
    probe = fit_concept_probe(Z[:split], C[:split])
    Chat_tr, Chat_te = probe.logits(Z[:split]), probe.logits(Z[split:])

    W_dense, b_dense = fit_inference_layer(Chat_tr, y[:split])
    assert W_dense.shape == (4, 6)
    y_hat = np.argmax(Chat_te @ W_dense.T + b_dense, axis=1)
    # sanity check: clearly better than the 0.25 chance level for m=4, not a
    # tight bound (this is a smoke test for the sklearn plumbing, not an
    # accuracy benchmark).
    assert label_f1(y[split:], y_hat) > 0.4

    W_sparse, _b_sparse = fit_lasso_layer(Chat_tr, y[:split], lam=20.0, max_iter=2000)
    assert W_sparse.shape == (4, 6)
    # A strong L1 penalty must produce genuine EXACT zeros. Asserting a
    # strictly-positive exact-zero count (not just ">= dense") is deliberate:
    # it fails if the sparse fit's soft-thresholding prox silently stops
    # zeroing (see ccbm.group_lasso.fit_lasso_layer).
    assert np.sum(W_sparse == 0) > 0
    assert np.sum(W_sparse == 0) > np.sum(W_dense == 0)
