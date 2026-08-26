"""Exercises the certification logic end-to-end on tiny synthetic data
(mirrors what the CDF scripts do to a real fitted probe + CLIP features),
to catch integration bugs without needing torch/CLIP/CUB."""

import numpy as np

from ccbm.certify import min_universal_caxp
from ccbm.heuristics import topk_activation, topk_product, topk_weight
from ccbm.model import fit_concept_probe, fit_inference_layer
from ccbm.oracle import grow_shrink, oracle


def _toy_model(n=300, d=6, k=8, m=5, seed=0):
    """(W, b, groups, C_te, y_hat_te) for a probe-backed toy CBM."""
    rng = np.random.default_rng(seed)
    concept_W = rng.normal(size=(k, d))
    Z = rng.normal(size=(n, d))
    raw = Z @ concept_W.T
    C = (raw > 0).astype(float)
    groups = [np.array([0, 1, 2])]  # pretend concepts 0-2 form a one-hot group
    for g in groups:
        # make the group members mutually exclusive (one-hot), not
        # independent binary flags, matching what fit_concept_probe expects.
        one_hot = np.zeros((n, g.size))
        one_hot[np.arange(n), np.argmax(raw[:, g], axis=1)] = 1.0
        C[:, g] = one_hot

    true_W = rng.normal(size=(m, k))
    y = np.argmax(C @ true_W.T, axis=1)

    split = n * 3 // 4
    probe = fit_concept_probe(Z[:split], C[:split], groups=groups)
    W, b = fit_inference_layer(probe.logits(Z[:split]), y[:split], sparse=False)
    C_te = probe.logits(Z[split:])
    return W, b, groups, C_te, np.argmax(C_te @ W.T + b, axis=1)


def test_q1_style_pipeline_runs_and_produces_sane_fractions():
    W, b, groups, C_te, y_hat = _toy_model()
    l, u = np.zeros(C_te.shape[1]), np.ones(C_te.shape[1])

    k = 3
    results = []
    for c, y in zip(C_te, y_hat):
        y = int(y)
        mu = min_universal_caxp(W, b, y)
        for E in (topk_activation(c, k), topk_weight(W[y], k), topk_product(c, W[y], k)):
            universal = mu.issubset(set(E))
            res = oracle(set(E), W, b, y, c, l, u, groups=groups)
            results.append((universal, res.is_weak_caxp))

    fracs = np.mean(results, axis=0)
    assert 0.0 <= fracs[0] <= 1.0
    assert 0.0 <= fracs[1] <= 1.0
    # oracle over the [0,1] box should never be *less* permissive than universal.
    for uf, nf in results:
        if uf:
            assert nf


def test_q2_style_pipeline_produces_valid_weak_caxps():
    W, b, groups, C_te, y_hat = _toy_model()
    l, u = np.zeros(C_te.shape[1]), np.ones(C_te.shape[1])

    for c, y in list(zip(C_te, y_hat))[:10]:
        y = int(y)
        E_natural = grow_shrink(W, b, y, c, l, u, groups=groups)
        assert oracle(set(E_natural), W, b, y, c, l, u, groups=groups).is_weak_caxp

        E_universal = min_universal_caxp(W, b, y)
        # E_universal, having no bound at all on free concepts, must also be
        # sufficient under the (tighter) finite natural box.
        assert oracle(E_universal, W, b, y, c, l, u, groups=groups).is_weak_caxp


def test_group_aware_universal_is_no_larger_than_group_unaware():
    """grow_shrink(l=-inf, u=+inf, groups=...) is a group-aware universal
    endpoint, unlike the group-UNAWARE closed-form ccbm.certify.min_universal_caxp
    (see that function's docstring). A group-aware adversary is more
    constrained (one-hot simplex, not fully independent free concepts), so the
    group-aware universal CAXp should never need MORE concepts than the
    group-unaware one."""
    W, b, groups, C_te, y_hat = _toy_model()
    k = W.shape[1]
    l_inf, u_inf = np.full(k, -np.inf), np.full(k, np.inf)

    for c, y in list(zip(C_te, y_hat))[:10]:
        y = int(y)
        E_group_unaware = min_universal_caxp(W, b, y)
        E_group_aware = grow_shrink(W, b, y, c, l_inf, u_inf, groups=groups)
        assert oracle(set(E_group_aware), W, b, y, c, l_inf, u_inf,
                      groups=groups).is_weak_caxp
        assert len(E_group_aware) <= len(E_group_unaware)


def test_oracle_rejects_logit_valued_group_concepts():
    """Regression test: a grouped concept must be a probability summing to 1
    across its group, not a raw logit -- passing a logit-like value used to
    silently produce vacuous "sufficiency" (the simplex's remaining budget
    went negative and was clamped to zero instead of raising)."""
    W, b, groups, C_te, y_hat = _toy_model()
    l, u = np.zeros(C_te.shape[1]), np.ones(C_te.shape[1])

    c, y = C_te[0].copy(), int(y_hat[0])
    group = groups[0]
    c[group] = np.array([3.2, -1.0, 0.4])  # logit-like, does not sum to 1

    try:
        oracle({int(group[0])}, W, b, y, c, l, u, groups=groups)
        assert False, "expected ValueError for representation-inconsistent grouped concept vector"
    except ValueError:
        pass
