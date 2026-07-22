"""Outer-approximations of Img(g), the free-concept region used as the
"natural" pre-condition Phi.

IMPORTANT (per advisor review of the project plan): `empirical_box` below is
SCAFFOLDING, not a sound natural certificate. A sound Phi must be a certified
*superset* of Img(g) -- the oracle's guarantee ("no violator found in the
superset => none exists in Img(g)") only holds under that assumption. An
axis-aligned box fit to observed concept logits (min/max or a percentile
range) is not guaranteed to contain every value the concept extractor could
produce; it is only useful for exercising the oracle/grow-shrink/experiment
plumbing end-to-end before a certified bound is available, and must not be
reported as "natural CAXp" results in the paper.

The certified path (deferred, per the user's request to tackle it last):
hand-rolled interval bound propagation (IBP) over the *linear* concept probe
only (never the frozen deep backbone) would need a certified box on the
backbone's *feature* output z, e.g. from a real verification tool -- still an
open item, not implemented here.
"""

from __future__ import annotations

import numpy as np

from ccbm.model import ConceptProbe
from ccbm.oracle import _min_affine_over_box


def _affine_box(
    W: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise [min, max] of W @ x + b over box [lo, hi]. W: (r, d)."""
    lo_out = _min_affine_over_box(W, lo, hi) + b
    hi_out = -_min_affine_over_box(-W, lo, hi) + b
    return lo_out, hi_out


def _group_logit_affine(clf) -> tuple[np.ndarray, np.ndarray]:
    """(coef, intercept) as a full (n_classes, d)/(n_classes,) softmax
    parameterization, from an sklearn LogisticRegression's `classes_`-ordered
    (coef_, intercept_) -- which sklearn stores as (1, d)/(1,) for a binary
    fit (the sigmoid-trick shape: class_1-vs-class_0 log-odds), not the
    (2, d) softmax shape used for 3+ classes. Padding the binary case with an
    explicit zero row for class_0 makes both cases the same affine map into
    per-class *logits*, so the same softmax-bound code below handles both.
    """
    W, b = clf.coef_, clf.intercept_
    if W.shape[0] == 1:
        return np.vstack([np.zeros_like(W[0]), W[0]]), np.array([0.0, b[0]])
    return W, b


def probe_output_box(
    probe: ConceptProbe, z_lo: np.ndarray, z_hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Certified box [l, u] on concept outputs c = probe.logits(z), given a
    certified box [z_lo, z_hi] on the backbone feature z (e.g. from IBP/CROWN
    over the frozen backbone -- see bench_outer_approx.py).

    This is the "cheap per-probe adaptation" half of the natural-CAXp plan:
    the (expensive) bound propagation through the deep backbone is done once,
    on z; turning that into a concept-space box is then just one affine
    bound plus an elementwise monotonic map, independent of how expensive the
    backbone was to bound.

    Sound but not necessarily tight: per-concept (ungrouped) or per-class-
    logit (grouped) affine bounds are each computed independently from the
    shared box on z. This is a valid outer relaxation of the true *joint*
    image of the box (a subset of the product of the per-coordinate ranges),
    at the cost of some looseness -- e.g. it does not know that the z that
    maximizes one group logit and the z that minimizes another cannot always
    be attained simultaneously by unrelated z's, only that both individually
    lie in the box. Given a per-coordinate logit range, sigmoid/softmax
    monotonicity in each of their own arguments then gives an exact bound on
    the concept probability *from that range*.
    """
    k = probe.k
    l = np.zeros(k)
    u = np.zeros(k)

    if probe.ungrouped_idx.size:
        lo_aff, hi_aff = _affine_box(probe.W_ungrouped, probe.b_ungrouped, z_lo, z_hi)
        l[probe.ungrouped_idx] = 1.0 / (1.0 + np.exp(-lo_aff))
        u[probe.ungrouped_idx] = 1.0 / (1.0 + np.exp(-hi_aff))

    for group_idx, clf in zip(probe.groups, probe.group_classifiers):
        if clf is None:
            l[group_idx] = 1.0
            u[group_idx] = 1.0
            continue
        if not hasattr(clf, "coef_"):  # _ConstantGroupClassifier
            l[group_idx[clf.classes_]] = 1.0
            u[group_idx[clf.classes_]] = 1.0
            continue
        W, b = _group_logit_affine(clf)
        lo_logit, hi_logit = _affine_box(W, b, z_lo, z_hi)  # (n_classes,)
        n = lo_logit.size
        for i in range(n):
            logits_hi_i = lo_logit.copy()
            logits_hi_i[i] = hi_logit[i]
            logits_lo_i = hi_logit.copy()
            logits_lo_i[i] = lo_logit[i]
            u[group_idx[clf.classes_[i]]] = _softmax_one(logits_hi_i, i)
            l[group_idx[clf.classes_[i]]] = _softmax_one(logits_lo_i, i)

    return l, u


def _softmax_one(logits: np.ndarray, i: int) -> float:
    z = logits - logits.max()
    e = np.exp(z)
    return float(e[i] / e.sum())


def empirical_box(
    C: np.ndarray, percentile: float = 0.0, groups: list[np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """UNSOUND scaffolding box: per-concept [percentile, 100-percentile] range
    of observed concept activations C (shape (N, k)). percentile=0 is min/max.

    For concepts in a one-hot `group`, the per-coordinate empirical bound is
    replaced by the trivial [0, 1]. A per-coordinate bound fit independently
    of the group's joint simplex constraint (sum_{i in group} c_i = 1) is not
    just unsound but can be actively INFEASIBLE at test time: e.g. if group
    member i is fixed (in E) at 0.999 on some test instance, the remaining
    budget for the other members is 0.001, which can fall below their
    empirically-fit *lower* bounds (nonzero because some other training
    instance had that member more active) -- oracle() would then raise
    ValueError on a perfectly valid instance. [0, 1] bounds are always
    feasible with the simplex constraint, so the group structure alone
    carries the (still not sound, but at least non-crashing) restriction.

    Returns (l, u), each shape (k,).
    """
    if percentile <= 0:
        l, u = C.min(axis=0), C.max(axis=0)
    else:
        l = np.percentile(C, percentile, axis=0)
        u = np.percentile(C, 100 - percentile, axis=0)
    for g in groups or []:
        l[g] = 0.0
        u[g] = 1.0
    return l, u
