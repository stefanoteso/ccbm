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
