"""Weak-supervision (VLM-CBM-style) concept representation for train.py's
--vlm-vocab regime: zero-shot CLIP cosine-similarity scores (score_concepts.py),
calibrated into [0,1] so the oracle/certify machinery (which assumes a [0,1]
box everywhere else) still applies to them.

No probe is FIT here in the sklearn sense: the "concept prediction" is
already exactly what score_concepts.py saved (image-embedding . text-
embedding, a deterministic function of the frozen CLIP embedding shared with
every other --backbone regime). The only free choice is how to map those
raw, narrow-band (empirically ~0.15-0.35) cosine similarities into [0,1]: a
per-concept train-split min/max rescale, CLIPPED (not just rescaled) so a
test-time score outside the train-observed range still lands in [0,1]
rather than silently violating the bound -- soundness must not depend on the
test distribution matching train.

This regime is deliberately ungrouped (no one-hot structure at all): VLM-CBM
concept vocabularies (LF-CBM/VLG-CBM) are characteristically ungrouped, which
is the point of this experiment (MESSAGE.md's Q3) -- the cleanest stress test
of the Prop 2 trap, since there's no simplex structure left anywhere to
constrain the adversary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WeakConceptProbe:
    """Calibration-only: holds the concept vocabulary and the per-concept
    [lo, hi] train-split range used to rescale+clip raw CLIP scores into
    [0,1]. Deliberately does NOT recompute scores from a fresh image the way
    ccbm.model.ConceptProbe does (that would need the vocabulary's CLIP text
    embeddings, which score_concepts.py doesn't save -- this regime only
    ever consumes its already-precomputed score matrix, at both train and
    sweep time)."""

    concepts: list[str]
    lo: np.ndarray  # (k,) train-split min raw cosine similarity, per concept
    hi: np.ndarray  # (k,) train-split max raw cosine similarity, per concept

    @property
    def k(self) -> int:
        return len(self.concepts)

    def calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        """raw_scores: (n, k) or (k,) CLIP cosine similarities -> [0,1],
        clipped so a test-time score outside the train-observed [lo, hi]
        still lands in bounds instead of breaking the box guarantee."""
        span = np.maximum(self.hi - self.lo, 1e-6)  # guards a constant column
        return np.clip((raw_scores - self.lo) / span, 0.0, 1.0)

    def logits(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "WeakConceptProbe was calibrated from score_concepts.py's precomputed "
            "scores, not fit from CLIP features -- it cannot score a new image "
            "without the vocabulary's CLIP text embeddings, which score_concepts.py "
            "doesn't currently save. Use .calibrate() on an already-computed score "
            "matrix instead."
        )


def fit_weak_probe(scores_tr: np.ndarray, concepts: list[str]) -> WeakConceptProbe:
    """Calibration, not fitting: lo/hi are the train-split empirical min/max
    of the raw (pre-rescale) cosine-similarity scores."""
    lo, hi = scores_tr.min(axis=0), scores_tr.max(axis=0)
    return WeakConceptProbe(concepts=list(concepts), lo=lo, hi=hi)
