"""Weak-supervision concept representation for train.py's --vlm-vocab regime:
score_concepts.py's zero-shot CLIP similarities, calibrated into [0,1] so the
usual oracle machinery applies.

Nothing is FIT here -- the scores are already a deterministic function of the
frozen embedding. The only choice is the mapping into [0,1]: a per-concept
train-split min/max rescale, CLIPPED so a test score outside the train range
still lands in bounds. Soundness must not depend on test matching train.

Deliberately ungrouped, like the real VLM-CBM vocabularies: no simplex
structure anywhere to constrain the adversary.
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
        """Deliberately unsupported -- fail loudly rather than silently."""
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
