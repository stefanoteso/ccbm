"""Inference-time heuristic explanation strategies (paper Sec 4).

Each returns the set of the k selected concept indices for one instance.

CAVEAT (flagged by code review): these rank concepts by raw value of `c`,
which is fine while all concepts share one scale (e.g. CUB, where every
concept is grouped and hence a [0,1] probability -- see
ccbm.model.ConceptProbe). If a future adapter mixes ungrouped logit-scale
concepts with grouped [0,1]-probability concepts, ranking them against each
other by raw magnitude is not meaningful; a scale-aware ranking (e.g.
sigmoid the logits first) would be needed then.
"""

from __future__ import annotations

import numpy as np


def topk_activation(c: np.ndarray, k: int) -> frozenset[int]:
    """E = argtop_k {c_i} -- the k most active concepts."""
    return frozenset(np.argsort(-c)[:k].tolist())


def topk_weight(w_y: np.ndarray, k: int) -> frozenset[int]:
    """E = argtop_k {|w_i|} -- the k concepts with largest-magnitude weight
    for the predicted class."""
    return frozenset(np.argsort(-np.abs(w_y))[:k].tolist())


def topk_product(c: np.ndarray, w_y: np.ndarray, k: int) -> frozenset[int]:
    """E = argtop_k {|c_i . w_i|} -- the k concepts contributing most to the
    predicted class's logit."""
    return frozenset(np.argsort(-np.abs(c * w_y))[:k].tolist())
