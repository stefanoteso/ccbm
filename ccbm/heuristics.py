"""Inference-time heuristic explanation strategies (paper Sec 4).

Each returns the set of the k selected concept indices for one instance.

These rank concepts by raw value of `c`, which is meaningful because every
concept -- grouped or not -- is a [0, 1] probability (ccbm.model.ConceptProbe):
grouped concepts via softmax, ungrouped ones via sigmoid. No mixed-scale
ranking caveat applies.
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
