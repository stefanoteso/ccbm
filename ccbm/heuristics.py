"""Inference-time heuristic explanations (paper Sec 4): the k selected
concept indices for one instance.

Ranking by raw `c` is meaningful because every concept is a [0, 1]
probability, so there is no mixed-scale caveat.
"""

from __future__ import annotations

import numpy as np


def topk_activation(c: np.ndarray, k: int) -> frozenset[int]:
    """E = argtop_k {c_i} -- the k most active concepts."""
    return frozenset(np.argsort(-c)[:k].tolist())


def topk_weight(w_y: np.ndarray, k: int) -> frozenset[int]:
    """E = argtop_k {|w_i|}, largest-magnitude weight for the predicted class."""
    return frozenset(np.argsort(-np.abs(w_y))[:k].tolist())


def topk_product(c: np.ndarray, w_y: np.ndarray, k: int) -> frozenset[int]:
    """E = argtop_k {|c_i . w_i|}, largest contribution to the predicted logit."""
    return frozenset(np.argsort(-np.abs(c * w_y))[:k].tolist())
