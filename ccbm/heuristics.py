"""Inference-time heuristic explanations (paper Sec 4): the k selected
concept indices for one instance.

topk_activation ranks by raw `c`, which is only meaningful when the concepts
share a scale -- true for probabilities, and for the VLM regime's cosine
similarities, but not for raw logits.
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
