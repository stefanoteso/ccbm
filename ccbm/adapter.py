"""TrainedCBM: the minimal interface certify.py/oracle.py/heuristics.py need
from *any* linear CBM, regardless of how it was trained (CUB or CelebA, real
backbone or ground-truth concepts).

Required attributes/methods, by convention (no formal Protocol class -- duck
typing keeps this simple, and future adapters for LF-CBM/VLG-CBM just need to
expose the same shape):
    .W, .b             -- linear inference layer, W: (m, k), b: (m,)
    .concept_groups    -- list[np.ndarray] of one-hot concept index groups (or [])
    .concepts(z)       -- backbone feature(s) -> concept logits, (k,) or (N, k)
    .predict(c)        -- concept logits -> predicted class index
    .predict_batch(C)  -- batched concept logits (N, k) -> class indices (N,)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ccbm.model import ConceptProbe


@dataclass
class TrainedCBM:
    concept_probe: ConceptProbe
    W: np.ndarray  # (m, k)
    b: np.ndarray  # (m,)
    concept_groups: list[np.ndarray] = field(default_factory=list)
    class_names: list[str] = field(default_factory=list)
    attribute_names: list[str] = field(default_factory=list)

    def concepts(self, z: np.ndarray) -> np.ndarray:
        return self.concept_probe.logits(z)

    def predict(self, c: np.ndarray) -> int:
        return int(np.argmax(self.W @ c + self.b))

    def predict_batch(self, C: np.ndarray) -> np.ndarray:
        return np.argmax(C @ self.W.T + self.b, axis=1)


# Back-compat: models cached under models/*_backbone_full/ before the rename
# were pickled as ccbm.adapter.TrainedCUBCBM; this alias lets them unpickle.
# Removable after the next full retrain (train.py --backbone --refit).
TrainedCUBCBM = TrainedCBM
