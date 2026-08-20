"""TrainedCBM: what certify/oracle/heuristics need from any linear CBM,
however it was trained. Duck-typed, no Protocol -- a new adapter just has to
expose .W/.b, .concept_groups, .concepts(z), .predict(c), .predict_batch(C).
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
