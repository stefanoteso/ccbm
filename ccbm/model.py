"""Concept probe and inference layer, both linear and fit with sklearn on
frozen (cached) backbone features. No deep-learning framework needed here.

Concept representation is uniform: every concept is a probability in [0, 1],
matching ccbm.oracle's certificate (a box on ungrouped concepts, a
probability simplex on each one-hot group):
  - ungrouped concepts are sigmoid(logit) -- an independent probability per
    concept, box-constrained to [0, 1];
  - each one-hot group (e.g. CUB's "has_bill_shape::*") is fit as a single
    multinomial (softmax) classifier over the group's members, so its
    predicted values are probabilities that sum to 1 across the group by
    construction -- consistent with the oracle's simplex constraint on the
    *same* quantity for both observed and counterfactual values.
Both representations are bounded and match what the observed c and the
counterfactual c' are constrained to, so the inference layer W is trained
and queried on the same probability-valued features throughout, rather than
a mix of raw logits (ungrouped) and probabilities (grouped).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


@dataclass
class ConceptProbe:
    k: int
    ungrouped_idx: np.ndarray  # (k_ungrouped,)
    W_ungrouped: np.ndarray  # (k_ungrouped, d)
    b_ungrouped: np.ndarray  # (k_ungrouped,)
    groups: list[np.ndarray] = field(default_factory=list)
    group_classifiers: list[LogisticRegression | None] = field(default_factory=list)

    def logits(self, Z: np.ndarray) -> np.ndarray:
        """Returns (k,) for a single instance or (N, k) for a batch: sigmoid
        probabilities at ungrouped indices, softmax probabilities (summing to
        1 within each group) at grouped indices. Name kept for backward
        compatibility (callers/tests refer to it throughout); it has returned
        probabilities, not raw logits, since both branches were unified."""
        Z2d = Z[None, :] if Z.ndim == 1 else Z
        out = np.zeros((Z2d.shape[0], self.k), dtype=np.float64)
        if self.ungrouped_idx.size:
            affine = Z2d @ self.W_ungrouped.T + self.b_ungrouped
            out[:, self.ungrouped_idx] = 1.0 / (1.0 + np.exp(-affine))
        for group_idx, clf in zip(self.groups, self.group_classifiers):
            if clf is None:
                # degenerate single-member "group": always fully active.
                out[:, group_idx] = 1.0
                continue
            proba = clf.predict_proba(
                Z2d
            )  # (n, len(clf.classes_)), classes_ subset of 0..len(group_idx)-1
            out[:, group_idx[clf.classes_]] = proba
        return out[0] if Z.ndim == 1 else out

    def raw_activations(self, Z: np.ndarray) -> np.ndarray:
        """Like .logits() but returns the raw pre-squashing affine scores
        instead of sigmoid/softmax probabilities: unbounded logits for
        ungrouped concepts, unbounded per-class decision-function scores for
        grouped ones. Same underlying probe as .logits(); used for the
        "concepts as logits" ablation (Prop 2 trap), paired with an
        unbounded box instead of [0, 1] when checking universal weak-CAXp
        validity, so the whole pipeline -- inference-layer fit and
        certification alike -- sees unbounded values instead of squashed
        ones."""
        Z2d = Z[None, :] if Z.ndim == 1 else Z
        out = np.zeros((Z2d.shape[0], self.k), dtype=np.float64)
        if self.ungrouped_idx.size:
            out[:, self.ungrouped_idx] = Z2d @ self.W_ungrouped.T + self.b_ungrouped
        for group_idx, clf in zip(self.groups, self.group_classifiers):
            if clf is None:
                out[:, group_idx] = 20.0
                continue
            if isinstance(clf, _ConstantGroupClassifier):
                out[:, group_idx] = -20.0
                out[:, group_idx[clf.classes_[0]]] = 20.0
                continue
            scores = clf.decision_function(Z2d)
            if scores.ndim == 1:  # binary: single score, positive -> classes_[1]
                out[:, group_idx[clf.classes_[0]]] = -scores
                out[:, group_idx[clf.classes_[1]]] = scores
            else:
                out[:, group_idx[clf.classes_]] = scores
        return out[0] if Z.ndim == 1 else out

    def hard_labels(self, Z: np.ndarray) -> np.ndarray:
        """(N, k) binary array for F1 evaluation: probability > 0.5 for
        ungrouped concepts, argmax-is-1-rest-0 within each group."""
        c = self.logits(Z)
        hard = np.zeros_like(c)
        if self.ungrouped_idx.size:
            hard[:, self.ungrouped_idx] = (c[:, self.ungrouped_idx] > 0.5).astype(float)
        for group_idx in self.groups:
            winner = group_idx[np.argmax(c[:, group_idx], axis=1)]
            hard[np.arange(c.shape[0]), winner] = 1.0
        return hard


def fit_concept_probe(
    Z_train: np.ndarray,
    C_train: np.ndarray,
    groups: list[np.ndarray] | None = None,
    max_iter: int = 2000,
    verbose: bool = True,
) -> ConceptProbe:
    """Fits one independent logistic-regression probe per ungrouped concept,
    and one multinomial (softmax) classifier per one-hot group."""
    k = C_train.shape[1]
    groups = groups or []
    grouped_mask = np.zeros(k, dtype=bool)
    for g in groups:
        grouped_mask[g] = True
    ungrouped_idx = np.nonzero(~grouped_mask)[0]

    W = np.zeros((ungrouped_idx.size, Z_train.shape[1]), dtype=np.float64)
    b = np.zeros(ungrouped_idx.size, dtype=np.float64)
    for row, j in enumerate(ungrouped_idx):
        if verbose and (row % 20 == 0 or row == ungrouped_idx.size - 1):
            print(
                f"  concept probe: ungrouped concept {row + 1}/{ungrouped_idx.size}",
                flush=True,
            )
        col = C_train[:, j]
        if len(np.unique(col)) < 2:
            b[row] = 20.0 if col[0] > 0 else -20.0
            continue
        clf = LogisticRegression(max_iter=max_iter)
        clf.fit(Z_train, col)
        W[row] = clf.coef_[0]
        b[row] = clf.intercept_[0]

    group_classifiers: list[LogisticRegression | None] = []
    for gi, g in enumerate(groups):
        if verbose:
            print(
                f"  concept probe: group {gi + 1}/{len(groups)} ({g.size} members)",
                flush=True,
            )
        if g.size < 2:
            group_classifiers.append(None)
            continue
        local_target = np.argmax(C_train[:, g], axis=1)  # 0..len(g)-1
        if len(np.unique(local_target)) < 2:
            # every training example picked the same group member: a plain
            # constant classifier (still fit, to keep the predict_proba
            # interface uniform) -- LogisticRegression needs >=2 classes, so
            # fall back to None (handled as "always active" is wrong here;
            # instead treat as a one-class probe returning 1.0 on that class).
            clf = _ConstantGroupClassifier(int(np.unique(local_target)[0]))
        else:
            clf = LogisticRegression(max_iter=max_iter)
            clf.fit(Z_train, local_target)
        group_classifiers.append(clf)

    return ConceptProbe(
        k=k,
        ungrouped_idx=ungrouped_idx,
        W_ungrouped=W,
        b_ungrouped=b,
        groups=groups,
        group_classifiers=group_classifiers,
    )


class _ConstantGroupClassifier:
    """Fallback for a group where every training example activates the same
    member: exposes the same predict_proba(Z) -> (N, 1) / classes_ interface
    as sklearn, always predicting that one class with probability 1."""

    def __init__(self, class_idx: int):
        self.classes_ = np.array([class_idx])

    def predict_proba(self, Z: np.ndarray) -> np.ndarray:
        return np.ones((Z.shape[0], 1), dtype=np.float64)


def fit_inference_layer(
    C_train: np.ndarray,
    y_train: np.ndarray,
    sparse: bool = False,
    lam: float = 1.0,
    max_iter: int = 2000,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the (dense or L1-sparse) linear inference layer f: concept
    activations (logits for ungrouped concepts, probabilities for grouped
    ones) -> class.

    `lam` is the regularization STRENGTH (larger = sparser). The dense path
    uses sklearn's L-BFGS (lam passed through as C=1/lam); the sparse (L1)
    path delegates to ccbm.group_lasso.fit_lasso_layer -- the same FISTA
    engine used for group-lasso, with `lam` in that module's native
    strength convention directly (no C=1/lam translation needed there),
    replacing a previous sklearn-SAGA implementation that had no principled
    early-stopping check on this near-separable data and could take a very
    long time to hit max_iter (see ccbm.group_lasso's module docstring).

    Returns (W, b) with W of shape (m, k), b of shape (m,), matching the
    ccbm.certify / ccbm.oracle convention.
    """
    if sparse:
        from ccbm.group_lasso import fit_lasso_layer

        return fit_lasso_layer(C_train, y_train, lam=lam, max_iter=max_iter, verbose=verbose)
    # NOTE: ground-truth (or otherwise near-perfectly class-predictive)
    # concept labels can make classes near-linearly-separable, in which
    # case a very weak penalty (lam near 0, i.e. large C) makes L-BFGS
    # converge extremely slowly chasing an effectively unbounded optimum.
    # Callers fitting a "dense" baseline on such data should pass a
    # moderate lam (e.g. 0.01-1), not one near 0.
    clf = LogisticRegression(
        C=1.0 / lam, solver="lbfgs", max_iter=max_iter, verbose=int(verbose)
    )
    clf.fit(C_train, y_train)
    W, b = clf.coef_, clf.intercept_
    if W.shape[0] == 1:
        # binary sklearn convention returns a single row; expand to the
        # 2-row (m=2) form our certify/oracle code expects.
        W = np.vstack([-W, W])
        b = np.concatenate([-b, b])
    return W, b


def concept_f1(C_true: np.ndarray, C_pred_hard: np.ndarray) -> float:
    """C_pred_hard should come from ConceptProbe.hard_labels, not raw logits/probabilities.

    NOTE: this macro-averages sklearn's per-COLUMN binary F1 over every raw
    activation (e.g. all 312 CUB attribute columns). For one-hot GROUPS this
    over-weights large groups relative to small ones -- a 15-member group
    contributes 15x the terms to the average that a 3-member group does, even
    though both are exactly one categorical concept. Use concept_f1_categorical
    for an average over actual concept VARIABLES instead.
    """
    return float(f1_score(C_true, C_pred_hard, average="macro", zero_division=0))


def concept_f1_categorical(
    C_true: np.ndarray,
    C_pred_hard: np.ndarray,
    groups: list[np.ndarray],
    ungrouped_idx: np.ndarray,
) -> float:
    """Concept-level F1, macro-averaged over actual concept VARIABLES (one
    score per one-hot group -- multiclass F1 over its own members -- plus one
    score per standalone/ungrouped binary attribute), not over raw activation
    columns. This is the "appropriate" F1 for a mix of categorical and binary
    concepts: each concept counts once in the average regardless of how many
    binary columns it's encoded into.

    C_true, C_pred_hard: (N, k) multi-hot ground truth / ConceptProbe.hard_labels
    output (same convention as concept_f1). groups/ungrouped_idx come from the
    fitted ConceptProbe (probe.groups, probe.ungrouped_idx).
    """
    scores = []
    for g in groups:
        true_local = np.argmax(C_true[:, g], axis=1)
        pred_local = np.argmax(C_pred_hard[:, g], axis=1)
        scores.append(
            f1_score(true_local, pred_local, average="macro", zero_division=0)
        )
    for i in ungrouped_idx:
        scores.append(
            f1_score(C_true[:, i], C_pred_hard[:, i], average="binary", zero_division=0)
        )
    return float(np.mean(scores)) if scores else 0.0


def label_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
