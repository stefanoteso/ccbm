"""Does modeling concepts as bounded (grouped-softmax or independent-sigmoid)
probabilities cost label/concept accuracy or training data-fit, relative to
unbounded independent logits, under sequential training? Appendix support
for the claim in kstar_cdf.py's "prob" solution to Prop 2's exact-zero trap
(concepts-as-probabilities bounds the adversary's C*, at a potential accuracy
cost we need to rule out).

Two independent questions, reported separately:

  * Concept accuracy: grouped (softmax-fit, respects the dataset's real
    one-hot attribute categories) vs. independent (sigmoid-fit per concept,
    groups=[]) probes, evaluated categorically -- one score per concept
    VARIABLE (argmax within each real attribute group; plain 0.5-threshold
    for standalone attributes), not per raw activation column. Depends only
    on the concept probe, not on the inference layer's sparsity -- reported
    once per (dataset, repr). For CelebA, which has no real attribute groups
    at all, "prob" and "logit" reduce to the identical independent-sigmoid
    evaluation by construction (sigmoid is monotone, threshold 0.5 <=>
    logit 0) -- not evidence either way, just reported for completeness.

  * Label accuracy/F1 and train NLL (the "data fit" question): computed from
    the SAME (dataset, repr, sparsity) inference-layer configs as
    kstar_cdf.py -- imported from there directly (not duplicated) so the
    calibrated lambdas can't drift between the two scripts. Reuses cached
    models/*_backbone/*.pkl for "prob"; fits "logit" fresh (not cached,
    matching kstar_cdf.py's own behavior).

Output: results/prob_vs_logit.csv, one row per (dataset, repr, sparsity).
Skips a dataset already fully written unless --refit is passed.

Usage:
    uv run python prob_vs_logit.py [dataset ...] [--refit]
    WORKERS=64 uv run python prob_vs_logit.py cub   # BLAS threads for the fits
"""

from __future__ import annotations

import csv
import os
import pickle
import sys
from pathlib import Path

_WORKERS = os.environ.get("WORKERS", "10")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _WORKERS)

import numpy as np

from ccbm.data import DATASETS
from ccbm.experiments import load_test_features_and_labels
from ccbm.features import feature_path, load_features
from ccbm.model import fit_concept_probe, label_f1
from kstar_cdf import _DATASETS

_OUT_PATH = Path("results/prob_vs_logit.csv")
_CSV_FIELDS = [
    "dataset", "repr", "sparsity", "lam",
    "concept_acc", "train_nll", "label_acc", "label_f1",
]


def _hard_by_groups(probs: np.ndarray, groups: list[np.ndarray], ungrouped_idx: np.ndarray) -> np.ndarray:
    """(N, k) one-hot-per-group / thresholded-per-standalone-attribute hard
    predictions, matching ConceptProbe.hard_labels' convention but usable on
    ANY probability matrix against an EXTERNAL group structure (needed to
    evaluate the independent probe's per-concept sigmoids categorically,
    since that probe's own .groups is empty)."""
    hard = np.zeros_like(probs)
    if ungrouped_idx.size:
        hard[:, ungrouped_idx] = (probs[:, ungrouped_idx] > 0.5).astype(float)
    for g in groups:
        winner = g[np.argmax(probs[:, g], axis=1)]
        hard[np.arange(probs.shape[0]), winner] = 1.0
    return hard


def _concept_accuracy(
    C_true: np.ndarray, hard: np.ndarray, groups: list[np.ndarray], ungrouped_idx: np.ndarray
) -> float:
    """Macro-average accuracy over concept VARIABLES: one score per one-hot
    group (categorical argmax-agreement) plus one score per standalone
    attribute (binary agreement) -- mirrors ccbm.model.concept_f1_categorical's
    per-variable convention but for plain accuracy instead of F1."""
    scores = []
    for g in groups:
        true_local = np.argmax(C_true[:, g], axis=1)
        pred_local = np.argmax(hard[:, g], axis=1)
        scores.append(float(np.mean(true_local == pred_local)))
    for i in ungrouped_idx:
        scores.append(float(np.mean(C_true[:, i] == hard[:, i])))
    return float(np.mean(scores)) if scores else float("nan")


def _mean_nll(C: np.ndarray, y: np.ndarray, W: np.ndarray, b: np.ndarray) -> float:
    Z = C @ W.T + b
    Z = Z - Z.max(axis=1, keepdims=True)
    log_probs = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    return float(-np.mean(log_probs[np.arange(len(y)), y]))


def run_dataset(ds, refit: bool = False) -> list[dict]:
    feat = load_features(feature_path(ds.key))
    is_train = feat["split"] == 0
    is_test = feat["split"] == 2
    Z_tr = feat["features"][is_train]
    C_gt_tr = feat["concept_labels"][is_train]
    C_gt_te = feat["concept_labels"][is_test]
    y_tr = feat["labels"][is_train].astype(int)
    Z_te, y_te = load_test_features_and_labels(feat)

    with open(ds.model_dir / "_probe.pkl", "rb") as f:
        prob_probe = pickle.load(f)

    if ds.has_real_groups:
        loader, default_root = DATASETS[ds.key]
        real_groups = loader(default_root).attribute_groups
        grouped_mask = np.zeros(C_gt_tr.shape[1], dtype=bool)
        for g in real_groups:
            grouped_mask[g] = True
        ungrouped_idx = np.nonzero(~grouped_mask)[0]

        independent_probe_path = ds.model_dir / "_probe_independent.pkl"
        if independent_probe_path.exists():
            with open(independent_probe_path, "rb") as f:
                logit_probe = pickle.load(f)
        else:
            print(f"  [{ds.key}] fitting independent (groups=[]) concept probe...")
            logit_probe = fit_concept_probe(Z_tr, C_gt_tr, groups=[])
            with open(independent_probe_path, "wb") as f:
                pickle.dump(logit_probe, f)

        reprs = {
            "prob": (prob_probe.logits(Z_tr), prob_probe.logits(Z_te), real_groups, ungrouped_idx),
            "logit": (logit_probe.raw_activations(Z_tr), logit_probe.raw_activations(Z_te), real_groups, ungrouped_idx),
        }
        # concept accuracy is evaluated on PROBABILITIES (bounded [0,1]), not
        # the unbounded raw_activations used for the inference-layer fit --
        # the independent probe's .logits() is elementwise sigmoid regardless
        # of grouping, so this is directly comparable to prob_probe.logits().
        concept_probs = {"prob": prob_probe.logits(Z_te), "logit": logit_probe.logits(Z_te)}
    else:
        # CelebA: no real attribute groups at all -- both reprs are the same
        # independent-sigmoid probe, "logit" being its raw (unbounded) scores.
        real_groups, ungrouped_idx = [], np.arange(C_gt_tr.shape[1])
        reprs = {
            "prob": (prob_probe.logits(Z_tr), prob_probe.logits(Z_te), [], ungrouped_idx),
            "logit": (prob_probe.raw_activations(Z_tr), prob_probe.raw_activations(Z_te), [], ungrouped_idx),
        }
        concept_probs = {"prob": prob_probe.logits(Z_te), "logit": prob_probe.logits(Z_te)}

    concept_acc = {
        repr_name: _concept_accuracy(
            C_gt_te, _hard_by_groups(probs, real_groups, ungrouped_idx), real_groups, ungrouped_idx
        )
        for repr_name, probs in concept_probs.items()
    }

    rows = []
    for repr_name, (C_tr, C_te, _, _) in reprs.items():
        for cfg in ds.sparsity_configs:
            lam = cfg.lam_prob if repr_name == "prob" else cfg.lam_logit
            cached_path = ds.model_dir / cfg.cached_name
            if repr_name == "prob" and cached_path.exists():
                with open(cached_path, "rb") as f:
                    model = pickle.load(f)
                W, b = model.W, model.b
            else:
                print(f"[{ds.key}/{repr_name}/{cfg.name}] fitting (lam={lam})...")
                W, b = cfg.fit_fn(C_tr, y_tr, lam)

            y_hat_te = np.argmax(C_te @ W.T + b, axis=1)
            rows.append({
                "dataset": ds.key,
                "repr": repr_name,
                "sparsity": cfg.name,
                "lam": lam,
                "concept_acc": concept_acc[repr_name],
                "train_nll": _mean_nll(C_tr, y_tr, W, b),
                "label_acc": float(np.mean(y_hat_te == y_te)),
                "label_f1": label_f1(y_te, y_hat_te),
            })
            print(f"[{ds.key}/{repr_name}/{cfg.name}] "
                  f"concept_acc={concept_acc[repr_name]:.4f} "
                  f"label_acc={rows[-1]['label_acc']:.4f} "
                  f"train_nll={rows[-1]['train_nll']:.4f}")
    return rows


def main() -> None:
    args = sys.argv[1:]
    refit = "--refit" in args
    requested = [a for a in args if a != "--refit"] or list(_DATASETS)

    existing_rows: list[dict] = []
    done_datasets: set[str] = set()
    if _OUT_PATH.exists() and not refit:
        with open(_OUT_PATH, newline="") as f:
            existing_rows = list(csv.DictReader(f))
        done_datasets = {r["dataset"] for r in existing_rows}

    all_rows = [r for r in existing_rows if r["dataset"] not in requested or r["dataset"] in done_datasets]
    for key in requested:
        if key not in _DATASETS:
            raise SystemExit(f"unknown dataset {key!r}; choices: {list(_DATASETS)}")
        if key in done_datasets and not refit:
            print(f"=== {key} already in {_OUT_PATH}, skipping (pass --refit to recompute) ===")
            continue
        print(f"=== {key} ===")
        all_rows = [r for r in all_rows if r["dataset"] != key]
        all_rows.extend(run_dataset(_DATASETS[key], refit=refit))

    _OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"wrote {_OUT_PATH}")


if __name__ == "__main__":
    main()
