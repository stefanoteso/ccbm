"""Does modeling concepts as bounded (grouped-softmax or independent-sigmoid)
probabilities cost concept/label F1, relative to unbounded independent
logits, under sequential training? Appendix support for the claim in
kstar_cdf.py's "prob" solution to Prop 2's exact-zero trap (concepts-as-
probabilities bounds the adversary's C*, at a potential accuracy cost we
need to rule out).

Dense inference layer ONLY (lam=1.0, ccbm.model.fit_inference_layer's
default, the same fixed weak L2 every other dense cell in this repo uses).
The sparse configs are deliberately out of scope: their lambdas are each
calibrated independently against their own dense fit's F1
(calibrate_cdf_lambdas.py), so prob and logit land at DIFFERENT footprints and
an accuracy comparison across them would confound the representation with the
sparsity level. Dense is the one setting where both sides are unambiguously
matched -- same penalty, same lambda, full footprint.

Two metrics, both MICRO-averaged (pooled TP/FP/FN, not averaged per-concept-
variable or per-class):

  * Concept F1: pooled across every one-hot column -- both the individual
    columns of a real attribute group (e.g. all of CUB's "has_bill_shape::*")
    and standalone/ungrouped binary attributes -- via ConceptProbe-style hard
    labels (argmax within each real group; 0.5-threshold for standalone
    attributes) against the ground-truth multi-hot concept matrix. Depends
    only on the concept probe, not on the inference layer -- one score per
    (dataset, repr). For CelebA, which has no real attribute groups at all,
    "prob" and "logit" reduce to the identical independent-sigmoid
    evaluation by construction (sigmoid is monotone, threshold 0.5 <=>
    logit 0) -- not evidence either way, just reported for completeness.

  * Label F1: pooled across all m classes on the dense inference layer's test
    predictions. For single-label multiclass, micro-F1 = micro-precision =
    micro-recall = accuracy; still routed through sklearn's average="micro"
    for the fewer-than-observed-classes edge case rather than assuming the
    identity holds exactly.

Output: results/prob_vs_logit.csv (one row per (dataset, repr)) and
results/prob_vs_logit.tex (the same data as a booktabs table). Skips a
dataset already fully written unless --refit is passed.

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
from sklearn.metrics import f1_score

from ccbm.experiments import load_test_features_and_labels
from ccbm.features import feature_path, load_features
from ccbm.cdf import DENSE_LAM, PENALTIES
from kstar_cdf import _DATASETS, cert_geometry, load_probes, repr_matrices

_CSV_PATH = Path("results/prob_vs_logit.csv")
_TEX_PATH = Path("results/prob_vs_logit.tex")
_CSV_FIELDS = ["dataset", "repr", "concept_f1", "label_f1"]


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


def run_dataset(ds, refit: bool = False) -> list[dict]:
    feat = load_features(feature_path(ds.key))
    is_train = feat["split"] == 0
    is_test = feat["split"] == 2
    Z_tr = feat["features"][is_train]
    C_gt_tr = feat["concept_labels"][is_train]
    C_gt_te = feat["concept_labels"][is_test]
    y_tr = feat["labels"][is_train].astype(int)
    Z_te, y_te = load_test_features_and_labels(feat)

    # Same probe loading/fitting and prob/logit definitions kstar_cdf.py (Q2)
    # uses, via the same functions -- so this appendix table cannot silently
    # drift from what Q2 actually certifies.
    prob_probe, raw_probe = load_probes(ds, Z_tr, C_gt_tr)
    M_tr, M_te = repr_matrices(prob_probe, raw_probe, Z_tr), repr_matrices(prob_probe, raw_probe, Z_te)
    reprs = {"prob": (M_tr["prob"], M_te["prob"]), "logit": (M_tr["logit"], M_te["logit"])}

    real_groups, _box = cert_geometry(ds, raw_probe.k)["prob"]
    grouped_mask = np.zeros(C_gt_tr.shape[1], dtype=bool)
    for g in real_groups:
        grouped_mask[g] = True
    ungrouped_idx = np.nonzero(~grouped_mask)[0]

    # concept F1 is evaluated on PROBABILITIES (bounded [0,1]), not the
    # unbounded raw_activations used for the inference-layer fit -- .logits()
    # is elementwise sigmoid regardless of grouping, so "logit" (raw_probe's
    # own probabilities) is directly comparable to "prob". For CelebA,
    # raw_probe IS prob_probe (see load_probes), so the two reduce to the
    # identical evaluation by construction.
    concept_probs = {"prob": prob_probe.logits(Z_te), "logit": raw_probe.logits(Z_te)}

    concept_f1 = {
        repr_name: float(f1_score(
            C_gt_te, _hard_by_groups(probs, real_groups, ungrouped_idx),
            average="micro", zero_division=0,
        ))
        for repr_name, probs in concept_probs.items()
    }

    rows = []
    for repr_name, (C_tr, C_te) in reprs.items():
        lam = DENSE_LAM
        cached_path = ds.model_dir / ds.cached_dense
        if repr_name == "prob" and cached_path.exists():
            with open(cached_path, "rb") as f:
                model = pickle.load(f)
            W, b = model.W, model.b
        else:
            print(f"[{ds.key}/{repr_name}/dense] fitting (lam={lam})...")
            W, b = PENALTIES["dense"](C_tr, y_tr, lam)

        y_hat_te = np.argmax(C_te @ W.T + b, axis=1)
        label_f1 = float(f1_score(y_te, y_hat_te, average="micro", zero_division=0))
        rows.append({
            "dataset": ds.key,
            "repr": repr_name,
            "concept_f1": concept_f1[repr_name],
            "label_f1": label_f1,
        })
        print(f"[{ds.key}/{repr_name}/dense] concept_f1={concept_f1[repr_name]:.4f} label_f1={label_f1:.4f}")
    return rows


def _write_tex(rows: list[dict]) -> None:
    by_dataset: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_dataset.setdefault(r["dataset"], {})[r["repr"]] = r

    lines = [
        r"\begin{tabular}{lrrrr}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{\sc Concept $F_1$ (micro)} & \multicolumn{2}{c}{\sc Label $F_1$ (micro)} \\",
        r"    \cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"    {\sc Dataset} & {\sc prob} & {\sc logit} & {\sc prob} & {\sc logit} \\",
        r"    \midrule",
    ]
    for key in _DATASETS:
        if key not in by_dataset:
            continue
        display = _DATASETS[key].display
        d = by_dataset[key]
        lines.append(
            f"    {display} & {d['prob']['concept_f1']:.3f} & {d['logit']['concept_f1']:.3f} "
            f"& {d['prob']['label_f1']:.3f} & {d['logit']['label_f1']:.3f} \\\\"
        )
    lines += [r"    \bottomrule", r"\end{tabular}"]

    _TEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    _TEX_PATH.write_text("\n".join(lines) + "\n")
    print(f"wrote {_TEX_PATH}")


def main() -> None:
    args = sys.argv[1:]
    refit = "--refit" in args
    requested = [a for a in args if a != "--refit"] or list(_DATASETS)

    existing_rows: list[dict] = []
    done_datasets: set[str] = set()
    if _CSV_PATH.exists() and not refit:
        with open(_CSV_PATH, newline="") as f:
            existing_rows = list(csv.DictReader(f))
        done_datasets = {r["dataset"] for r in existing_rows}

    all_rows = [r for r in existing_rows if r["dataset"] not in requested or r["dataset"] in done_datasets]
    for key in requested:
        if key not in _DATASETS:
            raise SystemExit(f"unknown dataset {key!r}; choices: {list(_DATASETS)}")
        if key in done_datasets and not refit:
            print(f"=== {key} already in {_CSV_PATH}, skipping (pass --refit to recompute) ===")
            continue
        print(f"=== {key} ===")
        all_rows = [r for r in all_rows if r["dataset"] != key]
        all_rows.extend(run_dataset(_DATASETS[key], refit=refit))

    # numeric fields survive the CSV round-trip as strings when reloaded from
    # existing_rows above; cast back before writing the .tex table's {:.3f}s.
    for r in all_rows:
        r["concept_f1"] = float(r["concept_f1"])
        r["label_f1"] = float(r["label_f1"])

    _CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"wrote {_CSV_PATH}")

    _write_tex(all_rows)


if __name__ == "__main__":
    main()
