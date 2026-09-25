"""Does modeling concepts as bounded probabilities (vs. unbounded logits)
cost concept/label F1? Appendix support for kstar_cdf.py's "prob" solution
to Prop 1.

Dense inference layer ONLY: sparse lambdas are calibrated independently per
representation, so prob/logit would land at different footprints and
confound representation with sparsity. Dense is the one setting where both
sides are matched -- same penalty, same lambda, full footprint.

Concept F1 is evaluated on PROBABILITIES, not the unbounded activations the
inference layer is fit on: ConceptProbe.logits() is elementwise sigmoid
regardless of grouping, so "logit" (the independent probe's own
probabilities) is directly comparable to "prob". For CelebA, which has no
groups, the two probes are the same object and the comparison degenerates by
construction.

Output: results/prob_vs_logit.{csv,tex}. Skips a dataset already written
unless --refit, which also refits its (cheap, dense-only) inference layers.

Usage:
    uv run python prob_vs_logit.py [dataset ...] [--refit]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Single-threaded BLAS, as in every other script here. Not for parallelism:
# the dense fit on unbounded logits does not converge within max_iter, and a
# multi-threaded reduction reorders its float summations enough to move the
# reported F1 in the 4th decimal depending on core count.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from ccbm.cdf import DENSE_LAM, fit_cache_path, load_or_fit
from ccbm.experiments import load_test_features_and_labels
from ccbm.features import feature_path, load_features
from ccbm.tables import build_rows, concept_micro_f1, micro_f1, write_csv, write_tex
from ccbm.data import DATASETS
from kstar_cdf import REGIME, cert_geometry, load_probes, repr_matrices

_CSV_PATH = Path("results/prob_vs_logit.csv")
_TEX_PATH = Path("results/prob_vs_logit.tex")
_CSV_FIELDS = ["dataset", "repr", "concept_f1", "label_f1"]
_REPRS = ("prob", "logit")


def run_dataset(key: str, refit: bool) -> list[dict]:
    ds = DATASETS[key]
    feat = load_features(feature_path(ds.key))
    is_train, is_test = feat["split"] == 0, feat["split"] == 2
    Z_tr, C_gt_tr = feat["features"][is_train], feat["concept_labels"][is_train]
    y_tr = feat["labels"][is_train].astype(int)
    Z_te, y_te = load_test_features_and_labels(feat)

    # Same probes and prob/logit definitions kstar_cdf.py (Q2) uses, via the
    # same functions -- so this table cannot drift from what Q2 certifies.
    prob_probe, raw_probe = load_probes(ds, Z_tr, C_gt_tr)
    M_tr = repr_matrices(prob_probe, raw_probe, Z_tr)
    M_te = repr_matrices(prob_probe, raw_probe, Z_te)
    real_groups, _box = cert_geometry(ds, raw_probe.k)["prob"]
    probes = {"prob": prob_probe, "logit": raw_probe}

    rows = []
    for repr_name in _REPRS:
        cf1 = concept_micro_f1(
            feat["concept_labels"][is_test], probes[repr_name].logits(Z_te), real_groups
        )
        W, b = load_or_fit(
            "dense", M_tr[repr_name], y_tr, DENSE_LAM,
            fit_cache_path(REGIME, ds.key, repr_name, "dense"), refit=refit,
        )
        lf1 = micro_f1(y_te, np.argmax(M_te[repr_name] @ W.T + b, axis=1))
        rows.append({"dataset": ds.key, "repr": repr_name,
                     "concept_f1": cf1, "label_f1": lf1})
        print(f"[{ds.key}/{repr_name}/dense] concept_f1={cf1:.4f} label_f1={lf1:.4f}")
    return rows


def _tex_lines(rows: list[dict]) -> list[str]:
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
    for key, ds in DATASETS.items():
        d = by_dataset.get(key)
        if not d or not all(r in d for r in _REPRS):
            continue
        lines.append(
            f"    {ds.display} & {d['prob']['concept_f1']:.3f} & {d['logit']['concept_f1']:.3f} "
            f"& {d['prob']['label_f1']:.3f} & {d['logit']['label_f1']:.3f} \\\\"
        )
    return lines + [r"    \bottomrule", r"\end{tabular}"]


def main() -> None:
    args = sys.argv[1:]
    refit = "--refit" in args
    requested = [a for a in args if a != "--refit"] or list(DATASETS)
    rows = build_rows(_CSV_PATH, DATASETS, requested, refit,
                      lambda key: run_dataset(key, refit))
    write_csv(_CSV_PATH, _CSV_FIELDS, rows)
    write_tex(_TEX_PATH, _tex_lines(rows))


if __name__ == "__main__":
    main()
