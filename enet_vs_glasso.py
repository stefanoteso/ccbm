"""Does Group Lasso cost label/concept F1 relative to Elastic Net (or the
unpenalized dense baseline)? Results support for kstar_cdf.py's
dense-vs-enet-vs-glasso comparison (Figure 2).

All three penalties use the SAME "prob" concept probe (only the inference
layer differs). Dense is fit at the fixed DENSE_LAM (no calibration); enet
and glasso each at their own CDF-calibrated lambda from
results/cdf_lambdas.json -- the same (model, lambda) pairs kstar_cdf.py's
plots certify over, so this table cannot drift from what Figure 2 actually
shows. Concept F1 is penalty-independent (same probe either way) and
reported once per dataset.

CelebA is skipped: it has no attribute groups, so Group Lasso collapses to
Lasso there (see kstar_cdf.py's _NO_GLASSO), matching Figure 2's own skip.

Output: results/enet_vs_glasso.{csv,tex}. Skips a dataset already written
unless --refit.

Usage:
    uv run python enet_vs_glasso.py [dataset ...] [--refit]
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

_WORKERS = os.environ.get("WORKERS", "10")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _WORKERS)

import numpy as np
from sklearn.metrics import f1_score

from ccbm.cdf import DENSE_LAM, fit_cache_path, lam_key, load_lambda_cache, load_or_fit
from ccbm.experiments import load_test_features_and_labels
from ccbm.features import feature_path, load_features
from kstar_cdf import REGIME, _DATASETS, cert_geometry, load_probes, repr_matrices
from prob_vs_logit import _hard_by_groups

_CSV_PATH = Path("results/enet_vs_glasso.csv")
_TEX_PATH = Path("results/enet_vs_glasso.tex")
_CSV_FIELDS = ["dataset", "penalty", "concept_f1", "label_f1"]
_PENALTIES = ("dense", "enet", "glasso")
_SKIP = {"celeba"}  # no attribute groups -> glasso collapses to lasso there


def run_dataset(ds, cache: dict) -> list[dict]:
    feat = load_features(feature_path(ds.key))
    is_train = feat["split"] == 0
    is_test = feat["split"] == 2
    Z_tr = feat["features"][is_train]
    C_gt_tr = feat["concept_labels"][is_train]
    C_gt_te = feat["concept_labels"][is_test]
    y_tr = feat["labels"][is_train].astype(int)
    Z_te, y_te = load_test_features_and_labels(feat)

    prob_probe, raw_probe = load_probes(ds, Z_tr, C_gt_tr)
    M_tr, M_te = repr_matrices(prob_probe, raw_probe, Z_tr), repr_matrices(prob_probe, raw_probe, Z_te)
    C_tr, C_te = M_tr["prob"], M_te["prob"]

    real_groups, _box = cert_geometry(ds, raw_probe.k)["prob"]
    grouped_mask = np.zeros(C_gt_tr.shape[1], dtype=bool)
    for g in real_groups:
        grouped_mask[g] = True
    ungrouped_idx = np.nonzero(~grouped_mask)[0]

    # penalty-independent: same probe regardless of how the inference layer
    # is sparsified.
    concept_probs = prob_probe.logits(Z_te)
    concept_f1 = float(f1_score(
        C_gt_te, _hard_by_groups(concept_probs, real_groups, ungrouped_idx),
        average="micro", zero_division=0,
    ))

    rows = []
    for penalty in _PENALTIES:
        if penalty == "dense":
            lam = DENSE_LAM
        else:
            entry = cache.get(lam_key(REGIME, ds.key, "prob", penalty))
            if entry is None:
                print(f"[{ds.key}/{penalty}] no calibrated lambda in results/cdf_lambdas.json "
                      f"-- run calibrate_cdf_lambdas.py backbone; skipping", flush=True)
                continue
            lam = entry["lam"]
        fp = fit_cache_path(REGIME, ds.key, "prob", penalty)
        if fp.exists():
            print(f"[{ds.key}/{penalty}] loading cached fit from {fp}", flush=True)
        else:
            print(f"[{ds.key}/{penalty}] fitting (lam={lam:.6g})...", flush=True)
        W, b = load_or_fit(penalty, C_tr, y_tr, lam, fp)
        y_hat_te = np.argmax(C_te @ W.T + b, axis=1)
        label_f1 = float(f1_score(y_te, y_hat_te, average="micro", zero_division=0))
        rows.append({
            "dataset": ds.key,
            "penalty": penalty,
            "concept_f1": concept_f1,
            "label_f1": label_f1,
        })
        print(f"[{ds.key}/{penalty}] lam={lam:.6g} concept_f1={concept_f1:.4f} "
              f"label_f1={label_f1:.4f}", flush=True)
    return rows


def _write_tex(rows: list[dict]) -> None:
    by_dataset: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_dataset.setdefault(r["dataset"], {})[r["penalty"]] = r

    # Concept F1 is penalty-independent (same probe throughout), so it gets
    # ONE column rather than one per penalty -- tripling an identical number
    # would just be noise.
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"    \toprule",
        r"    & & \multicolumn{3}{c}{\sc Label $F_1$ (micro)} \\",
        r"    \cmidrule(lr){3-5}",
        r"    {\sc Dataset} & {\sc Concept $F_1$} & {\sc dense} & {\sc enet} & {\sc glasso} \\",
        r"    \midrule",
    ]
    for key in _DATASETS:
        if key not in by_dataset or key in _SKIP:
            continue
        display = _DATASETS[key].display
        d = by_dataset[key]
        if not all(p in d for p in _PENALTIES):
            continue
        lines.append(
            f"    {display} & {d['dense']['concept_f1']:.3f} & {d['dense']['label_f1']:.3f} "
            f"& {d['enet']['label_f1']:.3f} & {d['glasso']['label_f1']:.3f} \\\\"
        )
    lines += [r"    \bottomrule", r"\end{tabular}"]

    _TEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    _TEX_PATH.write_text("\n".join(lines) + "\n")
    print(f"wrote {_TEX_PATH}")


def main() -> None:
    args = sys.argv[1:]
    refit = "--refit" in args
    requested = [a for a in args if a != "--refit"] or [k for k in _DATASETS if k not in _SKIP]

    cache = load_lambda_cache()
    existing_rows: list[dict] = []
    done_datasets: set[str] = set()
    if _CSV_PATH.exists():
        with open(_CSV_PATH, newline="") as f:
            existing_rows = list(csv.DictReader(f))
        done_datasets = {r["dataset"] for r in existing_rows}

    # keep rows for datasets not touched this run; --refit only wipes the
    # ones actually in `requested`, never the whole file.
    all_rows = [r for r in existing_rows if r["dataset"] not in requested]
    for key in requested:
        if key not in _DATASETS:
            raise SystemExit(f"unknown dataset {key!r}; choices: {[k for k in _DATASETS if k not in _SKIP]}")
        if key in _SKIP:
            print(f"=== {key}: skipped (no attribute groups) ===")
            continue
        if key in done_datasets and not refit:
            print(f"=== {key} already in {_CSV_PATH}, skipping (pass --refit to recompute) ===")
            all_rows.extend(r for r in existing_rows if r["dataset"] == key)
            continue
        print(f"=== {key} ===")
        all_rows.extend(run_dataset(_DATASETS[key], cache))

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
