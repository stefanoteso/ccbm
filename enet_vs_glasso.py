"""Does Group Lasso cost label/concept F1 relative to Elastic Net (or the
unpenalized dense baseline)? Results support for kstar_cdf.py's
dense-vs-enet-vs-glasso comparison (Figure 2).

Covers the regular CBMs (probabilistic activations) and the VLM-CBMs (cosine
similarities), which are the two halves of the paper's table. VLM vocabularies
have no ground-truth concept labels, so their concept F1 is reported as "--".

All three penalties use the SAME "prob" concept probe (only the inference
layer differs). Dense is fit at the fixed DENSE_LAM (no calibration); enet
and glasso each at their own CDF-calibrated lambda from
results/cdf_lambdas.json -- the same (model, lambda) pairs kstar_cdf.py's
plots certify over, so this table cannot drift from what Figure 2 shows.
Concept F1 is penalty-independent (same probe either way) and reported once
per dataset.

CelebA is skipped: it has no attribute groups, so Group Lasso collapses to
Lasso there (see kstar_cdf.py's _NO_GLASSO), matching Figure 2's own skip.

Output: results/enet_vs_glasso.{csv,tex}. Skips a dataset already written
unless --refit, which recomputes the rows but REUSES the cached fits -- a
CUB glasso refit is tens of minutes; delete models/cdf_fits/ to force one.

Usage:
    uv run python enet_vs_glasso.py [dataset ...] [--refit]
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

from ccbm.cdf import DENSE_LAM, fit_cache_path, lam_key, load_lambda_cache, load_or_fit
from ccbm.experiments import load_test_features_and_labels
from ccbm.features import feature_path, load_features
from ccbm.tables import build_rows, concept_micro_f1, micro_f1, write_csv, write_tex
from kstar_cdf import REGIME, _DATASETS, cert_geometry, load_probes, repr_matrices
from kstar_cdf_vlm import REGIME as VLM_REGIME
from kstar_cdf_vlm import REPR as VLM_REPR
from kstar_cdf_vlm import VOCABS, load_scores, scores_path

_CSV_PATH = Path("results/enet_vs_glasso.csv")
_TEX_PATH = Path("results/enet_vs_glasso.tex")
_CSV_FIELDS = ["dataset", "penalty", "concept_f1", "label_f1"]
_PENALTIES = ("dense", "enet", "glasso")
_SKIP = {"celeba": "no attribute groups for glasso to exploit"}

# The VLM half of the table: the three CUB vocabularies, in the paper's order.
# CIFAR-100 vocabularies are excluded -- the table is CUB-only.
_VLM_KEYS = ("lfcbm_cub_filtered", "vlgcbm_cub_filtered", "labo_cub_filtered")
_DISPLAY = {k: ds.display for k, ds in _DATASETS.items()}
_DISPLAY.update({k: VOCABS[k][0] for k in _VLM_KEYS})
_ALL_KEYS = list(_DATASETS) + list(_VLM_KEYS)


def run_dataset(key: str, cache: dict) -> list[dict]:
    ds = _DATASETS[key]
    feat = load_features(feature_path(ds.key))
    is_train, is_test = feat["split"] == 0, feat["split"] == 2
    Z_tr, C_gt_tr = feat["features"][is_train], feat["concept_labels"][is_train]
    y_tr = feat["labels"][is_train].astype(int)
    Z_te, y_te = load_test_features_and_labels(feat)

    prob_probe, raw_probe = load_probes(ds, Z_tr, C_gt_tr)
    C_tr = repr_matrices(prob_probe, raw_probe, Z_tr)["prob"]
    C_te = repr_matrices(prob_probe, raw_probe, Z_te)["prob"]
    real_groups, _box = cert_geometry(ds, raw_probe.k)["prob"]

    # penalty-independent: same probe regardless of how the layer is sparsified.
    cf1 = concept_micro_f1(feat["concept_labels"][is_test], prob_probe.logits(Z_te), real_groups)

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
        W, b = load_or_fit(penalty, C_tr, y_tr, lam,
                           fit_cache_path(REGIME, ds.key, "prob", penalty))
        lf1 = micro_f1(y_te, np.argmax(C_te @ W.T + b, axis=1))
        rows.append({"dataset": ds.key, "penalty": penalty,
                     "concept_f1": cf1, "label_f1": lf1})
        print(f"[{ds.key}/{penalty}] lam={lam:.6g} concept_f1={cf1:.4f} label_f1={lf1:.4f}",
              flush=True)
    return rows


def run_vocab(vocab: str, cache: dict) -> list[dict]:
    """The VLM half: same three penalties at the same calibrated lambdas the
    VLM CDF panels certify over, so this table cannot drift from them."""
    if not scores_path(vocab, VOCABS[vocab][1]).exists():
        print(f"[{vocab}] no concept scores on disk -- run score_concepts.py; skipping",
              flush=True)
        return []
    C_tr, y_tr, _C_va, _y_va, C_te, y_te = load_scores(vocab, VOCABS[vocab][1])

    rows = []
    for penalty in _PENALTIES:
        if penalty == "dense":
            lam = DENSE_LAM
        else:
            entry = cache.get(lam_key(VLM_REGIME, vocab, VLM_REPR, penalty))
            if entry is None:
                print(f"[{vocab}/{penalty}] no calibrated lambda in "
                      f"results/cdf_lambdas.json -- run calibrate_cdf_lambdas.py vlm; "
                      f"skipping", flush=True)
                continue
            lam = entry["lam"]
        W, b = load_or_fit(penalty, C_tr, y_tr, lam,
                           fit_cache_path(VLM_REGIME, vocab, VLM_REPR, penalty))
        lf1 = micro_f1(y_te, np.argmax(C_te @ W.T + b, axis=1))
        # No ground-truth concept labels for an LLM-generated vocabulary, so
        # concept F1 is undefined here rather than merely unmeasured.
        rows.append({"dataset": vocab, "penalty": penalty,
                     "concept_f1": float("nan"), "label_f1": lf1})
        print(f"[{vocab}/{penalty}] lam={lam:.6g} label_f1={lf1:.4f}", flush=True)
    return rows


def _tex_lines(rows: list[dict]) -> list[str]:
    by_dataset: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_dataset.setdefault(r["dataset"], {})[r["penalty"]] = r

    # Concept F1 is penalty-independent (same probe throughout), so it gets
    # ONE column rather than one per penalty.
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"    \toprule",
        r"    & & \multicolumn{3}{c}{\sc Label $F_1$ (micro)} \\",
        r"    \cmidrule(lr){3-5}",
        r"    {\sc Dataset} & {\sc Concept $F_1$} & {\sc dense} & {\sc enet} & {\sc glasso} \\",
        r"    \midrule",
    ]
    def emit(keys):
        out = []
        for key in keys:
            d = by_dataset.get(key)
            if key in _SKIP or not d or not all(p in d for p in _PENALTIES):
                continue
            cf1 = d["dense"]["concept_f1"]
            cf1_txt = "--" if cf1 != cf1 else f"${cf1:.3f}$"   # NaN for VLM cells
            out.append(
                f"    {_DISPLAY[key]} & {cf1_txt} & ${d['dense']['label_f1']:.3f}$ "
                f"& ${d['enet']['label_f1']:.3f}$ & ${d['glasso']['label_f1']:.3f}$ \\\\"
            )
        return out

    lines += emit(_DATASETS)
    vlm = emit(_VLM_KEYS)
    if vlm:
        lines += [r"    \midrule"] + vlm
    return lines + [r"    \bottomrule", r"\end{tabular}"]


def main() -> None:
    args = sys.argv[1:]
    refit = "--refit" in args
    requested = ([a for a in args if a != "--refit"]
                 or [k for k in _ALL_KEYS if k not in _SKIP])
    cache = load_lambda_cache()

    def run(key):
        return run_vocab(key, cache) if key in _VLM_KEYS else run_dataset(key, cache)

    rows = build_rows(_CSV_PATH, _ALL_KEYS, requested, refit, run, skip=_SKIP)
    write_csv(_CSV_PATH, _CSV_FIELDS, rows)
    write_tex(_TEX_PATH, _tex_lines(rows))


if __name__ == "__main__":
    main()
