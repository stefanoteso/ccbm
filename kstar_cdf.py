"""Q2: k*/grow-shrink CDF plots on the real CLIP-backbone datasets.

Four concept representations x three sparsification strategies per dataset.
Representations differ ONLY in the adversary's admissible set C*.

Which datasets exist, where they live and which penalties apply to each
(CelebA has no attribute categories, so no simplex and no group lasso) is in
ccbm.data.DATASETS.

Lambdas come from results/cdf_lambdas.json; a missing one skips the cell.
Skips a cell whose output PDF already exists -- pass --refit to force it.

Usage:
    uv run python kstar_cdf.py [dataset ...] [--refit]
    WORKERS=64 uv run python kstar_cdf.py cub
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pickle
import sys
from pathlib import Path

import numpy as np

from ccbm.cdf import (
    OUT_DIR,
    footprint,
    kstar_path,
    lam_key,
    load_lambda_cache,
    per_instance_kstar,
    plot_cdf,
    run_cell,
    sample_idx,
)
from ccbm.cdf import save_kstar
from ccbm.data import DATASETS, DatasetSpec
from ccbm.experiments import load_test_features_and_labels
from ccbm.features import feature_path, load_features
from ccbm.model import fit_concept_probe, label_f1
from ccbm.selective import fit_selective_layer, gate, gate_box

REGIME = "backbone"

def _load_or_fit_probe(path: Path, Z_tr, C_gt_tr, groups: list) -> "object":
    """Cached concept probe at `path`, fit on the train split if absent.
    Probes are expensive (one logistic regression per concept/group) and are
    shared by every cell of every script, so they live on disk."""
    if path.exists():
        print(f"  loading cached concept probe from {path}", flush=True)
        with open(path, "rb") as f:
            return pickle.load(f)
    print(f"  fitting concept probe ({len(groups)} one-hot groups) -> {path}...", flush=True)
    probe = fit_concept_probe(Z_tr, C_gt_tr, groups=groups)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(probe, f)
    return probe


def load_probes(ds: DatasetSpec, Z_tr: np.ndarray, C_gt_tr: np.ndarray):
    """(prob_probe, raw_probe). For datasets with real attribute groups the
    unbounded representations use a SEPARATE independently-fit probe
    (groups=[]) so that "logit" really is the fully unstructured endpoint
    rather than the grouped probe's per-class decision scores. CelebA has no
    groups at all, so one probe serves both."""
    groups = ds.real_groups
    prob_probe = _load_or_fit_probe(ds.model_dir / "_probe.pkl", Z_tr, C_gt_tr, groups)
    if not ds.has_real_groups:
        return prob_probe, prob_probe
    raw_probe = _load_or_fit_probe(
        ds.model_dir / "_probe_independent.pkl", Z_tr, C_gt_tr, []
    )
    return prob_probe, raw_probe


def repr_matrices(prob_probe, raw_probe, Z) -> dict[str, np.ndarray]:
    """{repr: C} for one feature block. calibrate_cdf_lambdas.py builds the
    same three representations on the validation split through this function,
    so the definitions can't drift between selecting lambda and plotting."""
    raw = raw_probe.raw_activations(Z)
    return {
        "prob": prob_probe.logits(Z),
        "logit": raw,
        "relu": np.maximum(0.0, raw),
    }


def cert_geometry(ds: DatasetSpec, k: int) -> dict[str, tuple]:
    """{repr: (cert_groups, box)}. `box=None` means ccbm.experiments' default
    [0,1] plus the simplex on each group in cert_groups."""
    real_groups = ds.real_groups
    return {
        "prob": (real_groups, None),
        "logit": ([], (np.full(k, -np.inf), np.full(k, np.inf))),
        "relu": ([], (np.zeros(k), np.full(k, np.inf))),
    }


def run_dataset(ds: DatasetSpec, refit: bool = False) -> None:
    cache = load_lambda_cache()
    feat = load_features(feature_path(ds.key))
    is_train = feat["split"] == 0
    Z_tr = feat["features"][is_train]
    C_gt_tr = feat["concept_labels"][is_train]
    y_tr = feat["labels"][is_train].astype(int)
    Z_te, y_te = load_test_features_and_labels(feat)

    prob_probe, raw_probe = load_probes(ds, Z_tr, C_gt_tr)
    M_tr = repr_matrices(prob_probe, raw_probe, Z_tr)
    M_te = repr_matrices(prob_probe, raw_probe, Z_te)
    geom = cert_geometry(ds, raw_probe.k)
    idx = sample_idx(len(y_te))

    for repr_name, C_tr in M_tr.items():
        C_te, (cert_groups, box) = M_te[repr_name], geom[repr_name]
        for penalty in ds.penalties:
            run_cell(
                regime=REGIME, key=ds.key, repr_name=repr_name, penalty=penalty,
                C_tr=C_tr, y_tr=y_tr, C_te=C_te, y_te=y_te,
                groups=cert_groups, box=box, idx=idx, cache=cache,
                out_path=OUT_DIR / f"kstar_cdf_{ds.key}_{repr_name}_{penalty}.pdf",
                refit=refit, tag=f"{ds.key}/{repr_name}/{penalty}",
            )

    _run_selective(ds, raw_probe, Z_tr, y_tr, Z_te, y_te, idx, cache, refit)


def _run_selective(ds, raw_probe, Z_tr, y_tr, Z_te, y_te, idx, cache, refit) -> None:
    """Applied to the RAW (unbounded) activations, where the gate sits on
    frozen similarity scores."""
    out_path = OUT_DIR / f"kstar_cdf_{ds.key}_selective_enet.pdf"
    if out_path.exists() and not refit:
        print(f"[{ds.key}/selective/enet] {out_path} present, skipping "
              f"(--refit to recompute)", flush=True)
        return
    entry = cache.get(lam_key(REGIME, ds.key, "selective", "enet"))
    if entry is None:
        print(f"[{ds.key}/selective/enet] no lambda in results/cdf_lambdas.json "
              f"-- run calibrate_cdf_lambdas.py; skipping", flush=True)
        return
    lam_w, lam_pi = entry["lam"], entry["lam_pi"]

    C_tr = raw_probe.raw_activations(Z_tr)
    C_te = raw_probe.raw_activations(Z_te)
    k = C_te.shape[1]
    print(f"[{ds.key}/selective/enet] fitting jointly (lam_w={lam_w:.6g}, "
          f"lam_pi={lam_pi:.6g})...", flush=True)
    res = fit_selective_layer(C_tr, y_tr, lam_w=lam_w, lam_pi=lam_pi)

    P_te = gate(C_te, res.o)
    y_hat = np.argmax(P_te @ res.W.T + res.b, axis=1)
    f1 = label_f1(y_te, y_hat)
    # The c-space adversary is unbounded; pushing that through the gate gives
    # [0, +inf) per concept -- exact, since pi maps a box onto a box.
    box = gate_box((np.full(k, -np.inf), np.full(k, np.inf)), res.o)
    print(f"[{ds.key}/selective/enet] footprint={footprint(res.W)}/{k} macro-F1={f1:.4f} "
          f"active_frac={float((C_te > res.o).mean()):.3f}; computing k* on "
          f"{len(idx)} instances...", flush=True)
    kstars = per_instance_kstar(res.W, res.b, P_te[idx], y_hat[idx], [], box)
    save_kstar(kstar_path(REGIME, ds.key, "selective", "enet"), idx, kstars)
    plot_cdf(kstars, k_total=k, out_path=out_path)


def main() -> None:
    args = sys.argv[1:]
    refit = "--refit" in args
    requested = [a for a in args if a != "--refit"] or list(DATASETS)
    for key in requested:
        if key not in DATASETS:
            raise SystemExit(f"unknown dataset {key!r}; choices: {list(DATASETS)}")
        print(f"=== {key} ===", flush=True)
        run_dataset(DATASETS[key], refit=refit)


if __name__ == "__main__":
    main()
