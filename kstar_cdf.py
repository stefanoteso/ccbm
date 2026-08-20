"""Q2: k*/grow-shrink CDF plots on the real CLIP-backbone datasets.

Four concept representations x four sparsification strategies per dataset.
Representations differ ONLY in the adversary's admissible set C*:

  * "prob"      -- cached probe (sigmoid + softmax per group). C* = [0,1]^k
                   + simplex per group. BOUNDED and declared.
  * "logit"     -- independent probe (groups=[]), raw affine scores.
                   C* = R^k. UNBOUNDED: Prop 1 applies.
  * "relu"      -- max(0, logit). C* = [0,+inf)^k. Coordinatewise monotone,
                   so no oracle change needed; escapes Prop 1's total
                   collapse but still admits no compact explanations.
  * "selective" -- Selective CBM (Schrodi et al. 2025): pi(c) = max(0, c-o),
                   o trainable. Certified in pi-space over the gate-
                   transformed box (see ccbm.selective). One cell per
                   dataset, not crossed with the four penalties -- it's a
                   model with its own elastic net, not a fifth penalty.

CelebA has no attribute categories, so its "prob" has no simplex and group
lasso is omitted (redundant with lasso on a 2-class target).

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
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ccbm.cdf import (
    OUT_DIR,
    footprint,
    lam_key,
    load_lambda_cache,
    per_instance_kstar,
    plot_cdf,
    run_cell,
    sample_idx,
)
from ccbm.cdf import subtitle as cdf_subtitle
from ccbm.data import DATASETS
from ccbm.experiments import load_test_features_and_labels
from ccbm.features import feature_path, load_features
from ccbm.model import fit_concept_probe, label_f1
from ccbm.selective import fit_selective_layer, gate, gate_box

REGIME = "backbone"

_ALL_PENALTIES = ("dense", "lasso", "glasso", "enet")
# CelebA: group lasso collapses to lasso (2-class target, no attribute groups).
_NO_GLASSO = ("dense", "lasso", "enet")


@dataclass(frozen=True)
class DatasetConfig:
    key: str  # ccbm.data.DATASETS key / feature_path key
    display: str
    model_dir: Path
    has_real_groups: bool  # False only for CelebA: no attribute categories at all
    penalties: tuple[str, ...] = field(default=_ALL_PENALTIES)
    # Filename of the cached prob-side model per penalty, when one exists from
    # train.py. Only "dense" is reliably present for every dataset; sparse
    # cached models were fit at train.py's own lambdas, which are NOT the
    # CDF lambdas, so they are deliberately not reused here.
    cached_dense: str = "dense.pkl"


_DATASETS = {
    "celeba": DatasetConfig("celeba", "CelebA", Path("models/celeba_backbone"),
                            has_real_groups=False, penalties=_NO_GLASSO),
    "cub": DatasetConfig("cub", "CUB", Path("models/cub_backbone"), has_real_groups=True),
    "derm7pt": DatasetConfig("derm7pt", "Derm7pt", Path("models/derm7pt_backbone"),
                             has_real_groups=True),
    "wbcatt": DatasetConfig("wbcatt", "WBCAtt", Path("models/wbcatt_backbone"),
                            has_real_groups=True),
}

_REPR_TITLES = {
    "prob": "concepts as probabilities",
    "logit": "concepts as logits",
    "relu": "concepts as ReLU activations",
    "selective": "Selective CBM (ReLU gate)",
}


def load_probes(ds: DatasetConfig, Z_tr: np.ndarray, C_gt_tr: np.ndarray):
    """(prob_probe, raw_probe). For datasets with real attribute groups the
    unbounded representations use a SEPARATE independently-fit probe
    (groups=[]) so that "logit" really is the fully unstructured endpoint
    rather than the grouped probe's per-class decision scores. CelebA has no
    groups at all, so one probe serves both."""
    with open(ds.model_dir / "_probe.pkl", "rb") as f:
        prob_probe = pickle.load(f)
    if not ds.has_real_groups:
        return prob_probe, prob_probe
    path = ds.model_dir / "_probe_independent.pkl"
    if path.exists():
        print(f"  loading cached independent (groups=[]) probe from {path}", flush=True)
        with open(path, "rb") as f:
            return prob_probe, pickle.load(f)
    print("  fitting independent (groups=[]) concept probe for the unbounded variants...",
          flush=True)
    raw_probe = fit_concept_probe(Z_tr, C_gt_tr, groups=[])
    with open(path, "wb") as f:
        pickle.dump(raw_probe, f)
    return prob_probe, raw_probe


def repr_matrices(prob_probe, raw_probe, Z) -> dict[str, np.ndarray]:
    """{repr: C} for one feature block. Split out of build_reprs so the lambda
    calibrator can build the SAME three representations on the validation
    split without duplicating (and risking drifting from) the definitions."""
    raw = raw_probe.raw_activations(Z)
    return {
        "prob": prob_probe.logits(Z),
        "logit": raw,
        "relu": np.maximum(0.0, raw),
    }


def cert_geometry(ds: DatasetConfig, k: int) -> dict[str, tuple]:
    """{repr: (cert_groups, box)}. `box=None` means ccbm.experiments' default
    [0,1] plus the simplex on each group in cert_groups."""
    if ds.has_real_groups:
        loader, default_root = DATASETS[ds.key]
        real_groups = loader(default_root).attribute_groups
    else:
        real_groups = []
    return {
        "prob": (real_groups, None),
        "logit": ([], (np.full(k, -np.inf), np.full(k, np.inf))),
        "relu": ([], (np.zeros(k), np.full(k, np.inf))),
    }


def build_reprs(ds: DatasetConfig, prob_probe, raw_probe, Z_tr, Z_te):
    """{repr: (C_tr, C_te, cert_groups, box)} for the three plain-linear
    representations."""
    tr = repr_matrices(prob_probe, raw_probe, Z_tr)
    te = repr_matrices(prob_probe, raw_probe, Z_te)
    geom = cert_geometry(ds, raw_probe.k)
    return {r: (tr[r], te[r], *geom[r]) for r in tr}


def run_dataset(ds: DatasetConfig, refit: bool = False) -> None:
    cache = load_lambda_cache()
    feat = load_features(feature_path(ds.key))
    is_train = feat["split"] == 0
    Z_tr = feat["features"][is_train]
    C_gt_tr = feat["concept_labels"][is_train]
    y_tr = feat["labels"][is_train].astype(int)
    Z_te, y_te = load_test_features_and_labels(feat)

    prob_probe, raw_probe = load_probes(ds, Z_tr, C_gt_tr)
    reprs = build_reprs(ds, prob_probe, raw_probe, Z_tr, Z_te)
    idx = sample_idx(len(y_te))

    for repr_name, (C_tr, C_te, cert_groups, box) in reprs.items():
        for penalty in ds.penalties:
            cached = ds.model_dir / ds.cached_dense
            run_cell(
                regime=REGIME, key=ds.key, repr_name=repr_name, penalty=penalty,
                C_tr=C_tr, y_tr=y_tr, C_te=C_te, y_te=y_te,
                groups=cert_groups, box=box, idx=idx, cache=cache,
                out_path=OUT_DIR / f"kstar_cdf_{ds.key}_{repr_name}_{penalty}.pdf",
                title=f"{ds.display}, {_REPR_TITLES[repr_name]} ({penalty})",
                refit=refit, tag=f"{ds.key}/{repr_name}/{penalty}",
                # train.py's dense.pkl was fit at the same lam=1.0 CDF_LAM
                # uses, so it's a valid shortcut only for prob/dense -- sparse
                # cached models used train.py's own lambdas, not the CDF's.
                cached_path=cached if (repr_name == "prob" and penalty == "dense") else None,
            )

    _run_selective(ds, raw_probe, Z_tr, y_tr, Z_te, y_te, idx, cache, refit)


def _run_selective(ds, raw_probe, Z_tr, y_tr, Z_te, y_te, idx, cache, refit) -> None:
    """One cell per dataset. Applied to the RAW (unbounded) activations,
    matching the paper, where the gate sits on frozen similarity scores.
    Certified in pi-space: exact, because pi is coordinatewise monotone (see
    ccbm.selective.gate_box)."""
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
    plot_cdf(kstars, k_total=k,
             title=f"{ds.display}, {_REPR_TITLES['selective']} (enet)",
             out_path=out_path,
             subtitle=cdf_subtitle(footprint(res.W), k, f1, f"n={len(idx)}", lam_w))


def main() -> None:
    args = sys.argv[1:]
    refit = "--refit" in args
    requested = [a for a in args if a != "--refit"] or list(_DATASETS)
    for key in requested:
        if key not in _DATASETS:
            raise SystemExit(f"unknown dataset {key!r}; choices: {list(_DATASETS)}")
        print(f"=== {key} ===", flush=True)
        run_dataset(_DATASETS[key], refit=refit)


if __name__ == "__main__":
    main()
