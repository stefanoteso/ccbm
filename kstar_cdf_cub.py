"""CUB analogue of kstar_cdf_celeba.py: CDF of per-instance heuristic k*,
comparing two concept-representation endpoints:

  * "logit"/independent -- ignore CUB's ~28 one-hot attribute categories
    entirely: refit the concept probe with groups=[] (312 independent
    sigmoid-fit binary classifiers), use its raw pre-sigmoid affine scores
    (unbounded), and certify with no simplex constraint (groups=[] in
    minimal_k_star, unbounded box) -- the fully unstructured endpoint.
  * "prob"/categorical -- the current default everywhere else in this repo:
    the cached probe (fit WITH the one-hot groups, softmax within each),
    [0, 1]-bounded probabilities, certified with the real simplex groups --
    the fully structured endpoint.

Sparsity is a separate, orthogonal axis: {dense, group-lasso}. Unlike the
one-hot categorical groups above, ccbm.group_lasso's "group" lasso groups
each concept's weight *across classes* (one column of W), not by CUB's
attribute categories -- so it applies identically to both representations
above with no extra grouping info needed (see ccbm/group_lasso.py's module
docstring). The "prob" variant reuses cached models/cub_backbone/*.pkl.

The "logit" variant needs its OWN group-lasso lambda, not the "prob" one
reused as-is: raw pre-sigmoid affine scores have a much larger scale (std
~7.5, |max|~20) than [0, 1]-bounded probabilities, so the same absolute
lambda that gives the "prob" variant footprint 36/312 leaves "logit"
completely dense (footprint 312/312) -- a scale mismatch, not a real
structural difference. _GLASSO_LAM_LOGIT was found by an exponential scan +
bisection (max_iter=200 per probe) targeting footprint ~36 (matching
"prob"'s, for a fair visual comparison), then refit once at higher max_iter.

Usage:
    uv run python kstar_cdf_cub.py
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ccbm.data import DATASETS
from ccbm.experiments import load_test_features_and_labels, minimal_k_star
from ccbm.features import feature_path, load_features
from ccbm.group_lasso import fit_group_lasso_layer
from ccbm.model import fit_concept_probe, fit_inference_layer

_OUT_DIR = Path("plots")
_MODEL_DIR = Path("models/cub_backbone")
_GLASSO_LAM_PROB = 0.008141350736257637  # moderate: F1=0.694, footprint 36/312
_GLASSO_LAM_LOGIT = 0.12010878699419453  # scan+bisect target: footprint ~16-32/312
_N_SAMPLE = 1000
_SEED = 0
_WORKERS = 10

_SERIES = [
    ("activation", "TopK-Act ($k^\\star$)", "o", "#1b9e77"),
    ("weight", "TopK-Wei ($k^\\star$)", "s", "#d95f02"),
    ("product", "TopK-Prod ($k^\\star$)", "^", "#7570b3"),
]


def _process_chunk(W, b, groups, box, C_chunk, y_chunk):
    return [
        minimal_k_star(W, b, int(y), c, groups=groups, box=box)
        for c, y in zip(C_chunk, y_chunk)
    ]


def _per_instance_kstar(W, b, C, y, groups, box) -> dict[str, np.ndarray]:
    chunks = [c for c in np.array_split(np.arange(len(y)), _WORKERS) if len(c)]
    results: list[dict | None] = [None] * len(y)
    with ProcessPoolExecutor(max_workers=_WORKERS) as ex:
        futs = {
            ex.submit(_process_chunk, W, b, groups, box, C[chunk], y[chunk]): chunk
            for chunk in chunks
        }
        for fut in as_completed(futs):
            chunk = futs[fut]
            for local_i, row in zip(chunk, fut.result()):
                results[local_i] = row
    return {
        key: np.array([r[key] for r in results])
        for key in ("activation", "weight", "product")
    }


def _plot_cdf(kstars: dict[str, np.ndarray], k_total: int, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ks = np.arange(0, k_total + 1)
    for key, label, marker, color in _SERIES:
        arr = kstars[key]
        cdf = np.array([np.mean(arr <= k) for k in ks])
        ax.plot(
            ks, cdf, marker=marker, color=color, label=label, linewidth=1.5,
            markersize=3, markevery=max(1, k_total // 20),
        )
    ax.set_xlabel("k")
    ax.set_ylabel("fraction of instances with $k^\\star \\leq k$")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> None:
    feat = load_features(feature_path("cub"))
    is_train, is_test = feat["split"] == 0, feat["split"] == 2
    Z_tr, Z_te = feat["features"][is_train], feat["features"][is_test]
    C_gt_tr = feat["concept_labels"][is_train]
    y_tr = feat["labels"][is_train].astype(int)
    Z_te, y_te = load_test_features_and_labels(feat)

    loader, default_root = DATASETS["cub"]
    real_groups = loader(default_root).attribute_groups

    with open(_MODEL_DIR / "_probe.pkl", "rb") as f:
        prob_probe = pickle.load(f)

    independent_probe_path = _MODEL_DIR / "_probe_independent.pkl"
    if independent_probe_path.exists():
        print(f"loading cached independent (groups=[]) probe from {independent_probe_path}")
        with open(independent_probe_path, "rb") as f:
            logit_probe = pickle.load(f)
    else:
        print("fitting independent (groups=[]) concept probe for the logit variant...")
        logit_probe = fit_concept_probe(Z_tr, C_gt_tr, groups=[])
        with open(independent_probe_path, "wb") as f:
            pickle.dump(logit_probe, f)

    reprs = {
        "prob": (
            prob_probe.logits(Z_tr), prob_probe.logits(Z_te), real_groups, None,
        ),
        "logit": (
            logit_probe.raw_activations(Z_tr), logit_probe.raw_activations(Z_te), [],
            (np.full(logit_probe.k, -np.inf), np.full(logit_probe.k, np.inf)),
        ),
    }
    repr_titles = {
        "prob": "concepts as probabilities (one-hot)",
        "logit": "concepts as logits (independent)",
    }

    rng = np.random.default_rng(_SEED)
    idx = rng.choice(len(y_te), size=min(_N_SAMPLE, len(y_te)), replace=False)

    for repr_name, (C_tr, C_te, cert_groups, box) in reprs.items():
        glasso_lam = _GLASSO_LAM_PROB if repr_name == "prob" else _GLASSO_LAM_LOGIT
        for sparsity, lam, fit_fn in [
            ("dense", 1.0, lambda C, y, lam: fit_inference_layer(C, y, sparse=False, lam=lam)),
            ("glasso", glasso_lam, lambda C, y, lam: fit_group_lasso_layer(C, y, lam, max_iter=5000)),
        ]:
            cached_path = _MODEL_DIR / (
                "dense.pkl" if sparsity == "dense" else f"grouplasso_lam{_GLASSO_LAM_PROB}.pkl"
            )
            if repr_name == "prob" and cached_path.exists():
                print(f"[{repr_name}/{sparsity}] loading cached {cached_path}")
                with open(cached_path, "rb") as f:
                    model = pickle.load(f)
                W, b = model.W, model.b
            else:
                print(f"[{repr_name}/{sparsity}] fitting fresh (lam={lam})...")
                W, b = fit_fn(C_tr, y_tr, lam)

            y_hat = np.argmax(C_te @ W.T + b, axis=1)
            print(f"[{repr_name}/{sparsity}] computing per-instance k* on {len(idx)} instances...")
            kstars = _per_instance_kstar(W, b, C_te[idx], y_hat[idx], cert_groups, box)

            title = f"CUB, {repr_titles[repr_name]} ({sparsity})"
            out_path = _OUT_DIR / f"kstar_cdf_cub_{repr_name}_{sparsity}.pdf"
            _plot_cdf(kstars, k_total=C_te.shape[1], title=title, out_path=out_path)


if __name__ == "__main__":
    main()
