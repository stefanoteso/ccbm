"""One-off ablation: CDF of per-instance heuristic k* on CelebA (real
backbone), comparing concepts-as-probabilities (bounded [0, 1] box, the
current default everywhere else in this repo) against concepts-as-logits
(unbounded box, fed by the probe's raw pre-sigmoid affine scores instead of
sigmoid(affine)) -- the Prop 2 trap's "structure" claim made concrete on one
dataset. CelebA is fully ungrouped, so this only needs {dense, lasso}, not a
group-lasso axis (group-lasso on singleton groups is identical to lasso).

For each of {prob, logit} x {dense, lasso}: fits (prob reuses the cached
models/celeba_backbone/*.pkl; logit is refit fresh at the same lambda, on
the probe's raw_activations instead of logits) an inference layer, computes
per-instance k*(Act/Wei/Prod) via binary search under the matching box
(ccbm.experiments.minimal_k_star), and plots the empirical CDF: fraction of
test instances with k* <= k, one curve per heuristic, one PDF per (repr,
sparsity) pair.

Usage:
    uv run python kstar_cdf_celeba.py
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

from ccbm.experiments import load_test_features_and_labels, minimal_k_star
from ccbm.features import feature_path, load_features
from ccbm.model import fit_inference_layer

_OUT_DIR = Path("paper/figures")
_MODEL_DIR = Path("models/celeba_backbone")
_LASSO_LAM = 0.002940406693291855  # milder of the 2 cached celeba_backbone lassos
_N_SAMPLE = 1000
_SEED = 0
_WORKERS = 10

_SERIES = [
    ("activation", "TopK-Act ($k^\\star$)", "o", "#1b9e77"),
    ("weight", "TopK-Wei ($k^\\star$)", "s", "#d95f02"),
    ("product", "TopK-Prod ($k^\\star$)", "^", "#7570b3"),
]


def _process_chunk(W, b, box, C_chunk, y_chunk):
    return [
        minimal_k_star(W, b, int(y), c, groups=[], box=box)
        for c, y in zip(C_chunk, y_chunk)
    ]


def _per_instance_kstar(W, b, C, y, box) -> dict[str, np.ndarray]:
    chunks = [c for c in np.array_split(np.arange(len(y)), _WORKERS) if len(c)]
    results: list[dict | None] = [None] * len(y)
    with ProcessPoolExecutor(max_workers=_WORKERS) as ex:
        futs = {
            ex.submit(_process_chunk, W, b, box, C[chunk], y[chunk]): chunk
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
        ax.plot(ks, cdf, marker=marker, color=color, label=label, linewidth=1.5, markersize=3, markevery=4)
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
    feat = load_features(feature_path("celeba"))
    is_train, is_test = feat["split"] == 0, feat["split"] == 2
    Z_tr, Z_te = feat["features"][is_train], feat["features"][is_test]
    y_tr = feat["labels"][is_train].astype(int)
    Z_te, y_te = load_test_features_and_labels(feat)

    with open(_MODEL_DIR / "_probe.pkl", "rb") as f:
        probe = pickle.load(f)

    reprs = {
        "prob": (probe.logits(Z_tr), probe.logits(Z_te), None),
        "logit": (
            probe.raw_activations(Z_tr),
            probe.raw_activations(Z_te),
            (np.full(probe.k, -np.inf), np.full(probe.k, np.inf)),
        ),
    }
    repr_titles = {"prob": "concepts as probabilities", "logit": "concepts as logits"}

    rng = np.random.default_rng(_SEED)
    idx = rng.choice(len(y_te), size=min(_N_SAMPLE, len(y_te)), replace=False)

    for repr_name, (C_tr, C_te, box) in reprs.items():
        for sparsity, lam, sparse in [("dense", 1.0, False), ("lasso", _LASSO_LAM, True)]:
            cached_path = _MODEL_DIR / (
                "dense.pkl" if sparsity == "dense" else f"lasso_lam{_LASSO_LAM}.pkl"
            )
            if repr_name == "prob" and cached_path.exists():
                print(f"[{repr_name}/{sparsity}] loading cached {cached_path}")
                with open(cached_path, "rb") as f:
                    model = pickle.load(f)
                W, b = model.W, model.b
            else:
                print(f"[{repr_name}/{sparsity}] fitting fresh (lam={lam})...")
                W, b = fit_inference_layer(C_tr, y_tr, sparse=sparse, lam=lam)

            y_hat = np.argmax(C_te @ W.T + b, axis=1)
            print(f"[{repr_name}/{sparsity}] computing per-instance k* on {len(idx)} instances...")
            kstars = _per_instance_kstar(W, b, C_te[idx], y_hat[idx], box)

            title = f"CelebA, {repr_titles[repr_name]} ({sparsity})"
            out_path = _OUT_DIR / f"kstar_cdf_celeba_{repr_name}_{sparsity}.pdf"
            _plot_cdf(kstars, k_total=C_te.shape[1], title=title, out_path=out_path)


if __name__ == "__main__":
    main()
