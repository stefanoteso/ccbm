"""CDF of per-instance heuristic k*, plus grow-shrink's own (best-of-3-seed)
weak-CAXp size under the same box, comparing two concept-representation
endpoints on each real-backbone dataset:

  * "logit"/independent -- ignore the dataset's one-hot attribute categories
    entirely: an independently-fit concept probe (groups=[], one sigmoid per
    concept), its raw pre-sigmoid affine scores (unbounded), certified with
    no simplex constraint (groups=[] in minimal_k_star, unbounded box) --
    the fully unstructured endpoint.
  * "prob"/categorical -- the current default everywhere else in this repo:
    the cached probe (fit WITH the real one-hot groups, softmax within
    each), [0, 1]-bounded probabilities, certified with the real simplex
    groups -- the fully structured endpoint.

CelebA is the one exception: it has no attribute categories at all (fully
ungrouped by construction, not just by choice of probe), so its "prob" and
"logit" reprs both use groups=[] and it needs no independent-probe refit --
raw_activations() is already available straight off the single cached probe.

Sparsity is a separate, orthogonal axis. For CelebA: {dense, lasso} --
group-lasso on singleton groups is identical to lasso, so it's omitted. For
CUB/Derm7pt/WBCAtt: {dense, lasso, group-lasso}, included side by side
deliberately, to isolate what actually matters for Prop 2 (prop:impossible)'s
exact-zero condition: it's not "training-time sparsification" in general,
it's zeroing a concept's weight for EVERY class simultaneously. Plain
per-class lasso can leave a concept's weight nonzero for even one rival
class and already fail the condition (the "landmine effect", MESSAGE.md).
ccbm.group_lasso's "group" lasso groups each concept's weight *across
classes* (one column of W) specifically to avoid this -- note this is a
DIFFERENT notion of "group" than the one-hot attribute groups above (those
gate the box/simplex-constraint axis instead); the two are unrelated and
group-lasso applies identically regardless of attribute-group structure.

For each dataset, each "prob" config reuses its cached models/*_backbone/
*.pkl (dense.pkl, lasso_lam*.pkl, grouplasso_lam*.pkl); each "logit" config
needs its OWN lasso/group-lasso lambda, not the "prob" one reused as-is:
raw pre-sigmoid affine scores have a much larger scale than [0, 1]-bounded
probabilities, so the same absolute lambda that sparsifies "prob" leaves
"logit" completely dense or vice versa. CUB's _LASSO_LAM_LOGIT/
_GLASSO_LAM_LOGIT were found by an exponential scan + bisection (max_iter=
200 per probe) targeting a footprint in the same ballpark as the matching
"prob" config, then refit once at higher max_iter. Derm7pt/WBCAtt's logit
lasso/glasso lambdas were found the same way but scanned+bisected directly
at max_iter=5000 (their probes are cheap enough -- under 2 minutes total
for all 4 -- that there was no need for CUB's cheap-then-refit two-stage
approach, which for CUB itself meant the footprint could still drift on
the final higher-max_iter refit; going straight to max_iter=5000 here
avoids that drift). CelebA's "logit" lasso used to reuse the exact same
numeric lambda as "prob" despite an ~11x scale mismatch (raw_activations
std ~3.65 vs. logits std ~0.32); now calibrated the same way, targeting
the prob-side footprint (9/39) -- CelebA's much larger training set makes
each fit far slower than Derm7pt/WBCAtt's despite the low dimensionality
(the full scan+bisect took ~27 minutes for this one lambda).

Each (dataset, repr, sparsity) config is skipped if its output PDF already
exists, so an interrupted run resumes for free -- pass --refit to force
recomputation instead (e.g. after changing _N_SAMPLE or a lambda).

Usage:
    uv run python kstar_cdf.py [dataset ...] [--refit]  # default: all datasets, no refit
    WORKERS=64 uv run python kstar_cdf.py cub            # use 64 cores instead of the default 10
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ccbm.data import DATASETS
from ccbm.experiments import grow_shrink_best_seed, load_test_features_and_labels, minimal_k_star
from ccbm.features import feature_path, load_features
from ccbm.group_lasso import fit_group_lasso_layer, fit_lasso_layer
from ccbm.model import fit_concept_probe, fit_inference_layer

_OUT_DIR = Path("plots")
_N_SAMPLE = 1000
_SEED = 0
_WORKERS = int(os.environ.get("WORKERS", "10"))

_SERIES = [
    ("activation", "TopK-Act ($k^\\star$)", "o", "#1b9e77"),
    ("weight", "TopK-Wei ($k^\\star$)", "s", "#d95f02"),
    ("product", "TopK-Prod ($k^\\star$)", "^", "#7570b3"),
    ("gs", "grow-shrink", "D", "#e7298a"),
]

_GROW_SHRINK_SEEDS = ("weight", "activation", "product")


@dataclass(frozen=True)
class SparsityConfig:
    name: str  # "dense" / "lasso" / "glasso" / "enet"
    lam_prob: float
    lam_logit: float | None  # None => not yet calibrated, skip that (repr, sparsity) cell
    fit_fn: callable
    cached_name: str  # filename under models/{dataset}_backbone/, prob-lambda only
    # ReLU activations have their own scale (a one-sided clip of the logits:
    # same positive part, negatives collapsed to 0), so they need their own
    # lambda rather than reusing either the prob- or the logit-side value.
    lam_relu: float | None = None

    def lam_for(self, repr_name: str) -> float | None:
        return {"prob": self.lam_prob, "logit": self.lam_logit, "relu": self.lam_relu}[repr_name]


@dataclass(frozen=True)
class DatasetConfig:
    key: str  # ccbm.data.DATASETS key / feature_path key
    display: str
    model_dir: Path
    has_real_groups: bool  # False only for CelebA: no attribute categories at all
    sparsity_configs: list[SparsityConfig] = field(default_factory=list)


_DENSE = SparsityConfig(
    "dense", 1.0, 1.0, lambda C, y, lam: fit_inference_layer(C, y, sparse=False, lam=lam), "dense.pkl",
    lam_relu=1.0,  # dense needs no calibration: lam is a fixed weak L2, same for every repr
)


def _lasso(lam_prob: float, lam_logit: float | None) -> SparsityConfig:
    return SparsityConfig(
        "lasso", lam_prob, lam_logit,
        lambda C, y, lam: fit_lasso_layer(C, y, lam, max_iter=5000),
        f"lasso_lam{lam_prob}.pkl",
    )


def _glasso(lam_prob: float, lam_logit: float | None) -> SparsityConfig:
    return SparsityConfig(
        "glasso", lam_prob, lam_logit,
        lambda C, y, lam: fit_group_lasso_layer(C, y, lam, max_iter=5000),
        f"grouplasso_lam{lam_prob}.pkl",
    )


_DATASETS = {
    "celeba": DatasetConfig(
        key="celeba",
        display="CelebA",
        model_dir=Path("models/celeba_backbone"),
        has_real_groups=False,
        sparsity_configs=[
            _DENSE,
            # logit lambda: scan+bisect at max_iter=5000, targeting the prob-side footprint (9/39)
            _lasso(0.002940406693291855, 0.005303300858899107),
        ],
    ),
    "cub": DatasetConfig(
        key="cub",
        display="CUB",
        model_dir=Path("models/cub_backbone"),
        has_real_groups=True,
        sparsity_configs=[
            _DENSE,
            _lasso(0.0011909879675212087, 0.019874006354675084),
            _glasso(0.008141350736257637, 0.12010878699419453),
        ],
    ),
    "derm7pt": DatasetConfig(
        key="derm7pt",
        display="Derm7pt",
        model_dir=Path("models/derm7pt_backbone"),
        has_real_groups=True,
        sparsity_configs=[
            _DENSE,
            # logit lambdas: scan+bisect at max_iter=5000, targeting the prob-side footprint (8/28, 6/28)
            _lasso(0.0029051787539991444, 0.02),
            _glasso(0.005061147485100567, 0.02),
        ],
    ),
    "wbcatt": DatasetConfig(
        key="wbcatt",
        display="WBCAtt",
        model_dir=Path("models/wbcatt_backbone"),
        has_real_groups=True,
        sparsity_configs=[
            _DENSE,
            # logit lambdas: scan+bisect at max_iter=5000, targeting the prob-side footprint (13/31, 12/31)
            _lasso(0.004455566907866325, 0.02),
            _glasso(0.0065609999999999965, 0.008408964152537146),
        ],
    ),
}


def _process_chunk(W, b, groups, box, C_chunk, y_chunk):
    out = []
    for c, y in zip(C_chunk, y_chunk):
        y = int(y)
        row = minimal_k_star(W, b, y, c, groups=groups, box=box)
        gs_size, _ = grow_shrink_best_seed(
            W, b, y, c, groups=groups, seed_names=_GROW_SHRINK_SEEDS, box=box
        )
        row["gs"] = gs_size
        out.append(row)
    return out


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
        for key in ("activation", "weight", "product", "gs")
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


def run_dataset(ds: DatasetConfig, refit: bool = False) -> None:
    feat = load_features(feature_path(ds.key))
    is_train = feat["split"] == 0
    Z_tr = feat["features"][is_train]
    C_gt_tr = feat["concept_labels"][is_train]
    y_tr = feat["labels"][is_train].astype(int)
    Z_te, y_te = load_test_features_and_labels(feat)

    with open(ds.model_dir / "_probe.pkl", "rb") as f:
        prob_probe = pickle.load(f)

    if ds.has_real_groups:
        loader, default_root = DATASETS[ds.key]
        real_groups = loader(default_root).attribute_groups

        independent_probe_path = ds.model_dir / "_probe_independent.pkl"
        if independent_probe_path.exists():
            print(f"  loading cached independent (groups=[]) probe from {independent_probe_path}")
            with open(independent_probe_path, "rb") as f:
                logit_probe = pickle.load(f)
        else:
            print("  fitting independent (groups=[]) concept probe for the logit variant...")
            logit_probe = fit_concept_probe(Z_tr, C_gt_tr, groups=[])
            with open(independent_probe_path, "wb") as f:
                pickle.dump(logit_probe, f)

        reprs = {
            "prob": (prob_probe.logits(Z_tr), prob_probe.logits(Z_te), real_groups, None),
            "logit": (
                logit_probe.raw_activations(Z_tr), logit_probe.raw_activations(Z_te), [],
                (np.full(logit_probe.k, -np.inf), np.full(logit_probe.k, np.inf)),
            ),
            "relu": (
                np.maximum(0.0, logit_probe.raw_activations(Z_tr)),
                np.maximum(0.0, logit_probe.raw_activations(Z_te)), [],
                (np.zeros(logit_probe.k), np.full(logit_probe.k, np.inf)),
            ),
        }
        repr_titles = {
            "prob": "concepts as probabilities (one-hot)",
            "logit": "concepts as logits (independent)",
            "relu": "concepts as ReLU activations (independent)",
        }
    else:
        reprs = {
            "prob": (prob_probe.logits(Z_tr), prob_probe.logits(Z_te), [], None),
            "logit": (
                prob_probe.raw_activations(Z_tr), prob_probe.raw_activations(Z_te), [],
                (np.full(prob_probe.k, -np.inf), np.full(prob_probe.k, np.inf)),
            ),
            "relu": (
                np.maximum(0.0, prob_probe.raw_activations(Z_tr)),
                np.maximum(0.0, prob_probe.raw_activations(Z_te)), [],
                (np.zeros(prob_probe.k), np.full(prob_probe.k, np.inf)),
            ),
        }
        repr_titles = {
            "prob": "concepts as probabilities",
            "logit": "concepts as logits",
            "relu": "concepts as ReLU activations",
        }

    rng = np.random.default_rng(_SEED)
    idx = rng.choice(len(y_te), size=min(_N_SAMPLE, len(y_te)), replace=False)

    for repr_name, (C_tr, C_te, cert_groups, box) in reprs.items():
        for cfg in ds.sparsity_configs:
            lam = cfg.lam_for(repr_name)
            if lam is None:
                print(f"[{ds.key}/{repr_name}/{cfg.name}] {repr_name} lambda not yet calibrated "
                      f"(needs scan+bisect); skipping. Other cells are unaffected.")
                continue

            out_path = _OUT_DIR / f"kstar_cdf_{ds.key}_{repr_name}_{cfg.name}.pdf"
            if out_path.exists() and not refit:
                print(f"[{ds.key}/{repr_name}/{cfg.name}] {out_path} already present, skipping "
                      f"(pass --refit to recompute)")
                continue

            cached_path = ds.model_dir / cfg.cached_name
            if repr_name == "prob" and cached_path.exists():
                print(f"[{ds.key}/{repr_name}/{cfg.name}] loading cached {cached_path}")
                with open(cached_path, "rb") as f:
                    model = pickle.load(f)
                W, b = model.W, model.b
            else:
                print(f"[{ds.key}/{repr_name}/{cfg.name}] fitting fresh (lam={lam})...")
                W, b = cfg.fit_fn(C_tr, y_tr, lam)

            y_hat = np.argmax(C_te @ W.T + b, axis=1)
            print(f"[{ds.key}/{repr_name}/{cfg.name}] computing per-instance k* on {len(idx)} instances...")
            kstars = _per_instance_kstar(W, b, C_te[idx], y_hat[idx], cert_groups, box)

            title = f"{ds.display}, {repr_titles[repr_name]} ({cfg.name})"
            _plot_cdf(kstars, k_total=C_te.shape[1], title=title, out_path=out_path)


def main() -> None:
    args = sys.argv[1:]
    refit = "--refit" in args
    requested = [a for a in args if a != "--refit"] or list(_DATASETS)
    for key in requested:
        if key not in _DATASETS:
            raise SystemExit(f"unknown dataset {key!r}; choices: {list(_DATASETS)}")
        print(f"=== {key} ===")
        run_dataset(_DATASETS[key], refit=refit)


if __name__ == "__main__":
    main()
