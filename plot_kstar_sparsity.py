"""Per-dataset, per-training-strategy plots: x-axis = training-time sparsity
(Support, avg. nonzero weights/class -- decreasing rightward, so "sparser"
reads left-to-right), y-axis = mean explanation size, one line per heuristic
strategy (k*(Act), k*(Wei), k*(Prod), grow_shrink). Lasso and group-lasso are
kept as SEPARATE plots (not merged onto one axis) since they are distinct
training-time mechanisms with their own sparsification curve -- dense is
included as the shared reference point in each.

The set of configs plotted per dataset/strategy is derived from whatever is
actually present in the results CSV (split by name prefix: "grouplasso_lam*"
-> glasso, everything else -> lasso), not a hardcoded lambda list -- so this
script never needs editing when train.py's F1-anchored --lasso-lam/
--group-lasso-lam grid changes.

Two regimes, mirroring train.py/sweep.py:
  * no-backbone: results/kstar_sweep.csv (k*/grow_shrink, from sweep.py)
    joined against each dataset's own per-config results CSV (for Support) --
    same two sources used to build the paper's Table 2.
  * real-backbone: results/kstar_sweep_backbone.csv (k*/grow_shrink, from
    sweep.py --backbone) joined against Support computed directly from the
    cached TrainedCBM models (models/cub_backbone, models/celeba_backbone),
    since that regime has no separate per-config results CSV.

Usage:
    uv run python plot_kstar_sparsity.py
"""

from __future__ import annotations

import csv
import pickle
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ccbm.adapter import TrainedCBM  # noqa: F401 -- needed so pickle.load can resolve it

_OUT_DIR = Path("paper/figures")

# (display name, kstar_sweep.csv dataset key, support-source csv)
_DATASETS = [
    ("CelebA", "celeba", "results/celeba_no_backbone.csv"),
    ("CUB", "cub", "results/cub_no_backbone.csv"),
    ("Zoo", "zoo", "results/zoo_no_backbone.csv"),
    ("Car Evaluation", "car", "results/car_no_backbone.csv"),
    ("Mushroom", "mushroom", "results/mushroom_no_backbone.csv"),
    ("Nursery", "nursery", "results/nursery_no_backbone.csv"),
]

# (display name, kstar_sweep_backbone.csv dataset key, cached-models dir --
# models/<dataset>_backbone, same convention train.py/sweep.py use)
_BACKBONE_DATASETS = [
    ("CUB", "cub", "models/cub_backbone"),
    ("CelebA", "celeba", "models/celeba_backbone"),
]

_STRATEGY_TITLE = {"lasso": "Lasso", "glasso": "Group Lasso"}

_SERIES = [
    ("act_mean", "TopK-Act ($k^\\star$)", "o", "#1b9e77"),
    ("wei_mean", "TopK-Wei ($k^\\star$)", "s", "#d95f02"),
    ("prod_mean", "TopK-Prod ($k^\\star$)", "^", "#7570b3"),
    ("gs_mean", "grow-shrink", "D", "#e7298a"),
]


def _load_kstar(path: str) -> dict[tuple[str, str], dict]:
    out = {}
    for row in csv.DictReader(open(path)):
        cfg = row["config"].split(" / ")[1]
        out[(row["dataset"], cfg)] = row
    return out


def _load_support(path: str) -> dict[str, float]:
    out = {}
    for row in csv.DictReader(open(path)):
        out[row["sparsity"]] = float(row["avg_nonzero_weights_per_class"])
    return out


def _load_backbone_support(cache_dir: str, configs: list[str]) -> dict[str, float]:
    """Support isn't in a CSV for the real-backbone regime (train.py --backbone
    caches TrainedCBM models but writes no results CSV) -- compute it directly
    from each cached model's W, same formula as everywhere else in the codebase."""
    out = {}
    for cfg in configs:
        model_path = Path(cache_dir) / f"{cfg}.pkl"
        if not model_path.exists():
            continue
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        out[cfg] = float(np.mean(np.sum(model.W != 0, axis=1)))
    return out


def _strategies_for_dataset(kstar: dict[tuple[str, str], dict], ds_key: str) -> dict[str, list[str]]:
    """Split every config actually present for `ds_key` in `kstar` into
    strategies by name prefix, with "dense" included in each as the shared
    reference point. A strategy is omitted entirely if the dataset has no
    configs of that kind (e.g. no group-lasso sweep)."""
    all_cfgs = [cfg for ds, cfg in kstar if ds == ds_key]
    has_dense = "dense" in all_cfgs
    glasso = [c for c in all_cfgs if c.startswith("grouplasso_lam")]
    lasso = [c for c in all_cfgs if c.startswith("lasso_lam")]

    strategies = {}
    if lasso:
        strategies["lasso"] = (["dense"] if has_dense else []) + lasso
    if glasso:
        strategies["glasso"] = (["dense"] if has_dense else []) + glasso
    return strategies


def plot_strategy(
    name: str,
    ds_key: str,
    strategy: str,
    support: dict[str, float],
    configs: list[str],
    kstar: dict[tuple[str, str], dict],
    out_dir: Path,
    file_suffix: str = "",
) -> None:
    points = []
    for cfg in configs:
        if (ds_key, cfg) not in kstar or cfg not in support:
            print(f"  (skipping {name}/{strategy}/{cfg}: missing data)")
            continue
        row = kstar[(ds_key, cfg)]
        points.append((support[cfg], row))
    points.sort(key=lambda p: -p[0])  # dense (high support) first

    x = [p[0] for p in points]
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for key, label, marker, color in _SERIES:
        y = [float(p[1][key]) for p in points]
        ax.plot(
            x, y, marker=marker, color=color, label=label, linewidth=1.5, markersize=5
        )

    ax.set_xlabel("Support (avg. nonzero weights / class)")
    ax.set_ylabel("Mean explanation size")
    ax.set_yscale("log")
    ax.invert_xaxis()  # sparser (lower support) reads left-to-right
    ax.set_title(f"{name} ({_STRATEGY_TITLE[strategy]})")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"kstar_{ds_key}{file_suffix}_{strategy}.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> None:
    kstar = _load_kstar("results/kstar_sweep.csv")
    for name, ds_key, support_csv in _DATASETS:
        print(f"{name}...")
        strategies = _strategies_for_dataset(kstar, ds_key)
        if not strategies:
            print(f"  (no lasso_lam*/grouplasso_lam* configs found for {ds_key!r} in kstar_sweep.csv)")
            continue
        support = _load_support(support_csv)
        for strategy, configs in strategies.items():
            plot_strategy(name, ds_key, strategy, support, configs, kstar, _OUT_DIR)

    kstar_backbone = _load_kstar("results/kstar_sweep_backbone.csv")
    for name, ds_key, cache_dir in _BACKBONE_DATASETS:
        print(f"{name} (real-backbone)...")
        strategies = _strategies_for_dataset(kstar_backbone, ds_key)
        if not strategies:
            print(f"  (no lasso_lam*/grouplasso_lam* configs found for {ds_key!r} in kstar_sweep_backbone.csv)")
            continue
        all_configs = sorted({c for cs in strategies.values() for c in cs})
        support = _load_backbone_support(cache_dir, all_configs)
        for strategy, configs in strategies.items():
            plot_strategy(
                name, ds_key, strategy, support, configs, kstar_backbone, _OUT_DIR,
                file_suffix="_backbone",
            )


if __name__ == "__main__":
    main()
