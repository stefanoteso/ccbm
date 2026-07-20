"""Per-dataset, per-training-strategy plots: x-axis = training-time sparsity
(Support, avg. nonzero weights/class -- decreasing rightward, so "sparser"
reads left-to-right), y-axis = mean explanation size, one line per heuristic
strategy (k*(Act), k*(Wei), k*(Prod), grow_shrink). Lasso and group-lasso are
kept as SEPARATE plots (not merged onto one axis) since they are distinct
training-time mechanisms with their own sparsification curve -- dense is
included as the shared reference point in each.

Data sources: results/kstar_sweep.csv (k*/grow_shrink means, from
sweep.py) joined against each dataset's own per-config
results CSV (for Support) -- same two sources used to build the paper's
Table 2, so the plots are guaranteed consistent with it.

Usage:
    uv run python plot_kstar_sparsity.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_OUT_DIR = Path("paper/figures")

# (display name, kstar_sweep.csv dataset key, support-source csv,
#  {strategy_suffix: config list dense->sparsest} -- a dataset only gets a
#  "glasso" entry if it actually has group-lasso configs)
_DATASETS = [
    (
        "CelebA",
        "celeba",
        "results/celeba_male.csv",
        {
            "lasso": [
                "dense",
                "lasso_lam1.0",
                "lasso_lam10.0",
                "lasso_lam100.0",
                "lasso_lam1000.0",
                "lasso_lam10000.0",
            ],
        },
    ),
    (
        "CUB",
        "cub",
        "results/q1_no_backbone.csv",
        {
            "lasso": ["dense", "lasso_lam1.0", "lasso_lam10.0"],
            "glasso": [
                "dense",
                "grouplasso_lam0.001",
                "grouplasso_lam0.003",
                "grouplasso_lam0.01",
                "grouplasso_lam0.02",
                "grouplasso_lam0.03",
            ],
        },
    ),
    (
        "Zoo",
        "zoo",
        "results/q1_no_backbone_zoo.csv",
        {
            "lasso": [
                "dense",
                "lasso_lam0.333",
                "lasso_lam1.0",
                "lasso_lam3.33",
                "lasso_lam10.0",
            ],
        },
    ),
    (
        "Car Evaluation",
        "car",
        "results/q1_no_backbone_car.csv",
        {
            "lasso": ["dense", "lasso_lam10.0", "lasso_lam33.3"],
            "glasso": [
                "dense",
                "grouplasso_lam0.01",
                "grouplasso_lam0.03",
                "grouplasso_lam0.05",
            ],
        },
    ),
    (
        "Mushroom",
        "mushroom",
        "results/q1_no_backbone_mushroom.csv",
        {
            "lasso": [
                "dense",
                "lasso_lam33.3",
                "lasso_lam100.0",
                "lasso_lam333.0",
                "lasso_lam1000.0",
            ],
            "glasso": [
                "dense",
                "grouplasso_lam0.01",
                "grouplasso_lam0.05",
                "grouplasso_lam0.1",
                "grouplasso_lam0.2",
            ],
        },
    ),
    (
        "Nursery",
        "nursery",
        "results/q1_no_backbone_nursery.csv",
        {
            "lasso": ["dense", "lasso_lam0.333", "lasso_lam10.0", "lasso_lam333.0"],
            "glasso": ["dense", "grouplasso_lam0.001", "grouplasso_lam0.03"],
        },
    ),
]

_STRATEGY_TITLE = {"lasso": "Lasso", "glasso": "Group Lasso"}

_SERIES = [
    ("act_mean", "TopK-Act ($k^\\star$)", "o", "#1b9e77"),
    ("wei_mean", "TopK-Wei ($k^\\star$)", "s", "#d95f02"),
    ("prod_mean", "TopK-Prod ($k^\\star$)", "^", "#7570b3"),
    ("gs_mean", "grow-shrink", "D", "#e7298a"),
]


def _load_kstar(path: str = "results/kstar_sweep.csv") -> dict[tuple[str, str], dict]:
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


def plot_strategy(
    name: str,
    ds_key: str,
    strategy: str,
    support_csv: str,
    configs: list[str],
    kstar: dict[tuple[str, str], dict],
    out_dir: Path,
) -> None:
    support = _load_support(support_csv)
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
    out_path = out_dir / f"kstar_{ds_key}_{strategy}.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> None:
    kstar = _load_kstar()
    for name, ds_key, support_csv, strategies in _DATASETS:
        print(f"{name}...")
        for strategy, configs in strategies.items():
            plot_strategy(name, ds_key, strategy, support_csv, configs, kstar, _OUT_DIR)


if __name__ == "__main__":
    main()
