"""Mean explanation size per algorithm, as a percentage of the bottleneck --
the paper's dense/ENet/GLasso comparison table.

Pure aggregation: reads the per-instance k* dumps the CDF phases already wrote
to results/kstar/, so it recomputes nothing and must agree with the plots by
construction. Run it after Phases 7-9.

The bottleneck size b comes from the cell's cached fit (W.shape[1]) rather
than the dump, which stores only k* per instance.

Output: results/explanation_sizes.{csv,tex}.

Usage:
    uv run python explanation_sizes.py
"""

from __future__ import annotations

import csv
import pickle
from pathlib import Path

import numpy as np

from ccbm.cdf import KSTAR_DIR, fit_cache_path, kstar_path
from ccbm.tables import write_csv, write_tex

_CSV_PATH = Path("results/explanation_sizes.csv")
_TEX_PATH = Path("results/explanation_sizes.tex")
_CSV_FIELDS = ["dataset", "regime", "cell", "repr", "penalty", "k_total", "n", "algo",
               "mean_size", "mean_size_pct"]
_PENALTIES = ("dense", "enet", "glasso")

# (column header, regime, cell key, repr) in the table's own left-to-right
# order. The regular CBMs use probabilistic activations and the VLM-CBMs raw
# cosine similarities, matching Q2's setup.
_CBM_COLUMNS = [
    (r"\Derm", "backbone", "derm7pt", "prob"),
    (r"\WBC", "backbone", "wbcatt", "prob"),
    (r"\CUB", "backbone", "cub", "prob"),
]
_VLM_COLUMNS = [
    (r"\LFCBM", "vlm", "lfcbm_cub_filtered", "sim"),
    (r"\VLGCBM", "vlm", "vlgcbm_cub_filtered", "sim"),
    (r"\LaBo", "vlm", "labo_cub_filtered", "sim"),
]
# Table column order within each dataset block, as (dump key, header).
_ALGOS = [("activation", r"{\sc Act}"), ("weight", r"{\sc Wei}"),
          ("product", r"{\sc Prod}"), ("gs", r"\OurExactAlgorithm")]


def _k_total(regime: str, key: str, repr_name: str, penalty: str) -> int | None:
    path = fit_cache_path(regime, key, repr_name, penalty)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return int(pickle.load(f)["W"].shape[1])


def cell_rows(regime: str, key: str, repr_name: str, penalty: str) -> list[dict]:
    """One row per algorithm for this cell, or [] if it was never computed."""
    dump = kstar_path(regime, key, repr_name, penalty)
    if not dump.exists():
        print(f"  (skipping {dump.stem} -- no k* dump; run the CDF phase first)", flush=True)
        return []
    k_total = _k_total(regime, key, repr_name, penalty)
    if k_total is None:
        print(f"  (skipping {dump.stem} -- no cached fit, so b is unknown)", flush=True)
        return []
    with open(dump) as f:
        records = list(csv.DictReader(f))
    rows = []
    for algo, _label in _ALGOS:
        sizes = np.array([int(r[algo]) for r in records], dtype=float)
        rows.append({
            "dataset": key, "regime": regime, "cell": dump.stem, "repr": repr_name,
            "penalty": penalty, "k_total": k_total, "n": len(sizes), "algo": algo,
            "mean_size": round(float(sizes.mean()), 4),
            "mean_size_pct": round(100.0 * float(sizes.mean()) / k_total, 1),
        })
    return rows


def collect() -> list[dict]:
    """Every (cell, penalty) that has a dump on disk, not just the table's."""
    rows = []
    for dump in sorted(KSTAR_DIR.glob("*.csv")):
        regime, rest = dump.stem.split("_", 1)
        key, repr_name, penalty = rest.rsplit("_", 2)
        rows.extend(cell_rows(regime, key, repr_name, penalty))
    return rows


def _block(columns, indexed) -> list[str]:
    """The six rows of one half of the table: a header pair naming the
    datasets and their bottleneck sizes, then one line per penalty."""
    head = " ".join(f"& \\multicolumn{{4}}{{c}}{{{name} ($b = {indexed.get((r, k, rp, 'dense'), {}).get('k_total', '?')}$)}}"
                    for name, r, k, rp in columns)
    algos = "".join(f" & {label}" for _key, label in _ALGOS) * len(columns)
    lines = [f"        {head} \\\\",
             "        " + "".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(columns))),
             f"       {algos} \\\\",
             r"        \midrule"]
    for penalty in _PENALTIES:
        cells = []
        for _name, regime, key, repr_name in columns:
            dense = indexed.get((regime, key, repr_name, "dense"))
            for algo, _label in _ALGOS:
                r = indexed.get((regime, key, repr_name, penalty))
                if r is None or algo not in r["by_algo"]:
                    cells.append("--")
                    continue
                v = r["by_algo"][algo]
                # Best in column across the three penalties.
                column = [indexed[(regime, key, repr_name, p)]["by_algo"][algo]
                          for p in _PENALTIES
                          if indexed.get((regime, key, repr_name, p))
                          and algo in indexed[(regime, key, repr_name, p)]["by_algo"]]
                txt = f"{v:.1f}"
                if penalty != "dense" and dense and algo in dense["by_algo"] \
                        and v >= dense["by_algo"][algo]:
                    txt = rf"\textcolor{{red}}{{{txt}}}"   # no shrinkage vs dense
                if v == min(column):
                    txt = rf"\textbf{{{txt}}}"
                cells.append(txt)
        label = {"dense": "dense", "enet": r"\ENet", "glasso": r"\GLasso"}[penalty]
        lines.append(f"        {label:8s} & " + " & ".join(cells) + r" \\")
    return lines


def _tex_lines(rows: list[dict]) -> list[str]:
    indexed: dict[tuple, dict] = {}
    for r in rows:
        k = (r["regime"], r["dataset"], r["repr"], r["penalty"])
        e = indexed.setdefault(k, {"k_total": r["k_total"], "by_algo": {}})
        e["by_algo"][r["algo"]] = r["mean_size_pct"]

    lines = [r"\begin{tabular}{l cccc cccc cccc}", r"    \toprule"]
    lines += _block(_CBM_COLUMNS, indexed)
    lines += [r"    \midrule", r"    \midrule"]
    lines += _block(_VLM_COLUMNS, indexed)
    return lines + [r"    \bottomrule", r"\end{tabular}"]


def main() -> None:
    rows = collect()
    if not rows:
        raise SystemExit("no k* dumps found under results/kstar/ -- run the CDF phases first")
    write_csv(_CSV_PATH, _CSV_FIELDS, rows)
    write_tex(_TEX_PATH, _tex_lines(rows))


if __name__ == "__main__":
    main()
