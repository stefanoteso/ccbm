"""Redraw every FCC panel from the per-instance k* dumps, without recomputing
anything.

The certification is the expensive part and it is already on disk: the CDF
phases write results/kstar/<cell>.csv alongside each plot. This reads those
back and re-renders, so restyling the figures costs seconds instead of a full
run. Nothing here touches a model, an oracle or a lambda.

The bottleneck size b is not in the dump, so it comes from the cell's cached
fit. The Selective CBM cells have no cached fit (their layer is fitted jointly
by kstar_cdf.py and not stored), so b falls back to another cell of the same
dataset, which shares the same bottleneck.

Usage:
    uv run python replot.py                 # every dump
    uv run python replot.py backbone_cub    # only cells whose name starts thus
"""

from __future__ import annotations

import csv
import pickle
import sys

import numpy as np

from ccbm.cdf import KSTAR_DIR, OUT_DIR, SERIES, fit_cache_path, plot_cdf

# dump stem -> the plot filename the paper includes. The three drivers build
# these names themselves; only the linear regime drops its repr from the path.
def _plot_name(regime: str, key: str, repr_name: str, penalty: str) -> str:
    if regime == "linear":
        return f"kstar_cdf_linear_{key}_{penalty}.pdf"
    if regime == "vlm":
        return f"kstar_cdf_vlm_{key}_{penalty}.pdf"
    return f"kstar_cdf_{key}_{repr_name}_{penalty}.pdf"


def _parse(stem: str) -> tuple[str, str, str, str]:
    regime, rest = stem.split("_", 1)
    key, repr_name, penalty = rest.rsplit("_", 2)
    return regime, key, repr_name, penalty


def _k_total(regime: str, key: str, repr_name: str, penalty: str,
             fallback: dict[tuple[str, str], int]) -> int | None:
    path = fit_cache_path(regime, key, repr_name, penalty)
    if path.exists():
        with open(path, "rb") as f:
            return int(pickle.load(f)["W"].shape[1])
    return fallback.get((regime, key))


def main() -> None:
    prefixes = sys.argv[1:]
    dumps = sorted(KSTAR_DIR.glob("*.csv"))
    if not dumps:
        raise SystemExit(f"no k* dumps under {KSTAR_DIR} -- run the CDF phases first")

    # One pass to learn each dataset's b from whichever of its cells has a fit.
    fallback: dict[tuple[str, str], int] = {}
    for d in dumps:
        regime, key, repr_name, penalty = _parse(d.stem)
        path = fit_cache_path(regime, key, repr_name, penalty)
        if path.exists() and (regime, key) not in fallback:
            with open(path, "rb") as f:
                fallback[(regime, key)] = int(pickle.load(f)["W"].shape[1])

    n = 0
    for d in dumps:
        if prefixes and not any(d.stem.startswith(p) for p in prefixes):
            continue
        regime, key, repr_name, penalty = _parse(d.stem)
        k_total = _k_total(regime, key, repr_name, penalty, fallback)
        if k_total is None:
            print(f"  (skipping {d.stem} -- no cached fit anywhere for this dataset, "
                  f"so b is unknown)", flush=True)
            continue
        with open(d) as f:
            rows = list(csv.DictReader(f))
        kstars = {key_: np.array([int(r[key_]) for r in rows])
                  for key_, *_ in SERIES}
        plot_cdf(kstars, k_total=k_total,
                 out_path=OUT_DIR / _plot_name(regime, key, repr_name, penalty))
        n += 1
    print(f"redrew {n} panels from {KSTAR_DIR}")


if __name__ == "__main__":
    main()
