"""Shared machinery for the result tables: concept-F1 evaluation, per-dataset
CSV resumption, and the CSV/LaTeX writers.

The two accuracy tables (prob_vs_logit.py, enet_vs_glasso.py) use all of it;
the two aggregation-only tables (explanation_sizes.py, algo_tables.py) use the
writers. Both accuracy tables report MICRO-averaged F1 against the same
ground-truth concept labels, and both are resumable per dataset, so keeping
one copy is what stops them reporting the same quantity two subtly different
ways.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


def hard_by_groups(
    probs: np.ndarray, groups: list[np.ndarray], ungrouped_idx: np.ndarray
) -> np.ndarray:
    """(N, k) one-hot-per-group / thresholded-per-standalone-attribute hard
    predictions, matching ConceptProbe.hard_labels' convention but usable on
    ANY probability matrix against an EXTERNAL group structure (needed to
    evaluate the independent probe's per-concept sigmoids categorically,
    since that probe's own .groups is empty)."""
    hard = np.zeros_like(probs)
    if ungrouped_idx.size:
        hard[:, ungrouped_idx] = (probs[:, ungrouped_idx] > 0.5).astype(float)
    for g in groups:
        winner = g[np.argmax(probs[:, g], axis=1)]
        hard[np.arange(probs.shape[0]), winner] = 1.0
    return hard


def concept_micro_f1(
    C_gt: np.ndarray, probs: np.ndarray, real_groups: list[np.ndarray]
) -> float:
    """Micro F1 of `probs` against ground-truth concept labels, scored
    categorically against `real_groups` (the dataset's own one-hot structure,
    not the probe's)."""
    grouped = np.zeros(C_gt.shape[1], dtype=bool)
    for g in real_groups:
        grouped[g] = True
    hard = hard_by_groups(probs, real_groups, np.nonzero(~grouped)[0])
    return float(f1_score(C_gt, hard, average="micro", zero_division=0))


def micro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="micro", zero_division=0))


def build_rows(csv_path: Path, all_keys, requested, refit, run_dataset, skip=None) -> list[dict]:
    """Per-dataset resumable driver: run `run_dataset(key)` for each requested
    dataset not already in `csv_path`. Rows for datasets NOT in `requested`
    are always kept, so rerunning one dataset never drops another's results.
    `skip` maps a dataset key to the reason it doesn't belong in this table."""
    skip = skip or {}
    existing = []
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            existing = list(csv.DictReader(f))
    done = {r["dataset"] for r in existing}

    rows = [r for r in existing if r["dataset"] not in requested]
    for key in requested:
        if key not in all_keys:
            choices = [k for k in all_keys if k not in skip]
            raise SystemExit(f"unknown dataset {key!r}; choices: {choices}")
        if key in skip:
            print(f"=== {key}: skipped ({skip[key]}) ===")
            continue
        if key in done and not refit:
            print(f"=== {key} already in {csv_path}, skipping (pass --refit to recompute) ===")
            rows.extend(r for r in existing if r["dataset"] == key)
            continue
        print(f"=== {key} ===")
        rows.extend(run_dataset(key))
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    """Rows reloaded from an existing CSV carry their numbers as strings; cast
    the F1 fields back to float before writing, so the .tex writer's format
    specs work on old and new rows alike."""
    for r in rows:
        for key in fields:
            if key.endswith("_f1"):
                r[key] = float(r[key])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def write_tex(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}")
