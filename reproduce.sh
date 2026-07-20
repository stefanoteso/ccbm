#!/usr/bin/env bash
#
# Reproduce every table in the paper, end to end.
#
#   Table 1 (dataset statistics)      -- computed inline (Phase 0)
#   Table 2 (no-backbone k*)          -- results/kstar_sweep.csv
#                                        + results/q1_no_backbone*.csv / celeba_male.csv
#   Table 3 (real-backbone k*)        -- results/kstar_sweep_backbone.csv
#
# The per-dataset --lasso-lam / --group-lasso-lam values below are the
# F1-anchored sparsity levels the paper reports, pinned explicitly here for a
# faithful reproduction rather than left to train.py's own auto anchor search
# (which would re-derive a similar but not necessarily identical grid). Both
# flags share the same "larger lambda = sparser" convention.
#
# Heavy compute is capped at 10 of 12 cores (taskset -c 0-9). CLIP feature
# extraction is skipped when the .npz already exists (it is deterministic and,
# for CelebA, multi-hour). Set REFIT= to reuse cached models/probes instead of
# refitting from scratch:  REFIT= ./reproduce.sh
#
# Usage:  ./reproduce.sh        # fresh fit of every inference layer + probe
#         REFIT= ./reproduce.sh # reuse any cached models, only (re)build CSVs

set -euo pipefail
cd "$(dirname "$0")"

TASKSET="taskset -c 0-9"
REFIT="${REFIT---refit}"   # default: --refit (from scratch); `REFIT=` to reuse caches

# --- Phase 0: Table 1 (dataset statistics) -----------------------------------
echo "### Phase 0: Table 1 -- dataset statistics ###"
uv run python - <<'PY'
from ccbm.data import (load_cub, load_celeba, load_zoo, load_car_evaluation,
                       load_mushroom, load_nursery)
import numpy as np

def row(name, n_classes, n_concepts, n_categ, n_tr, n_val, n_te):
    print(f"{name:15s} classes={n_classes:4d}  concepts={n_concepts:4d}  categorical={n_categ:3d}  "
          f"train={n_tr:7d}  val={n_val:6d}  test={n_te:6d}")

d = load_cub("datasets/CUB_200_2011")
tr = int(d.split_is_train.sum())
row("CUB", len(d.class_names), d.concept_labels.shape[1], len(d.attribute_groups), tr, 0, len(d.labels) - tr)

d = load_celeba("datasets/CelebA")
row("CelebA", 2, d.attrs.shape[1] - 1, 0,
    int((d.split == 0).sum()), int((d.split == 1).sum()), int((d.split == 2).sum()))

for name, loader, root in [("Zoo", load_zoo, "datasets/zoo"),
                           ("Car Evaluation", load_car_evaluation, "datasets/car_evaluation"),
                           ("Mushroom", load_mushroom, "datasets/mushroom"),
                           ("Nursery", load_nursery, "datasets/nursery")]:
    d = loader(root)
    tr = int(d.split_is_train.sum())
    row(name, len(np.unique(d.labels)), d.concept_labels.shape[1], len(d.attribute_groups),
        tr, 0, len(d.labels) - tr)
PY

# --- Phase 1: CLIP features (needed for the real-backbone table only) --------
echo "### Phase 1: CLIP feature extraction (skipped if already cached) ###"
CLIP_MODEL="ViT-L-14-quickgelu"   # or ConvNext-Base; see embed.py's MODELS
DEVICE="cpu"                      # or cuda
ACCEL="cpu"                       # or gpu; must match DEVICE (see pyproject.toml's cpu/gpu extras)
[ -f features/cub_clip.npz ]    || $TASKSET uv run --extra features --extra "$ACCEL" python embed.py --dataset cub    --model "$CLIP_MODEL" --device "$DEVICE"
[ -f features/celeba_clip.npz ] || $TASKSET uv run --extra features --extra "$ACCEL" python embed.py --dataset celeba --model "$CLIP_MODEL" --device "$DEVICE"

# --- Phase 2: no-backbone inference layers (Table 2 Support/Footprint + models)
echo "### Phase 2: no-backbone inference layers ###"
$TASKSET uv run python train.py $REFIT --dataset cub \
    --lasso-lam 1.0 10.0 --group-lasso-lam 0.001 0.003 0.01 0.02 0.03
$TASKSET uv run python train.py $REFIT --dataset zoo \
    --lasso-lam 0.333 1.0 3.33 10.0 33.3
$TASKSET uv run python train.py $REFIT --dataset car \
    --lasso-lam 10.0 33.3 --group-lasso-lam 0.01 0.03 0.05
$TASKSET uv run python train.py $REFIT --dataset mushroom \
    --lasso-lam 33.3 100.0 333.0 1000.0 --group-lasso-lam 0.01 0.05 0.1 0.2
$TASKSET uv run python train.py $REFIT --dataset nursery \
    --lasso-lam 0.333 10.0 333.0 --group-lasso-lam 0.001 0.03
$TASKSET uv run python train.py $REFIT --dataset celeba --target Male \
    --lasso-lam 10000.0 3330.0 1000.0 333.0 100.0 33.3 10.0 1.0

# --- Phase 3: real-backbone concept probe + inference layers (Table 3 models) -
echo "### Phase 3: real-backbone concept probe + inference layers ###"
$TASKSET uv run python train.py $REFIT --backbone --dataset cub \
    --lasso-lam 10.0 6.67 5.0 3.33 2.5 1.43 1.0 --group-lasso-lam 0.001 0.003 0.01 0.02
$TASKSET uv run python train.py $REFIT --backbone --dataset celeba --target Male \
    --lasso-lam 10000.0 3330.0 1000.0 333.0 100.0 33.3 10.0 3.33 1.0

# --- Phase 4: k*/grow-shrink sweeps (Table 2 + Table 3 k* columns) -----------
echo "### Phase 4: k*/grow-shrink sweeps ###"
$TASKSET uv run python sweep.py             # -> results/kstar_sweep.csv          (Table 2)
$TASKSET uv run python sweep.py --backbone  # -> results/kstar_sweep_backbone.csv (Table 3)

# --- Phase 5: sparsity plots -------------------------------------------------
echo "### Phase 5: plots -> paper/figures/kstar_*.pdf ###"
uv run python plot_kstar_sparsity.py

echo "### DONE. Tables:"
echo "  Table 1 -> printed above (Phase 0)"
echo "  Table 2 -> results/kstar_sweep.csv + results/q1_no_backbone*.csv, results/celeba_male.csv"
echo "  Table 3 -> results/kstar_sweep_backbone.csv"
