#!/usr/bin/env bash
#
# Reproduce every table in the paper, end to end.
#
#   Table 1 (dataset statistics)      -- computed inline (Phase 0)
#   Table 2 (no-backbone k*)          -- results/kstar_sweep.csv
#                                        + results/<dataset>_no_backbone.csv
#   Table 3 (real-backbone k*)        -- results/kstar_sweep_backbone.csv
#
# --lasso-lam / --group-lasso-lam are left unset below, so train.py's own
# auto anchor search (_pick_lam) picks the F1-anchored sparsity grid inline
# against each run's actual training data -- see train.py's module docstring.
#
# Heavy compute uses WORKERS cores (taskset + train.py/sweep.py's --workers;
# default 10, set e.g. WORKERS=64 on a bigger machine). CLIP feature
# extraction is skipped when the .npz already exists (it is deterministic and,
# for CelebA, multi-hour). Set REFIT= to reuse cached models/probes instead of
# refitting from scratch:  REFIT= ./reproduce.sh
#
# Datasets: cub, celeba, zoo, car, mushroom, nursery, derm7pt, wbcatt (see
# ccbm.data.DATASETS/BACKBONE_DATASETS). Phase -1 below downloads everything
# it can script; two datasets need a manual step it cannot automate:
#   * CelebA needs the `kaggle` CLI configured with credentials (its own
#     source is a Google-Drive share with no stable scriptable URL).
#   * Derm7pt needs a registration form at derm.cs.sfu.ca (a username/
#     password are emailed manually) -- there is no anonymous download.
# Every later phase SKIPS a dataset gracefully (train.py/sweep.py raise
# FileNotFoundError, caught per-dataset) if its data isn't present, so a
# missing CelebA/Derm7pt doesn't block the rest of the pipeline.
#
# Usage:  ./reproduce.sh                  # download what's missing, then fit everything
#         REFIT= ./reproduce.sh           # reuse any cached models, only (re)build CSVs
#         WORKERS=64 ./reproduce.sh       # use 64 cores instead of the default 10
#         SKIP_DOWNLOAD=1 ./reproduce.sh  # skip Phase -1 entirely

set -euo pipefail
cd "$(dirname "$0")"

WORKERS="${WORKERS:-10}"
TASKSET="taskset -c 0-$((WORKERS - 1))"
REFIT="${REFIT---refit}"   # default: --refit (from scratch); `REFIT=` to reuse caches

# --- Phase -1: download datasets (idempotent, skipped if already present) ---
if [ -z "${SKIP_DOWNLOAD:-}" ]; then
echo "### Phase -1: downloading datasets (skipped where already present) ###"

# UCI sets: direct zip download, no auth needed.
download_uci() {
    local id="$1" slug="$2" dir="$3" marker="$4"
    if [ -f "datasets/$dir/$marker" ]; then
        echo "  datasets/$dir/$marker already present, skipping"
        return
    fi
    echo "  downloading UCI $slug -> datasets/$dir/ ..."
    mkdir -p "datasets/$dir"
    if curl -sL --fail "https://archive.ics.uci.edu/static/public/$id/$slug.zip" -o "/tmp/$slug.zip"; then
        unzip -oq "/tmp/$slug.zip" -d "datasets/$dir"
        rm -f "/tmp/$slug.zip"
    else
        echo "  WARNING: download failed for $slug, skipping"
    fi
}
download_uci 111 zoo zoo zoo.data
download_uci 19 "car+evaluation" car_evaluation car.data
download_uci 73 mushroom mushroom agaricus-lepiota.data
download_uci 76 nursery nursery nursery.data

# CUB-200-2011: direct tgz download (the archive's own top level already has
# both "attributes.txt" and "CUB_200_2011/", matching ccbm.data.load_cub's
# expected root/attributes.txt + root/CUB_200_2011/... layout as-is).
if [ -f datasets/CUB_200_2011/attributes.txt ]; then
    echo "  datasets/CUB_200_2011 already present, skipping"
else
    echo "  downloading CUB-200-2011 (~1.1GB)..."
    mkdir -p datasets/CUB_200_2011
    if curl -L --fail "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz" -o /tmp/CUB_200_2011.tgz; then
        tar xzf /tmp/CUB_200_2011.tgz -C datasets/CUB_200_2011
        rm -f /tmp/CUB_200_2011.tgz
    else
        echo "  WARNING: CUB-200-2011 download failed, skipping"
    fi
fi

# CelebA: Kaggle-mirrored (matches ccbm.data.load_celeba's expected CSV
# layout) -- needs the kaggle CLI + credentials (~/.kaggle/kaggle.json), no
# fully anonymous/scriptable source exists.
if [ -f datasets/CelebA/list_attr_celeba.csv ]; then
    echo "  datasets/CelebA already present, skipping"
elif command -v kaggle >/dev/null 2>&1; then
    echo "  downloading CelebA via kaggle CLI (this is large, be patient)..."
    mkdir -p datasets/CelebA
    if kaggle datasets download -d jessicali9530/celeba-dataset -p datasets/CelebA --unzip; then
        # the kaggle mirror sometimes double-nests img_align_celeba/img_align_celeba/
        if [ -d datasets/CelebA/img_align_celeba/img_align_celeba ]; then
            mv datasets/CelebA/img_align_celeba/img_align_celeba/* datasets/CelebA/img_align_celeba/
            rmdir datasets/CelebA/img_align_celeba/img_align_celeba
        fi
    else
        echo "  WARNING: kaggle download failed, skipping"
    fi
else
    echo "  MANUAL STEP for CelebA: pip install kaggle, set up ~/.kaggle/kaggle.json, then:"
    echo "    kaggle datasets download -d jessicali9530/celeba-dataset -p datasets/CelebA --unzip"
    echo "  skipping for now."
fi

# WBCAtt: attribute CSVs are directly wget-able (MIT licensed, from
# github.com/apple2373/wbcatt); images are a separate ~280MB Mendeley zip
# whose top-level folder is already "PBC_dataset_normal_DIB/", matching the
# CSVs' `path` column as-is when unzipped straight into datasets/WBCAtt/.
if [ -f datasets/WBCAtt/pbc_attr_v1_train.csv ]; then
    echo "  datasets/WBCAtt attribute CSVs already present, skipping"
else
    echo "  downloading WBCAtt attribute CSVs..."
    mkdir -p datasets/WBCAtt
    for split in train val test; do
        curl -sL --fail \
            "https://raw.githubusercontent.com/apple2373/wbcatt/main/submission/pbc_attr_v1_${split}.csv" \
            -o "datasets/WBCAtt/pbc_attr_v1_${split}.csv" \
            || echo "  WARNING: failed to download pbc_attr_v1_${split}.csv"
    done
fi
if [ -d datasets/WBCAtt/PBC_dataset_normal_DIB ]; then
    echo "  datasets/WBCAtt images already present, skipping"
else
    echo "  downloading WBCAtt images (~280MB, from Mendeley)..."
    if curl -L --fail \
        "https://data.mendeley.com/public-files/datasets/snkd93bnjr/files/2fc38728-2ae7-4a62-a857-032af82334c3/file_downloaded" \
        -o /tmp/PBC_dataset_normal_DIB.zip; then
        unzip -oq /tmp/PBC_dataset_normal_DIB.zip -d datasets/WBCAtt
        rm -f /tmp/PBC_dataset_normal_DIB.zip
    else
        echo "  WARNING: WBCAtt image download failed, skipping"
    fi
fi

# Derm7pt: no scriptable/anonymous download -- derm.cs.sfu.ca emails a
# username/password after a manual form submission.
if [ -f datasets/Derm7pt/meta/meta.csv ]; then
    echo "  datasets/Derm7pt already present, skipping"
else
    echo "  MANUAL STEP for Derm7pt (no automated download exists):"
    echo "    1. Submit the password request form at https://derm.cs.sfu.ca/Download.html"
    echo "    2. Once you receive the emailed credentials, download release_v0 and unzip it"
    echo "       so that datasets/Derm7pt/meta/meta.csv exists."
    echo "  skipping for now -- later phases will skip Derm7pt too."
fi

echo
fi  # SKIP_DOWNLOAD

# --- Phase 0: Table 1 (dataset statistics) -----------------------------------
echo "### Phase 0: Table 1 -- dataset statistics ###"
uv run python - <<'PY'
from ccbm.data import DATASETS
import numpy as np

def row(name, n_classes, n_concepts, n_categ, n_tr, n_val, n_te):
    print(f"{name:15s} classes={n_classes:4d}  concepts={n_concepts:4d}  categorical={n_categ:3d}  "
          f"train={n_tr:7d}  val={n_val:6d}  test={n_te:6d}")

for name, key in [("CUB", "cub"), ("CelebA", "celeba"), ("Zoo", "zoo"),
                   ("Car Evaluation", "car"), ("Mushroom", "mushroom"),
                   ("Nursery", "nursery"), ("Derm7pt", "derm7pt"), ("WBCAtt", "wbcatt")]:
    loader, root = DATASETS[key]
    try:
        d = loader(root)
    except (FileNotFoundError, NotADirectoryError) as e:
        print(f"{name:15s} (skipped: {e})")
        continue
    row(name, len(d.class_names), d.concept_labels.shape[1], len(d.attribute_groups),
        int((d.split == 0).sum()), int((d.split == 1).sum()), int((d.split == 2).sum()))
PY

# --- Phase 1: CLIP features (needed for the real-backbone table only) --------
echo "### Phase 1: CLIP feature extraction (skipped if already cached, or if the dataset's images aren't present) ###"
# ViT-L-14-quickgelu (OpenAI's original weights) is what every reported
# result/table uses (Phase 3 below only reads this one -- see
# ccbm.features.DEFAULT_CLIP_MODEL). ConvNext-Base (LAION-trained) is for
# the future natural-CAXp outer-approximation work; extracted here too
# (both go through open_clip -- see embed.py) purely so it's ready in
# advance and this script doesn't need a second full run later.
CLIP_MODEL="ViT-L-14-quickgelu"
CLIP_MODEL_SLUG="vit-l-14-quickgelu"  # must match ccbm.features.feature_path's model.lower()
CONVNEXT_MODEL="ConvNext-Base"
CONVNEXT_MODEL_SLUG="convnext-base"
DEVICE="cpu"                      # or cuda
ACCEL="cpu"                       # or gpu; must match DEVICE (see pyproject.toml's cpu/gpu extras)

extract_features() {
    local dataset="$1" data_dir="$2" marker="$3" model="$4" model_slug="$5"
    if [ -f "features/${dataset}_${model_slug}_clip.npz" ]; then
        return
    fi
    # -e (not -f): some markers are directories (e.g. WBCAtt's image folder).
    if [ ! -e "datasets/$data_dir/$marker" ]; then
        echo "  (skipping $dataset/$model CLIP extraction -- datasets/$data_dir/$marker not present)"
        return
    fi
    $TASKSET uv run --extra features --extra "$ACCEL" python embed.py \
        --dataset "$dataset" --model "$model" --device "$DEVICE"
}
extract_features cub CUB_200_2011 attributes.txt "$CLIP_MODEL" "$CLIP_MODEL_SLUG"
extract_features cub CUB_200_2011 attributes.txt "$CONVNEXT_MODEL" "$CONVNEXT_MODEL_SLUG"
extract_features celeba CelebA list_attr_celeba.csv "$CLIP_MODEL" "$CLIP_MODEL_SLUG"
extract_features celeba CelebA list_attr_celeba.csv "$CONVNEXT_MODEL" "$CONVNEXT_MODEL_SLUG"
extract_features derm7pt Derm7pt meta/meta.csv "$CLIP_MODEL" "$CLIP_MODEL_SLUG"
extract_features derm7pt Derm7pt meta/meta.csv "$CONVNEXT_MODEL" "$CONVNEXT_MODEL_SLUG"
extract_features wbcatt WBCAtt PBC_dataset_normal_DIB "$CLIP_MODEL" "$CLIP_MODEL_SLUG"
extract_features wbcatt WBCAtt PBC_dataset_normal_DIB "$CONVNEXT_MODEL" "$CONVNEXT_MODEL_SLUG"

# --- Phase 2: no-backbone inference layers (Table 2 Support/Footprint + models)
echo "### Phase 2: no-backbone inference layers (skipped per-dataset if its data isn't present) ###"
train_no_backbone() {
    local dataset="$1" data_dir="$2" marker="$3"
    if [ ! -e "datasets/$data_dir/$marker" ]; then
        echo "  (skipping $dataset -- datasets/$data_dir/$marker not present)"
        return
    fi
    $TASKSET uv run python train.py $REFIT --workers "$WORKERS" --dataset "$dataset"
}
train_no_backbone cub CUB_200_2011 attributes.txt
train_no_backbone zoo zoo zoo.data
train_no_backbone car car_evaluation car.data
train_no_backbone mushroom mushroom agaricus-lepiota.data
train_no_backbone nursery nursery nursery.data
train_no_backbone celeba CelebA list_attr_celeba.csv
train_no_backbone derm7pt Derm7pt meta/meta.csv
train_no_backbone wbcatt WBCAtt pbc_attr_v1_train.csv

# --- Phase 3: real-backbone concept probe + inference layers (Table 3 models) -
echo "### Phase 3: real-backbone concept probe + inference layers (skipped per-dataset if its features aren't present) ###"
train_backbone() {
    local dataset="$1"
    if [ ! -f "features/${dataset}_${CLIP_MODEL_SLUG}_clip.npz" ]; then
        echo "  (skipping --backbone $dataset -- features/${dataset}_${CLIP_MODEL_SLUG}_clip.npz not present)"
        return
    fi
    $TASKSET uv run python train.py $REFIT --workers "$WORKERS" --backbone --dataset "$dataset"
}
train_backbone cub
train_backbone celeba
train_backbone derm7pt
train_backbone wbcatt

# --- Phase 4: k*/grow-shrink sweeps (Table 2 + Table 3 k* columns) -----------
# sweep.py skips any dataset whose models/features aren't present, per-dataset.
echo "### Phase 4: k*/grow-shrink sweeps ###"
$TASKSET uv run python sweep.py --workers "$WORKERS"             # -> results/kstar_sweep.csv          (Table 2)
$TASKSET uv run python sweep.py --workers "$WORKERS" --backbone  # -> results/kstar_sweep_backbone.csv (Table 3)

# --- Phase 5: sparsity plots -------------------------------------------------
echo "### Phase 5: plots -> paper/figures/kstar_*.pdf ###"
uv run python plot_kstar_sparsity.py

echo "### DONE. Tables:"
echo "  Table 1 -> printed above (Phase 0)"
echo "  Table 2 -> results/kstar_sweep.csv + results/<dataset>_no_backbone.csv"
echo "  Table 3 -> results/kstar_sweep_backbone.csv"
