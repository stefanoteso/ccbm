#!/usr/bin/env bash
#
# Reproduce every table in the paper, end to end.
#
#   Table 1 (dataset statistics)      -- computed inline (Phase 0)
#   Table 2 (no-backbone k*)          -- results/kstar_sweep.csv
#                                        + results/<dataset>_no_backbone.csv
#   Table 3 (real-backbone k*)        -- results/kstar_sweep_backbone.csv
#   Table 4 (Q3: weak-vlm k*)         -- results/kstar_sweep_weak_vlm.csv
#
# --lasso-lam / --group-lasso-lam are left unset below, so train.py's own
# auto anchor search (_pick_lam) picks the F1-anchored sparsity grid inline
# against each run's actual training data -- see train.py's module docstring.
#
# Heavy compute uses WORKERS cores (taskset + train.py/sweep.py's --workers;
# default 10, set e.g. WORKERS=64 on a bigger machine). CLIP feature
# extraction is skipped when the .npz already exists (it is deterministic and,
# for CelebA, multi-hour). Every phase below is idempotent by default: a
# dataset/regime already fully trained (train.py) or already summarized
# (sweep.py's CSVs) is skipped entirely, not just internally resumed -- so
# re-running this script after adding a new dataset/phase doesn't redo
# earlier ones.  Set REFIT=--refit to force a full refit/resweep from
# scratch instead:  REFIT=--refit ./reproduce.sh
#
# Datasets: cub, celeba, car, mushroom, nursery, derm7pt, wbcatt (see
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
# Usage:  ./reproduce.sh                  # download what's missing, fit/sweep whatever's missing
#         REFIT=--refit ./reproduce.sh    # force a full refit/resweep, ignoring caches
#         WORKERS=64 ./reproduce.sh       # use 64 cores instead of the default 10
#         SKIP_DOWNLOAD=1 ./reproduce.sh  # skip Phase -1 entirely

set -euo pipefail
cd "$(dirname "$0")"

WORKERS="${WORKERS:-10}"
TASKSET="taskset -c 0-$((WORKERS - 1))"
REFIT="${REFIT-}"   # default: empty (reuse/extend caches); `REFIT=--refit` to force from scratch

# --- Phase -2: test suite (run first; `set -e` above aborts the whole script
# on any failure, so a broken checkout never proceeds to download/train/sweep) --
echo "### Phase -2: running test suite ###"
uv run pytest -q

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

# CIFAR-100: official Krizhevsky tarball, no auth needed. Q3-only (no concept
# annotations) -- see ccbm.data.load_cifar100.
if [ -d datasets/CIFAR100/cifar-100-python ]; then
    echo "  datasets/CIFAR100 already present, skipping"
else
    echo "  downloading CIFAR-100 (~170MB)..."
    mkdir -p datasets/CIFAR100
    if curl -sL --fail "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz" -o /tmp/cifar-100-python.tar.gz; then
        tar xzf /tmp/cifar-100-python.tar.gz -C datasets/CIFAR100
        rm -f /tmp/cifar-100-python.tar.gz
    else
        echo "  WARNING: CIFAR-100 download failed, skipping"
    fi
fi

# Concept vocabularies for the Q3 (large-vocabulary, weak-supervision) setup:
# recovered as-is from the LF-CBM and VLG-CBM releases (see score_concepts.py).
mkdir -p datasets/concept_vocabularies
download_vocab() {
    local name="$1" url="$2"
    local dest="datasets/concept_vocabularies/$name"
    if [ -f "$dest" ]; then
        echo "  $dest already present, skipping"
        return
    fi
    echo "  downloading $name..."
    curl -sL --fail "$url" -o "$dest" || echo "  WARNING: failed to download $name"
}
download_vocab lfcbm_cub_filtered.txt \
    "https://raw.githubusercontent.com/Trustworthy-ML-Lab/Label-free-CBM/main/data/concept_sets/cub_filtered.txt"
download_vocab vlgcbm_cub_filtered.txt \
    "https://raw.githubusercontent.com/Trustworthy-ML-Lab/VLG-CBM/main/concept_files/cub_filtered.txt"
download_vocab lfcbm_cifar100_filtered.txt \
    "https://raw.githubusercontent.com/Trustworthy-ML-Lab/Label-free-CBM/main/data/concept_sets/cifar100_filtered.txt"
# No vlgcbm_cifar100: on CIFAR-100 VLG-CBM's released vocabulary is
# byte-identical to LF-CBM's, and this codebase only implements LF-CBM's
# CLIP-cosine-similarity activation, not VLG-CBM's Grounding-DINO one -- the
# two cells would be indistinguishable, so it's skipped rather than faked.

# LaBo (Yang et al. 2023): a Q3 vocabulary using a fundamentally different
# sparsification mechanism than LF-CBM/VLG-CBM -- submodular selection of 50
# concepts per class from an LLM-generated candidate pool (yang2023language
# in Related Work), not a weight-space penalty. Released per-dataset as
# "selected_concepts/<Name>.json": a {class_name: [50 phrases]} dict, not the
# flat one-phrase-per-line format score_concepts.py expects -- flatten it
# once here (order-preserving dedup) so every downstream step treats it
# exactly like the other vocabs, no code changes needed there.
download_labo_vocab() {
    local dataset="$1" release_name="$2"
    local out="datasets/concept_vocabularies/labo_${dataset}_filtered.txt"
    if [ -f "$out" ]; then
        echo "  $out already present, skipping"
        return
    fi
    echo "  downloading + flattening LaBo's $dataset concept vocabulary..."
    if curl -sL --fail "https://raw.githubusercontent.com/YueYANG1996/LaBo/main/selected_concepts/${release_name}.json" \
        -o "datasets/concept_vocabularies/labo_${dataset}.json"; then
        uv run python - "$dataset" <<'PY'
import json
import sys
from pathlib import Path

dataset = sys.argv[1]
d = json.loads(Path(f"datasets/concept_vocabularies/labo_{dataset}.json").read_text())
seen, phrases = set(), []
for cls in d:
    for phrase in d[cls]:
        if phrase not in seen:
            seen.add(phrase)
            phrases.append(phrase)
out = Path(f"datasets/concept_vocabularies/labo_{dataset}_filtered.txt")
out.write_text("\n".join(phrases) + "\n")
print(f"  wrote {out} ({len(phrases)} unique phrases from {len(d)} classes)")
PY
    else
        echo "  WARNING: LaBo vocabulary download failed, skipping"
    fi
}
download_labo_vocab cub CUB
download_labo_vocab cifar100 CIFAR100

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

for name, key in [("CUB", "cub"), ("CelebA", "celeba"),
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
# result/table uses -- see ccbm.features.DEFAULT_CLIP_MODEL.
CLIP_MODEL="ViT-L-14-quickgelu"
CLIP_MODEL_SLUG="vit-l-14-quickgelu"  # must match ccbm.features.feature_path's model.lower()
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
extract_features celeba CelebA list_attr_celeba.csv "$CLIP_MODEL" "$CLIP_MODEL_SLUG"
extract_features derm7pt Derm7pt meta/meta.csv "$CLIP_MODEL" "$CLIP_MODEL_SLUG"
extract_features wbcatt WBCAtt PBC_dataset_normal_DIB "$CLIP_MODEL" "$CLIP_MODEL_SLUG"
extract_features cifar100 CIFAR100 cifar-100-python "$CLIP_MODEL" "$CLIP_MODEL_SLUG"

# --- Phase 1.5: zero-shot concept scores (Q3: large vocabulary, weak supervision) --
# See score_concepts.py and MESSAGE.md's Q3. clip-cutoff=0.25 matches LF-CBM's own
# released default for dropping low-similarity concepts -- applied to LF-CBM/VLG-CBM,
# whose released vocabularies are raw, unfiltered GPT candidate pools that need it.
# NOT applied to LaBo: their paper has no analogous post-hoc similarity-threshold step
# -- selected_concepts/CUB.json is already fully filtered by their own submodular
# selection (50 concepts/class), so an extra clip-cutoff on top doesn't match their
# methodology (and was mistakenly applied in an earlier, abandoned local run).
echo "### Phase 1.5: zero-shot concept scores (skipped if features/vocab aren't present) ###"
score_concepts() {
    local vocab="$1" clip_cutoff="${2:-}" dataset="${3:-cub}"
    local vocab_path="datasets/concept_vocabularies/$vocab"
    local out="features/${dataset}_${CLIP_MODEL_SLUG}_${vocab%.txt}_scores.npz"
    if [ -f "$out" ]; then
        echo "  $out already present, skipping"
        return
    fi
    if [ ! -f "$vocab_path" ]; then
        echo "  (skipping $vocab scoring -- $vocab_path not present)"
        return
    fi
    if [ ! -f "features/${dataset}_${CLIP_MODEL_SLUG}_clip.npz" ]; then
        echo "  (skipping $vocab scoring -- $dataset CLIP features not present)"
        return
    fi
    local cutoff_args=()
    [ -n "$clip_cutoff" ] && cutoff_args=(--clip-cutoff "$clip_cutoff")
    $TASKSET uv run --extra features --extra "$ACCEL" python score_concepts.py \
        --dataset "$dataset" --vocab "$vocab_path" --model "$CLIP_MODEL" --device "$DEVICE" \
        "${cutoff_args[@]}"
}
score_concepts lfcbm_cub_filtered.txt 0.25
score_concepts vlgcbm_cub_filtered.txt 0.25
score_concepts labo_cub_filtered.txt
score_concepts lfcbm_cifar100_filtered.txt 0.25 cifar100
score_concepts labo_cifar100_filtered.txt "" cifar100

# --- Phase 2: no-backbone inference layers (Table 2 Support/Footprint + models)
echo "### Phase 2: no-backbone inference layers (skipped per-dataset if its data isn't present) ###"
train_no_backbone() {
    local dataset="$1" data_dir="$2" marker="$3"
    local csv="results/${dataset}_no_backbone.csv"
    # >1 line (not just -f): train.py writes the header immediately but
    # appends rows only as each config finishes, so a run killed during
    # _pick_lam's anchor search (before the first config fits) leaves a
    # header-only CSV -- `-f` alone would treat that as "already done" and
    # skip this dataset forever on every future run.
    if [ -z "$REFIT" ] && [ -f "$csv" ] && [ "$(wc -l < "$csv")" -gt 1 ]; then
        echo "  $csv already present with data, skipping $dataset"
        return
    fi
    if [ ! -e "datasets/$data_dir/$marker" ]; then
        echo "  (skipping $dataset -- datasets/$data_dir/$marker not present)"
        return
    fi
    $TASKSET uv run python train.py $REFIT --workers "$WORKERS" --dataset "$dataset"
}
train_no_backbone cub CUB_200_2011 attributes.txt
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
    if [ -z "$REFIT" ] && [ -f "models/${dataset}_backbone/dense.pkl" ] && [ -f "models/${dataset}_backbone/_probe.pkl" ]; then
        echo "  models/${dataset}_backbone/{dense,_probe}.pkl already present, skipping --backbone $dataset"
        return
    fi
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

# --- Phase 3.5: weak-supervision (zero-shot CLIP) inference layers (Table 4, Q3) --
# train.py auto-picks dense + Lasso + group-lasso lambda grids (see its
# _pick_lam's need_glasso): group-lasso is fit here too, even though this
# vocabulary has no one-hot attribute groups, because ccbm.group_lasso's
# grouping is always "one concept's weight column across all classes" --
# well-defined and non-degenerate for CUB's 200-way multiclass target
# regardless of the vocabulary's (lack of) semantic structure.
echo "### Phase 3.5: weak-supervision inference layers (Q3; skipped if scores aren't present) ###"
train_weak_vlm() {
    local dataset="$1" vocab="$2"
    local dir="models/${dataset}_weak_vlm_${vocab}"
    # NOTE: this only checks dense/_probe (matching train_backbone's coarse
    # idempotency, not per-config), so a dir populated by an OLDER run that
    # predates the group-lasso config above will be skipped here without
    # picking up grouplasso_lam*.pkl -- delete the dir or use REFIT=--refit
    # to backfill it.
    if [ -z "$REFIT" ] && [ -f "$dir/dense.pkl" ] && [ -f "$dir/_probe.pkl" ]; then
        echo "  $dir/{dense,_probe}.pkl already present, skipping --vlm-vocab $vocab $dataset"
        return
    fi
    if [ ! -f "features/${dataset}_${CLIP_MODEL_SLUG}_${vocab}_scores.npz" ]; then
        echo "  (skipping --vlm-vocab $vocab $dataset -- features/${dataset}_${CLIP_MODEL_SLUG}_${vocab}_scores.npz not present)"
        return
    fi
    $TASKSET uv run python train.py $REFIT --workers "$WORKERS" --vlm-vocab "$vocab" --dataset "$dataset"
}
train_weak_vlm cub lfcbm_cub_filtered
train_weak_vlm cub vlgcbm_cub_filtered
train_weak_vlm cub labo_cub_filtered
train_weak_vlm cifar100 lfcbm_cifar100_filtered
train_weak_vlm cifar100 labo_cifar100_filtered

# --- Phase 4: k*/grow-shrink sweeps (Table 2 + Table 3 + Table 4 k* columns) -
# sweep.py skips any dataset whose models/features aren't present, per-dataset;
# rewrites its whole output CSV every invocation (no per-dataset resumption), so
# skip the invocation entirely if that CSV already exists and REFIT wasn't forced.
echo "### Phase 4: k*/grow-shrink sweeps ###"
run_sweep() {
    local extra_args="$1" out="$2"
    if [ -z "$REFIT" ] && [ -f "$out" ]; then
        echo "  $out already present, skipping (sweep.py $extra_args)"
        return
    fi
    $TASKSET uv run python sweep.py --workers "$WORKERS" $extra_args
}
run_sweep "" "results/kstar_sweep.csv"                 # -> Table 2
run_sweep "--backbone" "results/kstar_sweep_backbone.csv"  # -> Table 3
run_sweep "--weak-vlm" "results/kstar_sweep_weak_vlm.csv"  # -> Table 4 (Q3)

# --- Phase 5: sparsity plots -------------------------------------------------
echo "### Phase 5: plots -> paper/figures/kstar_*.pdf ###"
uv run python plot_kstar_sparsity.py

# --- Phase 5.4: CDF-plot lambda calibration ----------------------------------
# One operating point per (regime, dataset, repr, penalty) cell: the sparsest
# lambda keeping macro label F1 within 10% of that cell's dense fit. ~60 cells
# across Q1-Q3, so they live in results/cdf_lambdas.json rather than being
# hardcoded -- see calibrate_cdf_lambdas.py. DISTINCT from the lambdas in the
# k*-sweep tables (Phase 4), which come from train.py's own anchor search.
#
# The cache is extended, never clobbered, and checkpointed after each regime,
# so an interrupted run keeps what it finished. Fits are deterministic, so the
# file regenerates identically on any machine -- which matters because
# results/ is gitignored and does not travel with the repo. Delete the file to
# force a full recalibration.
echo "### Phase 5.4: CDF lambda calibration -> results/cdf_lambdas.json ###"
if [ -z "$REFIT" ] && [ -f "results/cdf_lambdas.json" ]; then
    echo "  results/cdf_lambdas.json already present, skipping (delete it or set REFIT to redo)"
else
    WORKERS="$WORKERS" $TASKSET uv run python calibrate_cdf_lambdas.py linear backbone vlm
fi

# --- Phase 5.5 (Q2): real-backbone k*-CDF plots ------------------------------
# Per-instance k*/grow-shrink CDFs over four concept representations --
# probabilities ([0,1] + simplex, bounded), logits ((-inf,+inf)), ReLU
# activations ([0,+inf), the one-sided clip used by CBM-AUC and Selective
# CBM's gate), and Selective CBM itself (learned gate, certified in pi-space)
# -- crossed with dense/lasso/elastic-net/group-lasso. See kstar_cdf.py.
#
# NOTE: no outer "output already present" guard in any of the three CDF
# phases, unlike the other phases here. Each script resumes per CELL on its
# own (skip-if-PDF-exists, --refit to override), and an outer guard keyed on
# any single cell would wrongly skip a whole dataset whenever a NEW cell is
# added -- exactly what happened when the "relu" repr was introduced alongside
# the already-present prob/logit ones.
echo "### Phase 5.5 (Q2): real-backbone k*-CDF plots -> plots/kstar_cdf_*.pdf ###"
run_kstar_cdf() {
    local dataset="$1"
    if [ ! -f "models/${dataset}_backbone/_probe.pkl" ]; then
        echo "  (skipping $dataset -- models/${dataset}_backbone/_probe.pkl not present)"
        return
    fi
    WORKERS="$WORKERS" $TASKSET uv run python kstar_cdf.py "$dataset" $REFIT
}
run_kstar_cdf celeba
run_kstar_cdf cub
run_kstar_cdf derm7pt
run_kstar_cdf wbcatt

# --- Phase 5.45 (Q1): pure-linear k*-CDF plots (control for Q2) -------------
# No backbone and no representation axis: the inference layer is fit directly
# on ground-truth binary concepts (both the UCI sets AND the no-backbone
# variant of CUB/CelebA/Derm7pt/WBCAtt -- the same data as
# results/<dataset>_no_backbone.csv, Phase 2 above), so C* is the declared
# [0,1] box plus a simplex per real one-hot attribute group. This is the
# CONTROL for Phase 5.5's Q2: it establishes that compact AXps exist at all
# once the representation is bounded and declared, before Q2 shows what
# happens when that's taken away. Each script skips a dataset whose raw data
# isn't present.
echo "### Phase 5.45 (Q1): pure-linear k*-CDF plots -> plots/kstar_cdf_linear_*.pdf ###"
WORKERS="$WORKERS" $TASKSET uv run python kstar_cdf_linear.py $REFIT

# --- Phase 5.65 (Q3): VLM-CBM k*-CDF plots on CUB and CIFAR-100 --------------
# Released vocabularies (LF-CBM, VLG-CBM, LaBo on CUB; LF-CBM, LaBo on
# CIFAR-100 -- see kstar_cdf_vlm.py's VOCABS comment for why no vlgcbm there)
# x four penalties, with activations left on the hypersphere as the original
# methods use them and C* = [-1,1] for both k* and grow-shrink. Ordered
# cheapest-vocabulary-first: cost grows superlinearly in vocabulary size, so
# LaBo (thousands of concepts) is far more expensive than LF-CBM/VLG-CBM --
# see ccbm.cdf.N_SAMPLE_OVERRIDES before running it on a new dataset.
echo "### Phase 5.65 (Q3): VLM-CBM k*-CDF plots -> plots/kstar_cdf_vlm_*.pdf ###"
WORKERS="$WORKERS" $TASKSET uv run python kstar_cdf_vlm.py \
    lfcbm_cub_filtered vlgcbm_cub_filtered lfcbm_cifar100_filtered \
    labo_cub_filtered labo_cifar100_filtered $REFIT

# --- Phase 5.6: prob-vs-logit concept/label accuracy + train NLL (appendix) --
# Does modeling concepts as bounded probabilities (grouped-softmax, or
# independent-sigmoid where a dataset has no real groups) cost accuracy or
# data fit relative to unbounded logits, under sequential training? See
# prob_vs_logit.py's module docstring. Reuses kstar_cdf.py's calibrated
# lambdas directly (imported, not duplicated); skipped per-dataset if that
# dataset's real-backbone probe isn't present. The script's own CSV already
# tracks which datasets are done, so a bare re-run is a no-op without REFIT.
echo "### Phase 5.6: prob-vs-logit accuracy/NLL -> results/prob_vs_logit.csv ###"
run_prob_vs_logit() {
    local dataset="$1"
    if [ ! -f "models/${dataset}_backbone/_probe.pkl" ]; then
        echo "  (skipping $dataset -- models/${dataset}_backbone/_probe.pkl not present)"
        return
    fi
    WORKERS="$WORKERS" $TASKSET uv run python prob_vs_logit.py "$dataset" $REFIT
}
run_prob_vs_logit celeba
run_prob_vs_logit cub
run_prob_vs_logit derm7pt
run_prob_vs_logit wbcatt

echo "### DONE. Tables:"
echo "  Table 1 -> printed above (Phase 0)"
echo "  Table 2 -> results/kstar_sweep.csv + results/<dataset>_no_backbone.csv"
echo "  Table 3 -> results/kstar_sweep_backbone.csv"
echo "  Table 4 -> results/kstar_sweep_weak_vlm.csv"
