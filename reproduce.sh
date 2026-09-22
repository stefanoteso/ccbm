#!/usr/bin/env bash
#
# Reproduce every result in the paper, end to end.
#
#   Dataset statistics            -- printed by Phase 3
#   FCC plots (Q1/Q2/Q3)          -- plots/kstar_cdf*.pdf, copied to paper/figures/
#   Accuracy tables               -- results/{prob_vs_logit,enet_vs_glasso}.{csv,tex}
#   Explanation-size table        -- results/explanation_sizes.{csv,tex}
#   Appendix algorithm tables     -- results/algo_tables.tex
#   Algorithm comparison          -- results/algo_{heuristics,growshrink}.csv
#
# A cell with no calibrated lambda (no candidate keeps label F1 within 10% of
# the dense fit) is left out rather than fudged: Phase 6 skips it, and every
# later phase skips it too, so its panel is simply absent.
#
# Sparsity lambdas are not hardcoded: Phase 6 picks one operating point per
# cell and caches it in results/cdf_lambdas.json.
#
# Every phase is idempotent: work whose output is already on disk is skipped,
# so re-running after adding a dataset or a phase doesn't redo earlier ones.
#
# Two datasets need a manual step this script cannot automate (see Phase 2);
# every later phase skips a dataset whose data is absent, so a missing
# CelebA or Derm7pt doesn't block the rest.
#
# Usage:  ./reproduce.sh                  # fill in whatever is missing
#         REFIT=--refit ./reproduce.sh    # force a full refit, ignoring caches
#         WORKERS=64 ./reproduce.sh       # use 64 cores instead of the default 10
#         SKIP_DOWNLOAD=1 ./reproduce.sh  # skip Phase 2 entirely

set -euo pipefail
cd "$(dirname "$0")"

WORKERS="${WORKERS:-10}"
TASKSET="taskset -c 0-$((WORKERS - 1))"
REFIT="${REFIT-}"

# ViT-L-14-quickgelu (OpenAI's original weights) is what every reported result
# uses -- see ccbm.features.DEFAULT_CLIP_MODEL.
CLIP_MODEL="ViT-L-14-quickgelu"
CLIP_MODEL_SLUG="vit-l-14-quickgelu"  # must match ccbm.features.feature_path's model.lower()
DEVICE="cpu"                          # or cuda
ACCEL="cpu"                           # or gpu; must match DEVICE (see pyproject.toml's extras)

has_features() { [ -f "features/${1}_${CLIP_MODEL_SLUG}_clip.npz" ]; }

# --- Phase 1: test suite -----------------------------------------------------
# First, so `set -e` stops a broken checkout before it downloads or fits anything.
echo "### Phase 1: running test suite ###"
uv run pytest -q

# --- Phase 2: download datasets ----------------------------------------------
if [ -z "${SKIP_DOWNLOAD:-}" ]; then
echo "### Phase 2: downloading datasets (skipped where already present) ###"

# CUB-200-2011: the archive's top level already matches load_cub's expected
# root/attributes.txt + root/CUB_200_2011/... layout.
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

# CelebA: Kaggle-mirrored -- its own source is a Google Drive share with no
# stable scriptable URL, so this needs the kaggle CLI + ~/.kaggle/kaggle.json.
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

# WBCAtt: attribute CSVs from github.com/apple2373/wbcatt; images are a
# separate Mendeley zip whose top-level folder already matches the CSVs' `path`
# column when unzipped into datasets/WBCAtt/.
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

# CIFAR-100: Q3-only (no concept annotations) -- see ccbm.data.load_cifar100.
# NOT part of the submission: no CIFAR-100 result appears in the paper, and its
# LaBo vocabulary is the single most expensive cell here. The Python side still
# supports it -- uncomment this block and the four marked below to bring it back.
# if [ -d datasets/CIFAR100/cifar-100-python ]; then
#     echo "  datasets/CIFAR100 already present, skipping"
# else
#     echo "  downloading CIFAR-100 (~170MB)..."
#     mkdir -p datasets/CIFAR100
#     if curl -sL --fail "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz" -o /tmp/cifar-100-python.tar.gz; then
#         tar xzf /tmp/cifar-100-python.tar.gz -C datasets/CIFAR100
#         rm -f /tmp/cifar-100-python.tar.gz
#     else
#         echo "  WARNING: CIFAR-100 download failed, skipping"
#     fi
# fi

# Q3 concept vocabularies, recovered as-is from the LF-CBM/VLG-CBM releases.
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
# CIFAR-100 vocabulary (1/4): not in the submission, see Phase 2's note.
# download_vocab lfcbm_cifar100_filtered.txt \
#     "https://raw.githubusercontent.com/Trustworthy-ML-Lab/Label-free-CBM/main/data/concept_sets/cifar100_filtered.txt"
# No vlgcbm_cifar100: on CIFAR-100 VLG-CBM's released vocabulary is
# byte-identical to LF-CBM's, and this codebase only implements LF-CBM's
# CLIP-cosine-similarity activation, not VLG-CBM's Grounding-DINO one -- the
# two cells would be indistinguishable, so it's skipped rather than faked.

# LaBo ships "selected_concepts/<Name>.json", a {class_name: [50 phrases]}
# dict, not the flat one-phrase-per-line format score_concepts.py expects.
# Flatten it once here (order-preserving dedup) so every downstream step
# treats it exactly like the other vocabularies.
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
# CIFAR-100 vocabulary (2/4): not in the submission, see Phase 2's note.
# download_labo_vocab cifar100 CIFAR100

echo
fi  # SKIP_DOWNLOAD

# --- Phase 3: dataset statistics ---------------------------------------------
echo "### Phase 3: dataset statistics ###"
uv run python - <<'PY'
from ccbm.data import DATASETS

for name, key in [("CUB", "cub"), ("CelebA", "celeba"),
                  ("Derm7pt", "derm7pt"), ("WBCAtt", "wbcatt")]:
    loader, root = DATASETS[key]
    try:
        d = loader(root)
    except (FileNotFoundError, NotADirectoryError) as e:
        print(f"{name:15s} (skipped: {e})")
        continue
    print(f"{name:15s} classes={len(d.class_names):4d}  concepts={d.concept_labels.shape[1]:4d}  "
          f"categorical={len(d.attribute_groups):3d}  train={int((d.split == 0).sum()):7d}  "
          f"val={int((d.split == 1).sum()):6d}  test={int((d.split == 2).sum()):6d}")
PY

# --- Phase 4: CLIP features (for the real-backbone and Q3 regimes) -----------
# Deterministic and, for CelebA, multi-hour: skipped once the .npz exists.
echo "### Phase 4: CLIP feature extraction ###"
extract_features() {
    local dataset="$1" data_dir="$2" marker="$3"
    has_features "$dataset" && return
    # -e (not -f): some markers are directories (e.g. WBCAtt's image folder).
    if [ ! -e "datasets/$data_dir/$marker" ]; then
        echo "  (skipping $dataset -- datasets/$data_dir/$marker not present)"
        return
    fi
    $TASKSET uv run --extra features --extra "$ACCEL" python embed.py \
        --dataset "$dataset" --model "$CLIP_MODEL" --device "$DEVICE"
}
extract_features cub CUB_200_2011 attributes.txt
extract_features celeba CelebA list_attr_celeba.csv
extract_features derm7pt Derm7pt meta/meta.csv
extract_features wbcatt WBCAtt PBC_dataset_normal_DIB
# CIFAR-100 features (3/4): not in the submission, see Phase 2's note.
# extract_features cifar100 CIFAR100 cifar-100-python

# --- Phase 5: zero-shot concept scores (Q3) ----------------------------------
# clip-cutoff=0.25 is LF-CBM's own released default for dropping low-similarity
# concepts, applied to LF-CBM/VLG-CBM, whose released vocabularies are raw
# unfiltered GPT candidate pools. NOT applied to LaBo: their submodular
# selection already filters to 50 concepts/class and their paper has no
# analogous post-hoc threshold, so adding one would not match their method.
echo "### Phase 5: zero-shot concept scores ###"
score_concepts() {
    local vocab="$1" clip_cutoff="${2:-}" dataset="${3:-cub}"
    local vocab_path="datasets/concept_vocabularies/$vocab"
    local out="features/${dataset}_${CLIP_MODEL_SLUG}_${vocab%.txt}_scores.npz"
    if [ -f "$out" ]; then
        echo "  $out already present, skipping"
        return
    fi
    if [ ! -f "$vocab_path" ]; then
        echo "  (skipping $vocab -- $vocab_path not present)"
        return
    fi
    if ! has_features "$dataset"; then
        echo "  (skipping $vocab -- $dataset CLIP features not present)"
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
# CIFAR-100 scores (4/4): not in the submission, see Phase 2's note.
# score_concepts lfcbm_cifar100_filtered.txt 0.25 cifar100
# score_concepts labo_cifar100_filtered.txt "" cifar100

# Phases 6 and 12 enumerate every vocabulary in kstar_cdf_vlm.VOCABS and skip
# the ones whose scores are absent, so CIFAR-100 drops out on a clean tree. A
# leftover score file from an earlier run would silently pull it back in, which
# on LaBo's CIFAR-100 vocabulary costs hours -- so say so rather than surprise.
stale_cifar=$(ls features/cifar100_*_scores.npz 2>/dev/null | wc -l)
if [ "$stale_cifar" -gt 0 ]; then
    echo "### WARNING: $stale_cifar CIFAR-100 score file(s) present under features/."
    echo "###   CIFAR-100 is excluded from the paper, but Phases 6 and 12 will still"
    echo "###   process these cells. Remove features/cifar100_*_scores.npz to skip them."
fi

# --- Phase 6: CDF lambda calibration -----------------------------------------
# One operating point per (regime, dataset, repr, penalty) cell: the sparsest
# lambda keeping macro label F1 within 10% of that cell's dense fit. The cache
# is extended, never clobbered, and checkpointed after each regime, so an
# interrupted run keeps what it finished. results/ is gitignored, so this file
# does not travel with the repo -- but the fits are deterministic, so it
# regenerates identically. Delete it to force a full recalibration.
echo "### Phase 6: CDF lambda calibration -> results/cdf_lambdas.json ###"
if [ -z "$REFIT" ] && [ -f "results/cdf_lambdas.json" ]; then
    echo "  results/cdf_lambdas.json already present, skipping (delete it or set REFIT to redo)"
else
    WORKERS="$WORKERS" $TASKSET uv run python calibrate_cdf_lambdas.py linear backbone vlm
fi

# The three CDF phases below have no outer "already present" guard: each script
# resumes per CELL (skip-if-PDF-exists, --refit to override), and an outer
# guard keyed on one cell would wrongly skip a whole dataset when a new cell is
# added.

# --- Phase 7 (Q1): ground-truth-concept k*-CDF plots -------------------------
# No backbone and no representation axis: the inference layer is fit directly
# on ground-truth binary concepts, so C* is the declared [0,1] box plus a
# simplex per one-hot attribute group. This is the CONTROL for Q2 -- it
# establishes that compact AXps exist at all once the representation is
# bounded and declared, before Q2 shows what happens when that is taken away.
echo "### Phase 7 (Q1): ground-truth k*-CDF plots -> plots/kstar_cdf_linear_*.pdf ###"
WORKERS="$WORKERS" $TASKSET uv run python kstar_cdf_linear.py $REFIT

# --- Phase 8 (Q2): real-backbone k*-CDF plots --------------------------------
# Four concept representations -- probabilities ([0,1] + simplex), logits
# ((-inf,+inf)), ReLU activations ([0,+inf), the one-sided clip used by CBM-AUC
# and Selective CBM's gate), and Selective CBM itself (learned gate, certified
# in pi-space) -- crossed with dense/elastic-net/group-lasso. The concept
# probes are fit and cached under models/<dataset>_backbone/ on first use.
echo "### Phase 8 (Q2): real-backbone k*-CDF plots -> plots/kstar_cdf_*.pdf ###"
run_kstar_cdf() {
    local dataset="$1"
    if ! has_features "$dataset"; then
        echo "  (skipping $dataset -- CLIP features not present)"
        return
    fi
    WORKERS="$WORKERS" $TASKSET uv run python kstar_cdf.py "$dataset" $REFIT
}
run_kstar_cdf celeba
run_kstar_cdf cub
run_kstar_cdf derm7pt
run_kstar_cdf wbcatt

# --- Phase 9 (Q3): VLM-CBM k*-CDF plots --------------------------------------
# Released vocabularies x three penalties, with activations left on the
# hypersphere as the original methods use them and C* = [-1,1]. Ordered
# cheapest-vocabulary-first: cost grows superlinearly in vocabulary size, so
# LaBo (thousands of concepts) is far more expensive than the others -- see
# ccbm.cdf.N_SAMPLE_OVERRIDES before running it on a new dataset.
echo "### Phase 9 (Q3): VLM-CBM k*-CDF plots -> plots/kstar_cdf_vlm_*.pdf ###"
WORKERS="$WORKERS" $TASKSET uv run python kstar_cdf_vlm.py \
    lfcbm_cub_filtered vlgcbm_cub_filtered labo_cub_filtered $REFIT

# --- Phase 10: prob-vs-logit accuracy ----------------------------------------
# Does modeling concepts as bounded probabilities cost concept or label F1
# relative to unbounded logits? Dense layers only -- see prob_vs_logit.py.
echo "### Phase 10: prob-vs-logit accuracy -> results/prob_vs_logit.csv ###"
run_prob_vs_logit() {
    local dataset="$1"
    if ! has_features "$dataset"; then
        echo "  (skipping $dataset -- CLIP features not present)"
        return
    fi
    $TASKSET uv run python prob_vs_logit.py "$dataset" $REFIT
}
run_prob_vs_logit celeba
run_prob_vs_logit cub
run_prob_vs_logit derm7pt
run_prob_vs_logit wbcatt

# --- Phase 11: enet-vs-glasso accuracy ---------------------------------------
# The same (model, lambda) pairs Q2's dense/enet/glasso plots certify over, so
# the table cannot drift from them. Covers the regular CBMs and the three CUB
# VLM vocabularies. CelebA is skipped: no attribute groups.
echo "### Phase 11: enet-vs-glasso accuracy -> results/enet_vs_glasso.csv ###"
$TASKSET uv run python enet_vs_glasso.py $REFIT

# --- Phase 12: algorithm comparison ------------------------------------------
# Not explanation sizes (the CDF plots cover those) but the algorithms
# themselves: cost, and whether each explanation is subset-minimal, plus
# original vs. improved grow-shrink. Runs on a prefix of the same instances the
# CDF plots use, reusing their lambdas and cached fits. LaBo is excluded by
# default (~10k concepts); see algo_compare.py. Resumable per cell.
echo "### Phase 12: algorithm comparison -> results/algo_{heuristics,growshrink}.csv ###"
WORKERS="$WORKERS" $TASKSET uv run python algo_compare.py --workers "$WORKERS" $REFIT

# --- Phase 13: explanation-size table ----------------------------------------
# Pure aggregation over the per-instance k* dumps Phases 7-9 wrote, so it
# recomputes nothing and agrees with the plots by construction. Runs last
# because it needs every cell's dump on disk.
echo "### Phase 13: explanation-size table -> results/explanation_sizes.{csv,tex} ###"
uv run python explanation_sizes.py

# --- Phase 14: appendix algorithm tables -------------------------------------
# Also pure aggregation, over Phase 12's two CSVs.
echo "### Phase 14: algorithm tables -> results/algo_tables.tex ###"
uv run python algo_tables.py

# --- Phase 15: stage the figures for the paper -------------------------------
# The paper includes figures/<name>.pdf; plots/ is where they are generated.
echo "### Phase 15: staging plots into paper/figures/ ###"
if [ -d paper ]; then
    mkdir -p paper/figures
    cp -f plots/*.pdf paper/figures/
    echo "  copied $(ls plots/*.pdf | wc -l) panels into paper/figures/"
else
    echo "  (no paper/ directory here, skipping)"
fi

echo "### DONE. Outputs:"
echo "  Dataset statistics      -> printed above (Phase 3)"
echo "  FCC plots (Q1/Q2/Q3)    -> plots/kstar_cdf*.pdf (staged in paper/figures/)"
echo "  Accuracy tables         -> results/{prob_vs_logit,enet_vs_glasso}.{csv,tex}"
echo "  Explanation-size table  -> results/explanation_sizes.{csv,tex}"
echo "  Appendix algo tables    -> results/algo_tables.tex"
echo "  Algorithm comparison    -> results/algo_{heuristics,growshrink}.csv"
