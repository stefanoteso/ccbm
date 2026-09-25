#!/usr/bin/env bash
#
# Reproduce every result in the paper. Two datasets need a manual step this
# script cannot automate (see Phase 2).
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

CLIP_MODEL="ViT-L-14-quickgelu"
CLIP_MODEL_SLUG="vit-l-14-quickgelu"
DEVICE="cpu"                          # or cuda
ACCEL="cpu"                           # or gpu

has_features() { [ -f "features/${1}_${CLIP_MODEL_SLUG}_clip.npz" ]; }


echo "### Phase 1: running test suite ###"
uv run pytest -q


if [ -z "${SKIP_DOWNLOAD:-}" ]; then
    echo "### Phase 2: downloading datasets (skipped where already present) ###"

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

    if [ -f datasets/Derm7pt/meta/meta.csv ]; then
        echo "  datasets/Derm7pt already present, skipping"
    else
        echo "  MANUAL STEP for Derm7pt (no automated download exists):"
        echo "    1. Submit the password request form at https://derm.cs.sfu.ca/Download.html"
        echo "    2. Once you receive the emailed credentials, download release_v0 and unzip it"
        echo "       so that datasets/Derm7pt/meta/meta.csv exists."
        echo "  skipping for now -- later phases will skip Derm7pt too."
    fi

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

    echo
fi  # SKIP_DOWNLOAD


echo "### Phase 3: dataset statistics ###"
uv run python - <<'PY'
from ccbm.data import DATASETS

TEMP = [
    ("CUB", "cub"),
    ("CelebA", "celeba"),
    ("Derm7pt", "derm7pt"),
    ("WBCAtt", "wbcatt")
]

for name, key in TEMP:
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


echo "### Phase 4: CLIP feature extraction ###"
extract_features() {
    local dataset="$1" data_dir="$2" marker="$3"
    has_features "$dataset" && return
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
score_concepts lfcbm_cub_filtered.txt 0.25 # LF-CBM's default
score_concepts vlgcbm_cub_filtered.txt 0.25 # we use the same here
score_concepts labo_cub_filtered.txt # no thresholding, the vocab is prefiltered


# A glob into an array, not `ls | wc -l`: under `set -euo pipefail` an ls that
# matches nothing exits nonzero and silently kills the whole run.
shopt -s nullglob
stale_cifar=(features/cifar100_*_scores.npz)
shopt -u nullglob
if [ "${#stale_cifar[@]}" -gt 0 ]; then
    echo "### WARNING: ${#stale_cifar[@]} CIFAR-100 score file(s) present under features/."
    echo "###   CIFAR-100 is excluded from the paper, but Phases 6 and 12 will still"
    echo "###   process these cells. Remove features/cifar100_*_scores.npz to skip them."
fi


echo "### Phase 6: CDF lambda calibration -> results/cdf_lambdas.json ###"
if [ -z "$REFIT" ] && [ -f "results/cdf_lambdas.json" ]; then
    echo "  results/cdf_lambdas.json already present, skipping (delete it or set REFIT to redo)"
else
    WORKERS="$WORKERS" $TASKSET uv run python calibrate_cdf_lambdas.py linear backbone vlm
fi


echo "### Phase 7 (Q1): ground-truth k*-CDF plots -> plots/kstar_cdf_linear_*.pdf ###"
WORKERS="$WORKERS" $TASKSET uv run python kstar_cdf_linear.py $REFIT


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


echo "### Phase 9 (Q3): VLM-CBM k*-CDF plots -> plots/kstar_cdf_vlm_*.pdf ###"
WORKERS="$WORKERS" $TASKSET uv run python kstar_cdf_vlm.py \
    lfcbm_cub_filtered vlgcbm_cub_filtered labo_cub_filtered $REFIT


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


echo "### Phase 11: enet-vs-glasso accuracy -> results/enet_vs_glasso.csv ###"
$TASKSET uv run python enet_vs_glasso.py $REFIT


echo "### Phase 12: algorithm comparison -> results/algo_{heuristics,growshrink}.csv ###"
WORKERS="$WORKERS" $TASKSET uv run python algo_compare.py --workers "$WORKERS" $REFIT


echo "### Phase 13: explanation-size table -> results/explanation_sizes.{csv,tex} ###"
uv run python explanation_sizes.py


echo "### Phase 14: algorithm tables -> results/algo_tables.tex ###"
uv run python algo_tables.py


echo "### DONE. Outputs:"
echo "  Dataset statistics      -> printed above (Phase 3)"
echo "  FCC plots (Q1/Q2/Q3)    -> plots/kstar_cdf*.pdf"
echo "  Accuracy tables         -> results/{prob_vs_logit,enet_vs_glasso}.{csv,tex}"
echo "  Explanation-size table  -> results/explanation_sizes.{csv,tex}"
echo "  Appendix algo tables    -> results/algo_tables.tex"
echo "  Algorithm comparison    -> results/algo_{heuristics,growshrink}.csv"
