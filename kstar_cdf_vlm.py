"""Q3: k*/grow-shrink CDF plots for VLM-CBMs (LaBo / LF-CBM / VLG-CBM
vocabularies, on CUB and -- LF-CBM/LaBo only -- CIFAR-100).

No representation axis: activations are the raw zero-shot CLIP cosine
similarities, so the only axis is the sparsification strategy.

C* = [-1,1] per concept -- the bound cosine similarity declares, not an
empirical one fitted to the data. run_vocab asserts the scores lie inside it;
a violation would make every certificate here unsound.

Lambdas come from results/cdf_lambdas.json (repr slot is the literal "sim").
LaBo has ~10k concepts against a few hundred for the others, so it runs at a
reduced sample size -- see ccbm.cdf.N_SAMPLE_OVERRIDES.

Usage:
    uv run python kstar_cdf_vlm.py [vocab ...] [--refit]
    WORKERS=64 uv run python kstar_cdf_vlm.py lfcbm_cub_filtered
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
from pathlib import Path

import numpy as np

from ccbm.cdf import OUT_DIR, load_lambda_cache, n_sample_for, run_cell, sample_idx
from ccbm.data import ensure_val_split
from ccbm.features import DEFAULT_CLIP_MODEL

REGIME = "vlm"
REPR = "sim"  # raw CLIP cosine similarities, left on the hypersphere
PENALTY_LIST = ("dense", "lasso", "glasso", "enet")

# vocab key -> (display name, dataset key). Cheapest first: LF-CBM's ~900
# concepts before LaBo's ~5-10k. VLG-CBM has no CIFAR-100 entry: on that
# dataset its released vocabulary is byte-identical to LF-CBM's, and this
# codebase only implements LF-CBM's CLIP-cosine-similarity activation (not
# VLG-CBM's actual Grounding-DINO-supervised one), so the two cells would be
# indistinguishable -- see the paper's experimental setup discussion.
VOCABS = {
    "lfcbm_cub_filtered": ("LF-CBM", "cub"),
    "vlgcbm_cub_filtered": ("VLG-CBM", "cub"),
    "lfcbm_cifar100_filtered": ("LF-CBM", "cifar100"),
    "labo_cub_filtered": ("LaBo", "cub"),
    "labo_cifar100_filtered": ("LaBo", "cifar100"),
}

_DATASET_TITLES = {"cub": "CUB", "cifar100": "CIFAR-100"}


def scores_path(vocab: str, dataset: str = "cub") -> Path:
    return Path(f"features/{dataset}_{DEFAULT_CLIP_MODEL.lower()}_{vocab}_scores.npz")


def load_scores(vocab: str, dataset: str = "cub"):
    """(C_tr, y_tr, C_va, y_va, C_te, y_te) from score_concepts.py's .npz.
    Same schema for every vocabulary: scores (N, K) float32, labels, split."""
    path = scores_path(vocab, dataset)
    with np.load(path, allow_pickle=True) as d:
        C = d["scores"].astype(np.float64)
        y = d["labels"].astype(int)
        split = d["split"]
    # score_concepts.py copied the split straight out of the feature .npz, so
    # it predates ensure_val_split -- re-derive the val bucket here for the
    # same reason ccbm.features.load_features does.
    split = ensure_val_split(split, y)
    tr, va, te = split == 0, split == 1, split == 2
    return C[tr], y[tr], C[va], y[va], C[te], y[te]


def run_vocab(vocab: str, refit: bool = False) -> None:
    display, dataset = VOCABS[vocab]
    cache = load_lambda_cache()
    path = scores_path(vocab, dataset)
    if not path.exists():
        print(f"  (skipping {vocab} -- {path} not present; run reproduce.sh Phase 1.5)",
              flush=True)
        return
    C_tr, y_tr, _C_va, _y_va, C_te, y_te = load_scores(vocab, dataset)
    k = C_te.shape[1]
    idx = sample_idx(len(y_te), n_sample_for(vocab))
    print(f"  {vocab}: k={k} train={len(y_tr)} test={len(y_te)} (CDF over {len(idx)}), "
          f"score range [{C_te.min():.3f}, {C_te.max():.3f}]", flush=True)
    if C_te.min() < -1.0 or C_te.max() > 1.0:
        raise SystemExit(
            f"{vocab}: scores fall outside [-1,1] (min {C_te.min()}, max {C_te.max()}), so the "
            f"[-1,1] box would NOT be a sound superset and every certificate computed against "
            f"it would be invalid. Check whether score_concepts.py standardized them."
        )
    # C* = [-1,1] per concept, for k* and grow-shrink alike. groups=[]: these
    # vocabularies have no one-hot categorical structure.
    box = (np.full(k, -1.0), np.full(k, 1.0))

    for penalty in PENALTY_LIST:
        run_cell(
            regime=REGIME, key=vocab, repr_name=REPR, penalty=penalty,
            C_tr=C_tr, y_tr=y_tr, C_te=C_te, y_te=y_te,
            groups=[], box=box, idx=idx, cache=cache,
            out_path=OUT_DIR / f"kstar_cdf_vlm_{vocab}_{penalty}.pdf",
            title=f"{display} vocabulary on {_DATASET_TITLES[dataset]} ({penalty})",
            refit=refit, tag=f"{vocab}/{penalty}",
            subtitle_suffix="  $C^*=[-1,1]$",
        )


def main() -> None:
    args = sys.argv[1:]
    refit = "--refit" in args
    requested = [a for a in args if a != "--refit"] or list(VOCABS)
    for vocab in requested:
        if vocab not in VOCABS:
            raise SystemExit(f"unknown vocab {vocab!r}; choices: {list(VOCABS)}")
        print(f"=== {vocab} ===", flush=True)
        run_vocab(vocab, refit=refit)


if __name__ == "__main__":
    main()
