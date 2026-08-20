"""Q3: k*/grow-shrink CDF plots for VLM-CBMs on CUB, over the three released
concept vocabularies (LaBo, LF-CBM, VLG-CBM).

There is no representation axis here, deliberately. The concept activations
ARE the zero-shot CLIP similarity scores -- cosine similarities between
L2-normalized image and concept-text embeddings, i.e. points on the
hypersphere -- exactly as the original methods use them. Mapping them through
a sigmoid would only shrink C* from [-1,1] to [0,1], which is not the
interesting comparison; the meaningful axis is the sparsification strategy:
dense vs. lasso vs. elastic net (alpha=0.99, the value LF-CBM/VLG-CBM/PCBM all
use) vs. per-concept group lasso.

C* = [-1,1]^k, for both the k* binary search and grow-shrink. This is the
natural admissible set for cosine similarities: it is the exact range of the
quantity, it needs no data to state, and it is a valid SUPERSET of what any
image can actually produce -- verified on the stored scores, which live in
[-0.073, 0.383] (LaBo, unstandardized). Being a superset it is sound but
loose: a per-concept empirical box would be a tighter outer approximation and
would yield smaller AXps. We use [-1,1] because it is the bound the
architecture itself declares, independent of the data.

Note this makes Q3 the regime where the "declared vs. merely-existing bound"
distinction bites: LF-CBM et al. never record this range anywhere, so their
own pipelines effectively certify against R^k. Plotting against [-1,1] is
therefore GENEROUS to them -- it hands them a bound their implementations do
not use.

On group lasso and LaBo: neither is faithful to LaBo's own paper, which has
no weight-space penalty at all (its sparsity is submodular per-class
vocabulary pre-selection, applied before W is fit). Applying all four
penalties uniformly across the three vocabularies is a deliberate
cross-method comparison of sparsification strategies at fixed vocabulary, not
a per-paper replication. Worth labelling as such in the paper.

Lambdas come from results/cdf_lambdas.json; the cache key's dataset slot is
the vocabulary name and the repr slot is the literal "sim".

COMPUTE WARNING: LaBo's vocabulary is 5711 concepts after flattening (10000
phrases, deduped, no clip-cutoff). Grow-shrink's shrink phase is O(|E|) oracle
calls per instance, so this cell is orders of magnitude more expensive than
LF-CBM's 306 or VLG-CBM's 424. Run lfcbm first to get a per-instance timing
before launching labo.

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

# Cheapest first: run lfcbm/vlgcbm before labo, whose 5711 concepts dominate.
VOCABS = {
    "lfcbm_cub_filtered": "LF-CBM",
    "vlgcbm_cub_filtered": "VLG-CBM",
    "labo_cub_filtered": "LaBo",
}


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
    cache = load_lambda_cache()
    path = scores_path(vocab)
    if not path.exists():
        print(f"  (skipping {vocab} -- {path} not present; run reproduce.sh Phase 1.5)",
              flush=True)
        return
    C_tr, y_tr, _C_va, _y_va, C_te, y_te = load_scores(vocab)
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
            title=f"{VOCABS[vocab]} vocabulary on CUB ({penalty})",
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
