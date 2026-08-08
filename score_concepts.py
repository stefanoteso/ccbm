"""Compute VLM-CBM-style zero-shot concept scores for a backbone dataset.

Unlike the rest of ccbm (a supervised probe trained to predict ground-truth
concept annotations from CLIP features -- ``train.py --backbone``), VLM-CBMs
(LF-CBM, VLG-CBM) skip concept supervision entirely: a concept's score for an
image is just the CLIP cosine similarity between the image embedding and the
CLIP text embedding of a natural-language concept description, over a large
(hundreds of phrases), *ungrouped* concept vocabulary. This script computes
that score matrix for an existing backbone dataset's already-extracted CLIP
image features (``embed.py``) against a given concept vocabulary file (one
phrase per line) -- no image re-encoding needed, since the image side of the
CLIP embedding is shared between the supervised-probe and zero-shot-scoring
regimes; only the text side is new.

This is the Q3 (large vocabulary, weak supervision, uncoupled concepts) setup
from MESSAGE.md: no one-hot group structure at all, unlike every other
dataset in ccbm.data, which is exactly the point -- it stress-tests the
Prop 2 trap in the regime with the least constraint on the adversary.

Concept vocabularies: ``datasets/concept_vocabularies/{lfcbm,vlgcbm}_cub_filtered.txt``,
recovered as-is from the LF-CBM/VLG-CBM releases (Oikarinen et al. 2023;
Srivastava et al. 2024) -- see their respective repos for provenance.

Usage:
    uv run --extra features --extra cpu python score_concepts.py \\
        --dataset cub --vocab datasets/concept_vocabularies/lfcbm_cub_filtered.txt
    uv run --extra features --extra gpu python score_concepts.py \\
        --dataset cub --vocab datasets/concept_vocabularies/vlgcbm_cub_filtered.txt \\
        --device cuda --clip-cutoff 0.25
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open_clip
import torch

from ccbm.features import DEFAULT_CLIP_MODEL, feature_path, load_features
from embed import _OPEN_CLIP_MODELS


def load_vocab(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def encode_text(model: str, concepts: list[str], device: str, batch_size: int = 256) -> np.ndarray:
    """CLIP text embeddings for a list of concept phrases, L2-normalized --
    matching embed.py's image-side normalization, so a plain dot product with
    image features is cosine similarity.

    Encoded in chunks of `batch_size`, not all at once: a single forward pass
    over LaBo's 10000-phrase vocabulary (vs. LF-CBM/VLG-CBM's few hundred)
    holds every layer's activations for the whole batch simultaneously,
    which is enough to exhaust RAM on a modest machine. Chunking bounds peak
    memory to one batch's worth regardless of vocabulary size, at the cost of
    `len(concepts) / batch_size` sequential forward passes instead of one --
    cheap relative to a single large batch's memory footprint."""
    model_name, pretrained = _OPEN_CLIP_MODELS[model]
    net, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    net = net.to(device).eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(concepts), batch_size):
            batch = concepts[start : start + batch_size]
            tokens = tokenizer(batch).to(device)
            z = net.encode_text(tokens)
            z = z / z.norm(dim=-1, keepdim=True)
            chunks.append(z.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cub")
    parser.add_argument(
        "--vocab", required=True, help="path to a concept vocabulary text file, one phrase per line"
    )
    parser.add_argument("--model", default=DEFAULT_CLIP_MODEL, choices=list(_OPEN_CLIP_MODELS))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--clip-cutoff",
        type=float,
        default=None,
        help="drop concepts whose mean top-5 image similarity is below this "
        "(LF-CBM's own filtering step, clip_cutoff=0.25 in their released configs); "
        "omit to keep the full vocabulary",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    print(f"loading cached {args.model} image features for {args.dataset}...", flush=True)
    feat = load_features(feature_path(args.dataset, args.model))
    image_features = feat["features"]  # (N, d), already L2-normalized by embed.py

    vocab_path = Path(args.vocab)
    concepts = load_vocab(vocab_path)
    print(f"{len(concepts)} concept phrases from {vocab_path.name}", flush=True)

    print(f"encoding concept text on {args.device}...", flush=True)
    text_features = encode_text(args.model, concepts, args.device)  # (K, d)
    scores = image_features @ text_features.T  # (N, K) cosine similarity
    print(f"scores shape {scores.shape}", flush=True)

    if args.clip_cutoff is not None:
        # TRAIN split only: this filter picks which concepts enter the
        # bottleneck at all, so ranking it over test images would leak test
        # information into that architectural choice -- the same reason
        # fit_weak_probe's calibration and load_cub's concept majority-vote
        # are train-only. is_train excludes both val (partition 1) and test
        # (partition 2); CUB itself has no val split, so this is just train.
        is_train = feat["split"] == 0
        top5 = np.sort(scores[is_train], axis=0)[-5:].mean(axis=0)  # (K,)
        keep = top5 > args.clip_cutoff
        print(
            f"clip-cutoff={args.clip_cutoff}: keeping {int(keep.sum())}/{len(concepts)} concepts",
            flush=True,
        )
        scores = scores[:, keep]
        concepts = [c for c, k in zip(concepts, keep) if k]

    out_path = (
        Path(args.out)
        if args.out
        else Path(f"features/{args.dataset}_{args.model.lower()}_{vocab_path.stem}_scores.npz")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        scores=scores.astype(np.float32),
        concepts=np.array(concepts),
        labels=feat["labels"],
        split=feat["split"],
    )
    print(f"saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
