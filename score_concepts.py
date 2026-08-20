"""Compute VLM-CBM-style zero-shot concept scores: CLIP cosine similarity
between an image embedding and each concept phrase's text embedding, over a
large ungrouped vocabulary (Q3). Reuses embed.py's already-extracted image
features; only the text side is new.

Vocabularies: datasets/concept_vocabularies/{lfcbm,vlgcbm,labo}_cub_filtered.txt,
recovered from the original releases.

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
    """CLIP text embeddings, L2-normalized to match embed.py's image side (so
    a dot product is cosine similarity). Chunked so a huge vocabulary
    (LaBo's 10k phrases) doesn't hold every activation in RAM at once."""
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
