"""Extract CLIP features for supported datasets.

Requires the `features` optional dependency group plus an accelerator group,
`cpu` or `gpu` (mutually exclusive -- see pyproject.toml's tool.uv.sources,
which points `gpu` at CUDA 13.2 wheels).

Usage:
    uv run --extra features --extra cpu python embed.py --dataset cub --model ViT-L-14-quickgelu
    uv run --extra features --extra gpu python embed.py --dataset celeba --model ViT-L-14-quickgelu --device cuda
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

from ccbm.data import load_celeba, load_cub
from ccbm.features import save_features

DATASETS = ["cub", "celeba"]
MODELS = [
    "ConvNext-Base",  # Convolutional
    "ViT-L-14-quickgelu",  # Original CLIP
]
_PRETRAINED = "openai"  # the only weights anything in this codebase uses


def extract_clip_features_resumable(
    image_paths: list[str],
    out_dir: str | Path,
    model_name: str,
    pretrained: str,
    batch_size: int,
    device: str,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(device).eval()

    n = len(image_paths)
    n_batches = (n + batch_size - 1) // batch_size
    n_skipped = n_done = 0
    with torch.no_grad():
        for bi, start in enumerate(range(0, n, batch_size)):
            out_path = out_dir / f"{start:07d}.npy"
            if out_path.exists():
                n_skipped += 1
                continue
            batch_paths = image_paths[start : start + batch_size]
            imgs = torch.stack(
                [preprocess(Image.open(p).convert("RGB")) for p in batch_paths]
            ).to(device)
            z = model.encode_image(imgs)
            z = z / z.norm(dim=-1, keepdim=True)
            arr = z.cpu().numpy().astype(np.float32)
            # write through a file handle (not a bare path) so np.save does NOT
            # silently append its own ".npy" suffix on top of ".tmp"
            tmp_path = out_path.with_name(out_path.name + ".tmp")
            with open(tmp_path, "wb") as fh:
                np.save(fh, arr)
            tmp_path.rename(out_path)  # atomic on the same filesystem
            n_done += 1
            print(
                f"[{bi + 1}/{n_batches}] saved {out_path.name} "
                f"({len(batch_paths)} images, {n_done} done this run, {n_skipped} resumed)",
                flush=True,
            )
    print(
        f"done: {n_done} batches computed, {n_skipped} resumed from existing chunks, "
        f"{n_done + n_skipped}/{n_batches} total."
    )


def consolidate_chunks(
    out_dir: str | Path, n_images: int, batch_size: int
) -> np.ndarray:
    """Reassemble the per-batch .npy chunks written above, in original
    image_paths order. Raises if any expected chunk is missing."""
    out_dir = Path(out_dir)
    chunks = []
    for start in range(0, n_images, batch_size):
        path = out_dir / f"{start:07d}.npy"
        if not path.exists():
            raise FileNotFoundError(
                f"missing chunk {path} -- extraction is incomplete, re-run to resume"
            )
        chunks.append(np.load(path))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    print(f"loading {args.dataset}...", flush=True)
    if args.dataset == "cub":
        data = load_cub("datasets/CUB_200_2011")
    else:
        data = load_celeba("datasets/CelebA")
    print(f"{len(data.image_paths)} images, {len(data.attribute_names)} concepts")

    out_path = Path(f"features/{args.dataset}_clip.npz")
    chunk_dir = f"features/{args.dataset}_clip_chunks"

    print(
        f"extracting {args.model}/{_PRETRAINED} features on {args.device} "
        f"({args.batch_size}-image checkpoints, resumable)...",
        flush=True,
    )
    t0 = time.time()
    extract_clip_features_resumable(
        data.image_paths,
        out_dir=chunk_dir,
        model_name=args.model,
        pretrained=_PRETRAINED,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(f"extraction pass done in {time.time() - t0:.1f}s")

    print("consolidating chunks...", flush=True)
    features = consolidate_chunks(
        chunk_dir, n_images=len(data.image_paths), batch_size=args.batch_size
    )
    print(f"consolidated features shape {features.shape}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_features(
        out_path,
        features=features,
        concept_labels=data.concept_labels,
        labels=data.labels,
        split=data.split,
    )
    print(f"saved to {out_path}")


if __name__ == "__main__":
    main()
