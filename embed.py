"""Extract CLIP features for supported (image-based) datasets.

Both MODELS go through open_clip. ViT-L-14-quickgelu/pretrained="openai" is
the default -- used by every reported result/table -- and is OpenAI's
original released checkpoint (open_clip's "openai" tag exists specifically
to load those original weights rather than a LAION retrain). ConvNext-Base
is kept for the natural-CAXp outer-approximation work (see the task list),
where a conv-only backbone is expected to propagate IBP/zonotope bounds far
more tightly than ViT's self-attention does -- note it IS a different
training run (LAION-2B, no OpenAI-released ConvNext-CLIP exists), so any
future comparison between the two also carries a training-data confound,
not just an architecture one.

Requires the `features` optional dependency group plus an accelerator group,
`cpu` or `gpu` (mutually exclusive -- see pyproject.toml's tool.uv.sources,
which points `gpu` at CUDA 13.2 wheels).

Usage:
    uv run --extra features --extra cpu python embed.py --dataset cub --model ViT-L-14-quickgelu
    uv run --extra features --extra gpu python embed.py --dataset celeba --model ViT-L-14-quickgelu --device cuda
    uv run --extra features --extra cpu python embed.py --dataset cub --model ConvNext-Base
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable

import numpy as np
import open_clip
import torch
from PIL import Image

from ccbm.data import DATASETS as _DATASETS
from ccbm.data import BACKBONE_DATASETS
from ccbm.features import chunk_dir, feature_path, save_features

# open_clip (model, pretrained) tag, keyed by our own MODELS name.
# convnext_base_w / laion2b_s13b_b82k is LAION's standard ConvNext-B CLIP
# release (no OpenAI-trained ConvNext-CLIP checkpoint exists).
_OPEN_CLIP_MODELS = {
    "ViT-L-14-quickgelu": ("ViT-L-14-quickgelu", "openai"),
    "ConvNext-Base": ("convnext_base_w", "laion2b_s13b_b82k"),
}
MODELS = list(_OPEN_CLIP_MODELS)

Encoder = Callable[[list[Image.Image]], np.ndarray]


def build_encoder(model: str, device: str) -> Encoder:
    model_name, pretrained = _OPEN_CLIP_MODELS[model]
    net, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    net = net.to(device).eval()

    def encode(images: list[Image.Image]) -> np.ndarray:
        imgs = torch.stack([preprocess(im) for im in images]).to(device)
        with torch.no_grad():
            z = net.encode_image(imgs)
        z = z / z.norm(dim=-1, keepdim=True)
        return z.cpu().numpy().astype(np.float32)

    return encode


def extract_clip_features_resumable(
    image_paths: list[str],
    out_dir: str | Path,
    encode: Encoder,
    batch_size: int,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(image_paths)
    n_batches = (n + batch_size - 1) // batch_size
    n_skipped = n_done = 0
    for bi, start in enumerate(range(0, n, batch_size)):
        out_path = out_dir / f"{start:07d}.npy"
        if out_path.exists():
            n_skipped += 1
            continue
        batch_paths = image_paths[start : start + batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        arr = encode(images)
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
    parser.add_argument("--dataset", choices=BACKBONE_DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    print(f"loading {args.dataset}...", flush=True)
    loader, default_root = _DATASETS[args.dataset]
    data = loader(default_root)
    print(f"{len(data.image_paths)} images, {len(data.attribute_names)} concepts")

    out_path = feature_path(args.dataset, args.model)
    chunks_dir = chunk_dir(args.dataset, args.model)

    print(
        f"extracting {args.model} features on {args.device} "
        f"({args.batch_size}-image checkpoints, resumable)...",
        flush=True,
    )
    t0 = time.time()
    encode = build_encoder(args.model, args.device)
    extract_clip_features_resumable(
        data.image_paths, out_dir=chunks_dir, encode=encode, batch_size=args.batch_size
    )
    print(f"extraction pass done in {time.time() - t0:.1f}s")

    print("consolidating chunks...", flush=True)
    features = consolidate_chunks(
        chunks_dir, n_images=len(data.image_paths), batch_size=args.batch_size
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
