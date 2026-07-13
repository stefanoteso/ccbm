"""Extract & cache frozen CLIP features for CUB-200-2011 or CelebA.

CUB (~12K images) is extracted in one plain batched pass. CelebA (202,599
images, multi-hour on CPU) uses a resumable path instead: images are
processed in ~100-image batches, each saved to its own chunk file under
--chunk-dir immediately after computing it. If the process is interrupted
(crash, kill, power loss), just re-run the same command -- already-written
chunks are skipped, so no progress is lost beyond the single batch that was
in flight. Once every chunk is present, they're consolidated into a single
--out .npz.

Usage:
    uv run --extra features python embed.py --dataset cub \\
        [--data-root datasets/CUB_200_2011] [--out features/cub_clip.npz]
    uv run --extra features python embed.py --dataset celeba \\
        --data-root datasets/CelebA --num-threads 10
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from ccbm.data import load_celeba, load_cub
from ccbm.features import (
    consolidate_chunks,
    extract_clip_features,
    extract_clip_features_resumable,
    save_features,
)


def _embed_cub(args: argparse.Namespace) -> None:
    print("loading CUB metadata...", flush=True)
    data = load_cub(args.data_root)
    print(
        f"{len(data.image_paths)} images, {len(data.class_names)} classes, {len(data.attribute_names)} attrs"
    )

    print(
        f"extracting {args.model}/{args.pretrained} features on CPU (this will take a while)...",
        flush=True,
    )
    t0 = time.time()
    features = extract_clip_features(
        data.image_paths,
        model_name=args.model,
        pretrained=args.pretrained,
        batch_size=args.batch_size,
    )
    print(f"done in {time.time() - t0:.1f}s, features shape {features.shape}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_features(
        out_path,
        features=features,
        labels=data.labels,
        split_is_train=data.split_is_train,
        concept_labels=data.concept_labels,
    )
    print(f"saved to {out_path}")


def _embed_celeba(args: argparse.Namespace) -> None:
    print("loading CelebA metadata...", flush=True)
    data = load_celeba(args.data_root)
    print(f"{len(data.image_paths)} images, {len(data.attribute_names)} attributes")

    print(
        f"extracting {args.model}/{args.pretrained} features on CPU "
        f"({args.num_threads} threads, {args.batch_size}-image checkpoints, resumable)...",
        flush=True,
    )
    t0 = time.time()
    extract_clip_features_resumable(
        data.image_paths,
        out_dir=args.chunk_dir,
        model_name=args.model,
        pretrained=args.pretrained,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
    )
    print(f"extraction pass done in {time.time() - t0:.1f}s")

    print("consolidating chunks...", flush=True)
    features = consolidate_chunks(
        args.chunk_dir, n_images=len(data.image_paths), batch_size=args.batch_size
    )
    print(f"consolidated features shape {features.shape}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_features(
        out_path,
        features=features,
        attrs=data.attrs,
        attribute_names=data.attribute_names,
        split=data.split,
    )
    print(f"saved to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cub", "celeba"], required=True)
    parser.add_argument(
        "--data-root",
        default=None,
        help="defaults to datasets/CUB_200_2011 or datasets/CelebA",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="defaults to features/cub_clip.npz or features/celeba_clip.npz",
    )
    parser.add_argument("--model", default="ViT-B-32-quickgelu")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="images per pass (CUB) or per checkpoint chunk (CelebA); defaults to 64/100",
    )
    parser.add_argument(
        "--chunk-dir", default="features/celeba_clip_chunks", help="CelebA only"
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=10,
        help="CelebA only: cap PyTorch CPU threads (leave cores free)",
    )
    args = parser.parse_args()

    if args.dataset == "cub":
        args.data_root = args.data_root or "datasets/CUB_200_2011"
        args.out = args.out or "features/cub_clip.npz"
        args.batch_size = args.batch_size or 64
        _embed_cub(args)
    else:
        args.data_root = args.data_root or "datasets/CelebA"
        args.out = args.out or "features/celeba_clip.npz"
        args.batch_size = args.batch_size or 100
        _embed_celeba(args)


if __name__ == "__main__":
    main()
