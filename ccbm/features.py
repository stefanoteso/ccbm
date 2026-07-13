"""One-off frozen CLIP feature extraction for CUB-200-2011.

This is the ONLY module in ccbm/ that imports torch. It is meant to be run
once (via embed.py) to cache penultimate-layer features to disk; everything
downstream (concept probe, inference layer, certification) is pure
numpy/scikit-learn and never imports this module.

Requires the `features` optional dependency group (`uv sync --extra features`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def extract_clip_features(
    image_paths: list[str],
    model_name: str = "ViT-B-32-quickgelu",
    pretrained: str = "openai",
    batch_size: int = 64,
    device: str = "cpu",
) -> np.ndarray:
    """Returns (len(image_paths), d) L2-normalized CLIP image embeddings."""
    import open_clip
    import torch
    from PIL import Image

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(device).eval()

    feats = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            imgs = torch.stack(
                [preprocess(Image.open(p).convert("RGB")) for p in batch_paths]
            ).to(device)
            z = model.encode_image(imgs)
            z = z / z.norm(dim=-1, keepdim=True)
            feats.append(z.cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float32)


def extract_clip_features_resumable(
    image_paths: list[str],
    out_dir: str | Path,
    model_name: str = "ViT-B-32-quickgelu",
    pretrained: str = "openai",
    batch_size: int = 100,
    device: str = "cpu",
    num_threads: int | None = None,
) -> None:
    """Same embeddings as extract_clip_features, but processed and saved one
    batch (~100 images) at a time to `out_dir` -- so an interrupted run loses
    at most one in-flight batch, and simply re-running this function resumes
    from the first missing chunk (already-written chunk files are skipped).

    Each chunk is written atomically (temp file + rename) so a checkpoint file
    is never left half-written. Chunk filenames encode the starting index
    (e.g. "0000100.npy" for images [100, 200)) so consolidate_chunks can later
    reassemble them in the original image_paths order.

    num_threads caps PyTorch's CPU intra-op thread pool (set both here AND via
    the OMP_NUM_THREADS/MKL_NUM_THREADS env vars before importing torch, since
    torch.set_num_threads alone does not always constrain every BLAS backend
    it delegates to) -- use this to leave some cores free for other work.
    """
    import os

    if num_threads is not None:
        os.environ.setdefault("OMP_NUM_THREADS", str(num_threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(num_threads))

    import open_clip
    import torch
    from PIL import Image

    if num_threads is not None:
        torch.set_num_threads(num_threads)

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
            # write through a file handle (not a bare path) so np.save does
            # NOT silently append its own ".npy" suffix on top of ".tmp" --
            # it only does that string-suffix-guessing when given a path/str.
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
    out_dir: str | Path, n_images: int, batch_size: int = 100
) -> np.ndarray:
    """Reassemble the per-batch .npy chunks written by
    extract_clip_features_resumable back into one (n_images, d) array, in
    original image_paths order. Raises if any expected chunk is missing."""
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


def save_features(path: str | Path, features: np.ndarray, **arrays: np.ndarray) -> None:
    np.savez_compressed(path, features=features, **arrays)


def load_features(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}
