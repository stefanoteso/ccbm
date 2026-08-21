"""Dataset loaders: CUB-200-2011, CelebA, and three UCI tabular datasets (
Car Evaluation, Mushroom, Nursery)."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np


def _one_hot_vote_per_group(
    vote_share: np.ndarray, groups: list[np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """One-hot majority vote per group: highest vote share wins, ties broken
    at random. (n, k) -> boolean (n, k). Columns in no group stay all-False,
    so callers with ungrouped columns must handle those themselves."""
    n, k = vote_share.shape
    one_hot = np.zeros((n, k), dtype=bool)
    for g in groups:
        shares = vote_share[:, g]  # (n, len(g))
        max_share = shares.max(axis=1, keepdims=True)
        is_max = shares >= max_share - 1e-12
        winners = np.array([g[rng.choice(np.nonzero(row)[0])] for row in is_max])
        one_hot[np.arange(n), winners] = True
    return one_hot


@dataclass
class Data:
    """Schema shared by every loader here. Fields a dataset lacks get the
    empty value (image_paths=[] for tabular, attribute_groups=[] for
    CelebA) rather than being omitted."""

    concept_labels: np.ndarray  # (N, k) float32 in {0,1}
    labels: np.ndarray  # (N,) int, 0-indexed class id
    split: np.ndarray  # (N,) int: 0=train, 1=val, 2=test
    class_names: list[str]
    attribute_names: list[str]  # (k,)
    attribute_groups: list[np.ndarray]  # index arrays, one per one-hot group
    image_paths: list[str] = field(default_factory=list)  # absolute paths; [] if imageless


def load_cub(root: str | Path) -> Data:
    """Standard Caltech layout (root/CUB_200_2011/{images.txt, classes.txt,
    attributes/, ...}).

    Concept labels are CLASS-level, not per-image: every image of a class gets
    that class's majority vote, so the test split holds only ~200 distinct
    concept vectors. The vote is per one-hot group (argmax over the group's
    shares), not Koh et al.'s per-attribute threshold, which is not one-hot in
    general. Computed from TRAIN images only, as Koh et al. do.

    No native val split -- ensure_val_split carves one from train.
    """
    root = Path(root)
    base = root / "CUB_200_2011"
    if not base.exists():
        base = root  # allow pointing straight at the inner CUB_200_2011 dir

    images_dir = base / "images"

    image_ids, rel_paths = [], []
    for line in (base / "images.txt").read_text().splitlines():
        img_id, rel_path = line.split(maxsplit=1)
        image_ids.append(int(img_id))
        rel_paths.append(rel_path)
    n = len(image_ids)
    id_to_idx = {img_id: i for i, img_id in enumerate(image_ids)}
    image_paths = [str(images_dir / p) for p in rel_paths]

    labels = np.zeros(n, dtype=int)
    for line in (base / "image_class_labels.txt").read_text().splitlines():
        img_id, class_id = (int(x) for x in line.split())
        labels[id_to_idx[img_id]] = class_id - 1  # 0-index

    split_is_train = np.zeros(n, dtype=bool)
    for line in (base / "train_test_split.txt").read_text().splitlines():
        img_id, is_train = (int(x) for x in line.split())
        split_is_train[id_to_idx[img_id]] = bool(is_train)

    class_names = []
    for line in (base / "classes.txt").read_text().splitlines():
        _, name = line.split(maxsplit=1)
        class_names.append(name)
    num_classes = len(class_names)

    attribute_names = []
    attr_file = root / "attributes.txt"
    if not attr_file.exists():
        attr_file = base / "attributes.txt"
    for line in attr_file.read_text().splitlines():
        _, name = line.split(maxsplit=1)
        attribute_names.append(name)
    k = len(attribute_names)

    groups: dict[str, list[int]] = {}
    for i, name in enumerate(attribute_names):
        prefix = name.split("::", maxsplit=1)[0]
        groups.setdefault(prefix, []).append(i)
    attribute_groups = [np.array(idx, dtype=int) for idx in groups.values()]

    presence_sum = np.zeros((num_classes, k), dtype=np.float64)
    presence_count = np.zeros((num_classes, k), dtype=np.float64)
    attr_path = base / "attributes" / "image_attribute_labels.txt"
    for line in attr_path.read_text().splitlines():
        # some rows have a stray extra field before the time column; only the
        # first four columns (image_id, attribute_id, is_present, certainty_id)
        # are needed here.
        parts = line.split()
        img_id, attr_id, is_present = int(parts[0]), int(parts[1]), int(parts[2])
        idx = id_to_idx[img_id]
        if not split_is_train[idx]:
            continue  # train-split images only, matching Koh et al. 2020
        cls = labels[idx]
        presence_sum[cls, attr_id - 1] += is_present
        presence_count[cls, attr_id - 1] += 1
    vote_share = presence_sum / np.maximum(presence_count, 1)

    class_attrs = _one_hot_vote_per_group(
        vote_share, attribute_groups, np.random.default_rng(0)
    )
    concept_labels = class_attrs[labels].astype(np.float32)
    split = ensure_val_split(np.where(split_is_train, 0, 2), labels)

    return Data(
        image_paths=image_paths,
        labels=labels,
        split=split,
        concept_labels=concept_labels,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
    )


def load_celeba(
    root: str | Path, images_dir: str | Path | None = None, target: str = "Male"
) -> Data:
    """Kaggle-mirrored CelebA layout: list_attr_celeba.csv (40 cols of -1/1),
    list_eval_partition.csv (native 0/1/2 split), and img_align_celeba/ --
    the last only needed for image_paths."""
    root = Path(root)

    with open(root / "list_attr_celeba.csv", newline="") as f:
        rows = list(csv.reader(f))
    attribute_names = rows[0][1:]
    image_ids = [r[0] for r in rows[1:]]
    attrs = (
        np.array([[int(x) for x in r[1:]] for r in rows[1:]], dtype=np.float32) > 0
    ).astype(np.float32)

    split_by_id: dict[str, int] = {}
    with open(root / "list_eval_partition.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for image_id, partition in reader:
            split_by_id[image_id] = int(partition)
    split = np.array([split_by_id[i] for i in image_ids], dtype=int)

    images_dir = (
        Path(images_dir) if images_dir is not None else root / "img_align_celeba"
    )
    image_paths = [str(images_dir / image_id) for image_id in image_ids]

    # The raw file has no concept/label distinction, so fold the target
    # attribute into labels and keep the other 39 as concepts.
    target_idx = attribute_names.index(target)
    concept_idx = [i for i in range(len(attribute_names)) if i != target_idx]

    return Data(
        concept_labels=attrs[:, concept_idx],
        labels=attrs[:, target_idx].astype(int),
        split=split,
        class_names=[f"not_{target}", target],
        attribute_names=[attribute_names[i] for i in concept_idx],
        attribute_groups=[],  # CelebA's 39 remaining attributes are independent binary concepts
        image_paths=image_paths,
    )


def _stratified_split(labels: np.ndarray, train_frac: float, seed: int) -> np.ndarray:
    """Per-class shuffled split (0=train, 2=test) so small classes survive in
    both. No val bucket; call ensure_val_split for that."""
    rng = np.random.default_rng(seed)
    split_is_train = np.zeros(len(labels), dtype=bool)
    for cls in np.unique(labels):
        idx = np.nonzero(labels == cls)[0]
        rng.shuffle(idx)
        n_train = max(1, round(len(idx) * train_frac))
        n_train = min(n_train, len(idx) - 1) if len(idx) > 1 else len(idx)
        split_is_train[idx[:n_train]] = True
    return np.where(split_is_train, 0, 2)


VAL_FRAC = 0.10  # 10% of the TRAIN portion, leaving the test split untouched
VAL_SEED = 0


def ensure_val_split(
    split: np.ndarray,
    labels: np.ndarray,
    val_frac: float = VAL_FRAC,
    seed: int = VAL_SEED,
    min_per_class: int = 2,
) -> np.ndarray:
    """Carve a val bucket (1) out of train (0), stratified per class. Test is
    never touched. Idempotent: a native val split (CelebA, Derm7pt, WBCAtt)
    is returned unchanged. Deterministic given (labels, val_frac, seed).

    Standalone rather than inlined into the loaders because the split reaches
    consumers by two routes that must agree -- these loaders, and the cached
    feature .npz that embed.py baked `split` into. ccbm.features.load_features
    applies it too; patching only one side would leave the backbone regime on
    a val-less split and silently fall back to test-selected lambdas.

    Classes too small to give `min_per_class` val instances stay wholly in
    train, so no class is wiped out of training.
    """
    split = np.asarray(split).copy()
    if np.any(split == 1):
        return split  # native val split already present
    rng = np.random.default_rng(seed)
    for cls in np.unique(labels):
        idx = np.nonzero((labels == cls) & (split == 0))[0]
        if len(idx) == 0:
            continue
        n_val = int(round(len(idx) * val_frac))
        # Keep >=1 train instance per class; skip slices too thin to measure.
        n_val = min(n_val, max(0, len(idx) - 1))
        if n_val < min_per_class:
            continue
        rng.shuffle(idx)
        split[idx[:n_val]] = 1
    return split


def _one_hot_encode_columns(
    columns: list[list[str]], names: list[str]
) -> tuple[np.ndarray, list[str], list[np.ndarray]]:
    """One-hot each categorical column -> (N, k) matrix, "name=value" concept
    names, and one (ragged) index array per column."""
    n = len(columns[0])
    concept_labels_cols, attribute_names, attribute_groups = [], [], []
    offset = 0
    for name, col in zip(names, columns):
        values = sorted(set(col))
        block = np.zeros((n, len(values)), dtype=np.float32)
        for i, v in enumerate(col):
            block[i, values.index(v)] = 1.0
        concept_labels_cols.append(block)
        attribute_names.extend(f"{name}={v}" for v in values)
        attribute_groups.append(np.arange(offset, offset + len(values)))
        offset += len(values)
    return (
        np.concatenate(concept_labels_cols, axis=1),
        attribute_names,
        attribute_groups,
    )


def load_car_evaluation(
    root: str | Path, train_frac: float = 0.8, seed: int = 0
) -> Data:
    """UCI Car Evaluation: 1728 cars, 6 categorical attributes -> 6 groups /
    21 concepts. Target binarized to unacc vs. acc+good+vgood.

    Expects root/car.data from the UCI zip.
    """
    root = Path(root)
    rows = [
        line.split(",")
        for line in (root / "car.data").read_text().splitlines()
        if line.strip()
    ]

    names = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]
    columns = [[r[i] for r in rows] for i in range(6)]
    concept_labels, attribute_names, attribute_groups = _one_hot_encode_columns(
        columns, names
    )

    class_names = ["unacc", "acc"]
    labels = np.array([0 if r[6] == "unacc" else 1 for r in rows], dtype=int)
    split = ensure_val_split(
        _stratified_split(labels, train_frac, seed), labels, seed=seed
    )

    return Data(
        concept_labels=concept_labels,
        labels=labels,
        split=split,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
    )


def load_mushroom(
    root: str | Path, train_frac: float = 0.8, seed: int = 0
) -> Data:
    """UCI Mushroom: 8124 mushrooms, binary target, 22 categorical attributes
    -> 22 groups / 117 concepts. Near-perfectly separable (dense F1 = 1.00),
    so fitted weights are under-determined and weight-ranked k* is unstable.

    Expects root/agaricus-lepiota.data from the UCI zip.
    """
    root = Path(root)
    rows = [
        line.split(",")
        for line in (root / "agaricus-lepiota.data").read_text().splitlines()
        if line.strip()
    ]

    names = [f"attr{i}" for i in range(22)]
    columns = [[r[i] for r in rows] for i in range(1, 23)]
    concept_labels, attribute_names, attribute_groups = _one_hot_encode_columns(
        columns, names
    )

    class_names = ["e", "p"]
    labels = np.array([0 if r[0] == "e" else 1 for r in rows], dtype=int)
    split = ensure_val_split(
        _stratified_split(labels, train_frac, seed), labels, seed=seed
    )

    return Data(
        concept_labels=concept_labels,
        labels=labels,
        split=split,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
    )


def load_nursery(
    root: str | Path, train_frac: float = 0.8, seed: int = 0
) -> Data:
    """UCI Nursery: 12960 applications, 8 categorical attributes -> 8 groups /
    27 concepts. The "recommend" class (2 instances) is dropped, leaving 4.

    Expects root/nursery.data (comma-separated: 8 categorical attributes,
    then class) as distributed in the UCI zip.
    """
    root = Path(root)
    rows = [
        line.split(",")
        for line in (root / "nursery.data").read_text().splitlines()
        if line.strip()
    ]
    rows = [r for r in rows if r[8] != "recommend"]

    names = [
        "parents",
        "has_nurs",
        "form",
        "children",
        "housing",
        "finance",
        "social",
        "health",
    ]
    columns = [[r[i] for r in rows] for i in range(8)]
    concept_labels, attribute_names, attribute_groups = _one_hot_encode_columns(
        columns, names
    )

    class_names = sorted(set(r[8] for r in rows))
    cls_to_id = {c: i for i, c in enumerate(class_names)}
    labels = np.array([cls_to_id[r[8]] for r in rows], dtype=int)
    split = ensure_val_split(
        _stratified_split(labels, train_frac, seed), labels, seed=seed
    )

    return Data(
        concept_labels=concept_labels,
        labels=labels,
        split=split,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
    )


def load_wbcatt(root: str | Path) -> Data:
    """WBCAtt: blood cell microscopy, 11 PER-IMAGE categorical attributes ->
    11 groups / 31 concepts, 5-way cell-type label. Unlike CUB, concepts are
    rated per image, so they are not class-constant.

    Expects root/pbc_attr_v1_{train,val,test}.csv (from the wbcatt repo) plus
    the images under root/<path column>. Ships a native val split
    (6169/1030/3099).
    """
    root = Path(root)
    rows: list[dict[str, str]] = []
    splits: list[int] = []
    for split_id, name in ((0, "train"), (1, "val"), (2, "test")):
        with open(root / f"pbc_attr_v1_{name}.csv", newline="") as f:
            for row in csv.DictReader(f):
                rows.append(row)
                splits.append(split_id)
    split = np.array(splits, dtype=int)

    concept_cols = [
        "cell_size",
        "cell_shape",
        "nucleus_shape",
        "nuclear_cytoplasmic_ratio",
        "chromatin_density",
        "cytoplasm_vacuole",
        "cytoplasm_texture",
        "cytoplasm_colour",
        "granule_type",
        "granule_colour",
        "granularity",
    ]
    columns = [[r[c] for r in rows] for c in concept_cols]
    concept_labels, attribute_names, attribute_groups = _one_hot_encode_columns(
        columns, concept_cols
    )

    class_names = sorted({r["label"] for r in rows})
    cls_to_id = {c: i for i, c in enumerate(class_names)}
    labels = np.array([cls_to_id[r["label"]] for r in rows], dtype=int)
    image_paths = [str(root / r["path"]) for r in rows]

    return Data(
        concept_labels=concept_labels,
        labels=labels,
        split=split,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
        image_paths=image_paths,
    )


def _derm7pt_diagnosis_class(raw: str) -> str:
    """Kawahara et al.'s 5-class grouping of derm7pt's 20 raw diagnoses.
    Keyword-matched, not exact strings, so case/spacing variants are safe."""
    s = raw.lower()
    if "basal cell carcinoma" in s:
        return "BCC"
    if "melanoma" in s:  # catches all 6 melanoma subtypes; doesn't false-match melanosis
        return "MEL"
    if "nevus" in s:  # blue/clark/combined/congenital/dermal/recurrent/reed-or-spitz
        return "NEV"
    if "seborrheic keratosis" in s:
        return "SK"
    return "MISC"  # dermatofibroma, lentigo, melanosis, vascular lesion, misc


def load_derm7pt(root: str | Path) -> Data:
    """Derm7pt: 1011 skin lesions, 7 dermoscopic checklist criteria -> 7
    groups / 28 concepts, 5-class diagnosis. The checklist is a scoring
    heuristic, so (unlike CUB) concepts don't determine the class. Heavily
    imbalanced (NEV 575 of 1011), hence the low F1 this dataset reaches.

    Needs manual registration at derm.cs.sfu.ca -- no scriptable download.
    Expects root/meta/{meta.csv, train,valid,test_indexes.csv} and
    root/images/. Native split 413/203/395.

    Uses only the dermoscopic photo (`derm`); `clinic` is an alternate shot
    of the SAME case, not a second instance.
    """
    root = Path(root)
    with open(root / "meta" / "meta.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)

    concept_cols = [
        "pigment_network",
        "blue_whitish_veil",
        "vascular_structures",
        "pigmentation",
        "streaks",
        "dots_and_globules",
        "regression_structures",
    ]
    columns = [[r[c] for r in rows] for c in concept_cols]
    concept_labels, attribute_names, attribute_groups = _one_hot_encode_columns(
        columns, concept_cols
    )

    class_names = ["BCC", "NEV", "MEL", "MISC", "SK"]
    cls_to_id = {c: i for i, c in enumerate(class_names)}
    labels = np.array(
        [cls_to_id[_derm7pt_diagnosis_class(r["diagnosis"])] for r in rows], dtype=int
    )

    split = np.full(n, -1, dtype=int)
    for split_id, name in ((0, "train"), (1, "valid"), (2, "test")):
        with open(root / "meta" / f"{name}_indexes.csv", newline="") as f:
            idx = [int(r["indexes"]) for r in csv.DictReader(f)]
        split[idx] = split_id
    assert np.all(split >= 0), "every case must appear in exactly one of train/valid/test"

    image_paths = [str(root / "images" / r["derm"]) for r in rows]

    return Data(
        concept_labels=concept_labels,
        labels=labels,
        split=split,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
        image_paths=image_paths,
    )


def load_cifar100(root: str | Path) -> Data:
    """CIFAR-100: 60000 32x32 images, 100 classes, NO concept annotations --
    feeds only Q3's zero-shot vocabulary regime (score_concepts.py), never
    Q1/Q2 (concept_labels is empty). Materializes the pickled batches to PNG
    files once (embed.py needs file paths), then reuses them.

    Expects root/cifar-100-python/{train,test,meta} from the official
    tarball (https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz).
    """
    import pickle

    from PIL import Image

    root = Path(root)
    batch_dir = root / "cifar-100-python"
    with open(batch_dir / "meta", "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    class_names = [n.decode() for n in meta[b"fine_label_names"]]

    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    image_paths, labels, split = [], [], []
    for split_id, name in ((0, "train"), (2, "test")):
        with open(batch_dir / name, "rb") as f:
            batch = pickle.load(f, encoding="bytes")
        imgs = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        for i, (img, label) in enumerate(zip(imgs, batch[b"fine_labels"])):
            path = images_dir / f"{name}_{i:05d}.png"
            if not path.exists():
                Image.fromarray(img).save(path)
            image_paths.append(str(path))
            labels.append(label)
            split.append(split_id)

    labels = np.array(labels, dtype=int)
    return Data(
        concept_labels=np.zeros((len(labels), 0), dtype=np.float32),
        labels=labels,
        split=ensure_val_split(np.array(split, dtype=int), labels),
        class_names=class_names,
        attribute_names=[],
        attribute_groups=[],
        image_paths=image_paths,
    )


# dataset key -> (loader, default data-root), shared by train.py/sweep.py.
DATASETS: dict[str, tuple[Callable[[str], Data], str]] = {
    "cub": (load_cub, "datasets/CUB_200_2011"),
    "celeba": (load_celeba, "datasets/CelebA"),
    "car": (load_car_evaluation, "datasets/car_evaluation"),
    "mushroom": (load_mushroom, "datasets/mushroom"),
    "nursery": (load_nursery, "datasets/nursery"),
    "derm7pt": (load_derm7pt, "datasets/Derm7pt"),
    "wbcatt": (load_wbcatt, "datasets/WBCAtt"),
    "cifar100": (load_cifar100, "datasets/CIFAR100"),
}

# The image-based subset of DATASETS: usable with embed.py and --backbone.
# Shared so embed.py and train.py can't disagree about which those are.
BACKBONE_DATASETS = ("cub", "celeba", "derm7pt", "wbcatt")
