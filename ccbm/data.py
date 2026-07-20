"""Dataset loaders: CUB-200-2011, CelebA, and four UCI tabular datasets (Zoo,
Car Evaluation, Mushroom, Nursery)."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def _one_hot_vote_per_group(
    vote_share: np.ndarray, groups: list[np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """For each row (class) and each group, sets the single highest-vote-share
    member to True (all others False) -- a genuine one-hot majority vote, with
    ties among the max broken uniformly at random. `vote_share` is (n, k);
    returns a boolean (n, k) array. Columns not covered by any group in
    `groups` are left all-False (callers with ungrouped columns must handle
    them separately, e.g. via an independent per-column threshold)."""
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
class CUBData:
    """Expects the standard Caltech layout, e.g.:
        datasets/CUB_200_2011/attributes.txt
        datasets/CUB_200_2011/CUB_200_2011/images/...
        datasets/CUB_200_2011/CUB_200_2011/images.txt
        datasets/CUB_200_2011/CUB_200_2011/image_class_labels.txt
        datasets/CUB_200_2011/CUB_200_2011/train_test_split.txt
        datasets/CUB_200_2011/CUB_200_2011/classes.txt
        datasets/CUB_200_2011/CUB_200_2011/attributes/image_attribute_labels.txt

    Ground-truth concept labels are a class-level vote over the (noisy) per-image
    attribute annotations: every image of a class is assigned that class's vote
    outcome, not its own (noisy) per-image annotation. Unlike Koh et al. 2020's
    plain per-attribute >=0.5 threshold, the vote is taken PER ONE-HOT GROUP (e.g.
    "has_bill_shape::*") via argmax over the group's vote shares, ties broken
    uniformly at random -- see _one_hot_vote_per_group's docstring for why a plain
    per-attribute threshold is not one-hot in general (0/200 CUB classes were,
    empirically) and why filtering to a fixed attribute subset first (as Koh et
    al.'s 112-attribute list does) was tried and rejected (fabricates the wrong
    winner in 60.8% of class-groups).
    """

    image_paths: list[str]  # absolute paths, indexed like everything else below
    labels: np.ndarray  # (N,) int, 0-indexed class id
    split_is_train: np.ndarray  # (N,) bool
    concept_labels: np.ndarray  # (N, k) float32 in {0,1}, class-level majority vote
    class_names: list[str]  # (200,)
    attribute_names: list[str]  # (k,) e.g. "has_bill_shape::curved_(up_or_down)"
    attribute_groups: list[np.ndarray]  # index arrays, one per "has_xxx::" prefix

    @property
    def attrs(self) -> np.ndarray:
        """Alias for concept_labels: same (N, k) float32 {0,1} shape/meaning
        as CelebAData.attrs, so callers (e.g. embed.py) can treat both
        datasets uniformly."""
        return self.concept_labels

    @property
    def split(self) -> np.ndarray:
        """CelebA-style int split (0=train, 2=test; CUB has no val bucket),
        derived from split_is_train for the same uniform-interface reason."""
        return np.where(self.split_is_train, 0, 2)


def load_cub(root: str | Path) -> CUBData:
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
        cls = labels[id_to_idx[img_id]]
        presence_sum[cls, attr_id - 1] += is_present
        presence_count[cls, attr_id - 1] += 1
    vote_share = presence_sum / np.maximum(presence_count, 1)

    class_attrs = _one_hot_vote_per_group(
        vote_share, attribute_groups, np.random.default_rng(0)
    )
    concept_labels = class_attrs[labels].astype(np.float32)

    return CUBData(
        image_paths=image_paths,
        labels=labels,
        split_is_train=split_is_train,
        concept_labels=concept_labels,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
    )


@dataclass
class CelebAData:
    attribute_names: list[str]  # (40,)
    attrs: np.ndarray  # (N, 40) float32 in {0,1} (-1/1 in the raw file)
    split: np.ndarray  # (N,) int: 0=train, 1=val, 2=test (official CelebA partition)
    image_paths: list[str] = field(
        default_factory=list
    )  # absolute paths, same order/index as attrs/split


def load_celeba(root: str | Path, images_dir: str | Path | None = None) -> CelebAData:
    """Expects the standard (e.g. Kaggle-mirrored) CelebA layout:
    list_attr_celeba.csv     -- image_id, then 40 columns of -1/1
    list_eval_partition.csv  -- image_id, partition (0=train, 1=val, 2=test)
    img_align_celeba/        -- optional; only needed if you want image_paths
                                 (e.g. for CLIP feature extraction). Pass
                                 images_dir explicitly if it's not
                                 root/"img_align_celeba", or leave
                                 image_paths empty by never reading images.
    """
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

    return CelebAData(
        attribute_names=attribute_names,
        attrs=attrs,
        split=split,
        image_paths=image_paths,
    )


def celeba_concept_columns(data: CelebAData, target: str) -> tuple[list[int], int]:
    """Split CelebA's 40 attributes into (concept_idx, target_idx) for
    predicting `target` from the other 39. The one shared derivation behind
    every CelebA experiment (train.py, sweep.py) -- callers apply their own
    split masks (train=partition 0, test=partition 2, val=1 unused) on top."""
    target_idx = data.attribute_names.index(target)
    concept_idx = [i for i in range(len(data.attribute_names)) if i != target_idx]
    return concept_idx, target_idx


@dataclass
class TabularConceptData:
    """Shared shape for the backbone-less UCI experiments (train.py):
    no images, no g -- concept_labels IS the raw input table, one-hot-encoded.
    Mirrors the subset of CUBData's fields that script actually reads
    (concept_labels, labels, split_is_train, attribute_groups);
    class_names/attribute_names are kept for reporting."""

    concept_labels: np.ndarray  # (N, k) float32 in {0,1}
    labels: np.ndarray  # (N,) int, 0-indexed class id
    split_is_train: np.ndarray  # (N,) bool
    class_names: list[str]
    attribute_names: list[str]  # (k,) e.g. "legs=4"
    attribute_groups: list[
        np.ndarray
    ]  # index arrays, one per categorical source column


def _stratified_split(labels: np.ndarray, train_frac: float, seed: int) -> np.ndarray:
    """Per-class shuffled split so small classes aren't wiped out of train or test."""
    rng = np.random.default_rng(seed)
    split_is_train = np.zeros(len(labels), dtype=bool)
    for cls in np.unique(labels):
        idx = np.nonzero(labels == cls)[0]
        rng.shuffle(idx)
        n_train = max(1, round(len(idx) * train_frac))
        n_train = min(n_train, len(idx) - 1) if len(idx) > 1 else len(idx)
        split_is_train[idx[:n_train]] = True
    return split_is_train


def _one_hot_encode_columns(
    columns: list[list[str]], names: list[str]
) -> tuple[np.ndarray, list[str], list[np.ndarray]]:
    """One-hot encode each categorical column independently; returns the
    concatenated (N, k) float32 matrix, the per-column "name=value" concept
    names, and the (possibly ragged) attribute_groups index arrays."""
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


def load_zoo(
    root: str | Path, train_frac: float = 0.8, seed: int = 0
) -> TabularConceptData:
    """UCI Zoo (https://archive.ics.uci.edu/dataset/111/zoo): 101 animals, 7
    classes, 16 attributes. 15 are genuinely boolean (kept as singleton
    "groups" of size 1, i.e. free/independent concepts -- ccbm's oracle
    treats ungrouped columns as an unconstrained box, which is the right
    semantics for an independent binary attribute); `legs` is categorical
    (values in {0,2,4,5,6,8}) and is one-hot encoded as a single 6-member
    group. This is the paper's "multi-class + (mostly) binary attributes"
    intermediate point between CelebA and CUB.

    Expects root/zoo.data (comma-separated: name, 15 booleans, legs, tail,
    domestic, catsize, type) as distributed in the UCI zip.
    """
    root = Path(root)
    rows = [
        line.split(",")
        for line in (root / "zoo.data").read_text().splitlines()
        if line.strip()
    ]

    bool_names = [
        "hair",
        "feathers",
        "eggs",
        "milk",
        "airborne",
        "aquatic",
        "predator",
        "toothed",
        "backbone",
        "breathes",
        "venomous",
        "fins",
        "tail",
        "domestic",
        "catsize",
    ]
    # column indices in zoo.data (0=name, 1..15 as above except legs/tail order, 16=type)
    col_idx = {
        "hair": 1,
        "feathers": 2,
        "eggs": 3,
        "milk": 4,
        "airborne": 5,
        "aquatic": 6,
        "predator": 7,
        "toothed": 8,
        "backbone": 9,
        "breathes": 10,
        "venomous": 11,
        "fins": 12,
        "legs": 13,
        "tail": 14,
        "domestic": 15,
        "catsize": 16,
    }
    type_idx = 17

    class_names_by_id = {
        1: "mammal",
        2: "bird",
        3: "reptile",
        4: "fish",
        5: "amphibian",
        6: "insect",
        7: "invertebrate",
    }
    labels = np.array([int(r[type_idx]) - 1 for r in rows], dtype=int)
    class_names = [class_names_by_id[i + 1] for i in range(7)]

    bool_blocks = [
        np.array([[float(r[col_idx[name]])] for r in rows], dtype=np.float32)
        for name in bool_names
    ]
    legs_col = [r[col_idx["legs"]] for r in rows]

    concept_labels_cols = list(bool_blocks)
    attribute_names = list(bool_names)
    # Booleans are left OUT of attribute_groups (not wrapped in singleton
    # groups): the oracle treats grouped columns as a one-hot simplex (must
    # sum to 1), which is wrong for an independently-free binary attribute --
    # only genuinely categorical columns (legs, below) belong in a group.
    attribute_groups: list[np.ndarray] = []

    legs_values = sorted(set(legs_col), key=int)
    legs_block = np.zeros((len(rows), len(legs_values)), dtype=np.float32)
    for i, v in enumerate(legs_col):
        legs_block[i, legs_values.index(v)] = 1.0
    offset = len(bool_names)
    concept_labels_cols.append(legs_block)
    attribute_names.extend(f"legs={v}" for v in legs_values)
    attribute_groups.append(np.arange(offset, offset + len(legs_values)))

    concept_labels = np.concatenate(concept_labels_cols, axis=1)
    split_is_train = _stratified_split(labels, train_frac, seed)

    return TabularConceptData(
        concept_labels=concept_labels,
        labels=labels,
        split_is_train=split_is_train,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
    )


def load_car_evaluation(
    root: str | Path, train_frac: float = 0.8, seed: int = 0
) -> TabularConceptData:
    """UCI Car Evaluation (https://archive.ics.uci.edu/dataset/19/car+evaluation):
    1728 cars, 6 categorical attributes (ragged group sizes: buying/maint 4,
    doors 4, persons 3, lug_boot 3, safety 3), one-hot encoded into 6 groups
    / 21 concept columns. Binarized to a binary target (unacc vs. the merged
    acc+good+vgood "acceptable" class) since it is the paper's "binary +
    categorical concepts" intermediate point between CelebA and CUB -- the
    original 4-way target would just land in CUB's cell (multi-class +
    categorical).

    Expects root/car.data (comma-separated: buying, maint, doors, persons,
    lug_boot, safety, class) as distributed in the UCI zip.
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
    split_is_train = _stratified_split(labels, train_frac, seed)

    return TabularConceptData(
        concept_labels=concept_labels,
        labels=labels,
        split_is_train=split_is_train,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
    )


def load_mushroom(
    root: str | Path, train_frac: float = 0.8, seed: int = 0
) -> TabularConceptData:
    """UCI Mushroom (https://archive.ics.uci.edu/dataset/73/mushroom): 8124
    mushrooms, binary target (edible/poisonous), 22 categorical attributes
    one-hot encoded into 22 ragged groups (sizes 1-12) / 117 concept columns.
    The paper's "binary + MANY categorical groups" point, extending the
    group-count axis well past load_car_evaluation's 6 groups. Best-single-
    concept F1 (odor alone) is 0.76 vs. dense F1 of 1.00 -- close to
    decisive but not the fully trivial corner (dense Min.univ avg is ~12,
    not 1), so this is kept as a genuine grid point, not just a contrast case.

    Expects root/agaricus-lepiota.data (comma-separated: class, then 22
    categorical attribute codes) as distributed in the UCI zip.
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
    split_is_train = _stratified_split(labels, train_frac, seed)

    return TabularConceptData(
        concept_labels=concept_labels,
        labels=labels,
        split_is_train=split_is_train,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
    )


def load_nursery(
    root: str | Path, train_frac: float = 0.8, seed: int = 0
) -> TabularConceptData:
    """UCI Nursery (https://archive.ics.uci.edu/dataset/76/nursery): 12960
    nursery-school applications, 8 categorical attributes one-hot encoded
    into 8 ragged groups (sizes 2-5) / 27 concept columns. The "recommend"
    class is dropped (2 of 12960 instances total -- standard practice for
    this dataset, since it is too sparse for any per-class metric to be
    meaningful), leaving 4 classes. The paper's "moderate multi-class (4) +
    moderate categorical groups (8)" point, between Car Evaluation/CelebA
    and CUB on both axes.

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
    split_is_train = _stratified_split(labels, train_frac, seed)

    return TabularConceptData(
        concept_labels=concept_labels,
        labels=labels,
        split_is_train=split_is_train,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
    )
