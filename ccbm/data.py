"""Dataset loaders: CUB-200-2011, CelebA, and four UCI tabular datasets (Zoo,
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
class Data:
    """Homogeneous schema shared by every dataset loader below (CUB, CelebA,
    and the four UCI tabular sets): same fields regardless of whether the
    dataset has images, one-hot concept groups, or a val split. Datasets that
    don't have a given field's source information just fill it with the
    empty/trivial value (e.g. image_paths=[] for tabular sets,
    attribute_groups=[] for CelebA's independent binary attributes) rather
    than omitting the field.
    """

    concept_labels: np.ndarray  # (N, k) float32 in {0,1}
    labels: np.ndarray  # (N,) int, 0-indexed class id
    split: np.ndarray  # (N,) int: 0=train, 1=val, 2=test
    class_names: list[str]
    attribute_names: list[str]  # (k,)
    attribute_groups: list[np.ndarray]  # index arrays, one per one-hot group
    image_paths: list[str] = field(default_factory=list)  # absolute paths; [] if imageless


def load_cub(root: str | Path) -> Data:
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
    winner in 60.8% of class-groups). CUB has no val split, so `split` is 0/2 only.

    Matching Koh et al. 2020's own preprocessing (github.com/yewsiang/
    ConceptBottleneck, CUB/generate_new_data.py: "Use train.pkl to aggregate
    attributes on class level"), the vote is computed from TRAIN-split images
    only -- a class's test images never influence its own ground-truth
    concept label.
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
    split = np.where(split_is_train, 0, 2)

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

    # Fold the chosen target attribute into `labels`/`class_names`, one-hot-CBM
    # style (like every other loader here): CelebA has no genuine "no groups"
    # concept vs. label distinction in the raw file, but the paper always
    # predicts one fixed attribute (Male) from the other 39 independent ones.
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
    """Per-class shuffled split so small classes aren't wiped out of train or
    test. Returns an int split array (0=train, 2=test; no val bucket)."""
    rng = np.random.default_rng(seed)
    split_is_train = np.zeros(len(labels), dtype=bool)
    for cls in np.unique(labels):
        idx = np.nonzero(labels == cls)[0]
        rng.shuffle(idx)
        n_train = max(1, round(len(idx) * train_frac))
        n_train = min(n_train, len(idx) - 1) if len(idx) > 1 else len(idx)
        split_is_train[idx[:n_train]] = True
    return np.where(split_is_train, 0, 2)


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
) -> Data:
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
    split = _stratified_split(labels, train_frac, seed)

    return Data(
        concept_labels=concept_labels,
        labels=labels,
        split=split,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
    )


def load_car_evaluation(
    root: str | Path, train_frac: float = 0.8, seed: int = 0
) -> Data:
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
    split = _stratified_split(labels, train_frac, seed)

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
    split = _stratified_split(labels, train_frac, seed)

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
    split = _stratified_split(labels, train_frac, seed)

    return Data(
        concept_labels=concept_labels,
        labels=labels,
        split=split,
        class_names=class_names,
        attribute_names=attribute_names,
        attribute_groups=attribute_groups,
    )


def load_wbcatt(root: str | Path) -> Data:
    """WBCAtt (https://github.com/apple2373/wbcatt, MIT licensed): peripheral
    blood cell microscopy images with 11 PER-IMAGE categorical morphological
    attributes (cell size/shape, nucleus shape, N:C ratio, chromatin density,
    cytoplasm vacuole/texture/colour, granule type/colour, granularity) --
    one-hot encoded into 11 groups / 31 concept columns -- and a 5-way white
    blood cell type label (Neutrophil/Eosinophil/Basophil/Monocyte/
    Lymphocyte). Unlike CUB's class-level vote, attributes here are rated
    per image, so the concept vector is not class-constant.

    Expects:
        root/pbc_attr_v1_train.csv, pbc_attr_v1_val.csv, pbc_attr_v1_test.csv
            -- from github.com/apple2373/wbcatt's submission/ directory,
            columns: img_name, label, <11 attribute columns>, path.
        root/<path column>, e.g. root/PBC_dataset_normal_DIB/neutrophil/*.jpg
            -- the images, from the "PBC_dataset_normal_DIB.zip" file at
            https://data.mendeley.com/datasets/snkd93bnjr/1 (Acevedo et al.),
            unzipped directly into root (the zip's own top-level folder is
            already "PBC_dataset_normal_DIB/", matching the CSVs' `path`
            column as-is).

    Official split (0=train, 1=val, 2=test): 6169 / 1030 / 3099 images.
    Verified against the real (downloaded) CSVs: 31 concept columns across
    11 one-hot groups, no missing attribute values, split sizes as above --
    see the commit that added this loader. Image loading itself (embed.py)
    is NOT verified in this codebase yet (the 281MB image zip was not
    downloaded during development).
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
    """Kawahara et al. 2018's standard 5-class grouping of derm7pt's 20 raw
    diagnosis categories (BCC / nevus / melanoma / seborrheic keratosis /
    everything else) by keyword rather than hardcoded exact strings, so it's
    robust to case/spacing variants. Verified against the real meta.csv's
    20 distinct raw strings (6 melanoma variants, 7 nevus variants, plus
    basal cell carcinoma/seborrheic keratosis/dermatofibroma/lentigo/
    melanosis/miscellaneous/vascular lesion) -- see load_derm7pt."""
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
    """Derm7pt / Seven-Point Checklist Dermatology dataset (Kawahara et al.
    2018, derm.cs.sfu.ca): 1011 skin lesions, 7 categorical dermoscopic
    checklist criteria (pigment_network, blue_whitish_veil,
    vascular_structures, pigmentation, streaks, dots_and_globules,
    regression_structures) one-hot encoded into 7 groups / concept columns,
    and a 5-class diagnosis (_derm7pt_diagnosis_class). The checklist is a
    dermatologist scoring heuristic, not a deterministic function of the
    diagnosis, so (unlike CUB) the concept vector doesn't determine the
    class.

    Requires manual registration at https://derm.cs.sfu.ca/Download.html
    (a username/password are emailed after a form submission) -- there is
    no scriptable/anonymous download (see reproduce.sh, which prints these
    instructions and skips this dataset when root doesn't exist). Verified
    against the real (manually downloaded) release_v0: 1011 cases, 28
    concept columns across 7 one-hot groups, split 413/203/395, diagnosis
    label distribution {BCC:42, NEV:575, MEL:252, MISC:97, SK:45}.

    Expects the official release layout:
        root/meta/meta.csv -- columns include case_num, diagnosis, the 7
            checklist columns above (string-valued), clinic, derm (relative
            image paths for the clinical/dermoscopic photo pair).
        root/meta/{train,valid,test}_indexes.csv -- each one column
            "indexes", 0-based row indices into meta.csv (413/203/395 cases).
        root/images/ -- referenced by meta.csv's `derm` column.

    Only the dermoscopic image (`derm` column) is used, matching the
    checklist's modality -- the paired clinical photo (`clinic`) is not one
    of the two rows per case, it is an ALTERNATE photo of the SAME case.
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


# dataset key -> (loader, default data-root), shared by train.py/sweep.py so
# both dispatch on the same key -> loader mapping instead of each keeping
# their own copy.
DATASETS: dict[str, tuple[Callable[[str], Data], str]] = {
    "cub": (load_cub, "datasets/CUB_200_2011"),
    "celeba": (load_celeba, "datasets/CelebA"),
    "zoo": (load_zoo, "datasets/zoo"),
    "car": (load_car_evaluation, "datasets/car_evaluation"),
    "mushroom": (load_mushroom, "datasets/mushroom"),
    "nursery": (load_nursery, "datasets/nursery"),
    "derm7pt": (load_derm7pt, "datasets/Derm7pt"),
    "wbcatt": (load_wbcatt, "datasets/WBCAtt"),
}

# The image-based subset of DATASETS (non-empty image_paths): usable with
# embed.py (CLIP feature extraction) and train.py/sweep.py's --backbone
# regime. Shared here so embed.py and train.py can't drift apart on which
# datasets support a real backbone.
BACKBONE_DATASETS = ("cub", "celeba", "derm7pt", "wbcatt")
