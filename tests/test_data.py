"""Tests for ccbm.data's one-hot-per-group vote (no real CUB dataset needed --
these exercise the pure helper, not load_cub's file I/O)."""

import csv

import numpy as np
import pytest

from ccbm.data import (
    _derm7pt_diagnosis_class,
    _one_hot_vote_per_group,
    load_car_evaluation,
    load_derm7pt,
    load_mushroom,
    load_nursery,
    load_wbcatt,
    load_zoo,
)


def test_one_hot_vote_per_group_always_sums_to_one():
    rng = np.random.default_rng(0)
    n, k = 50, 9
    vote_share = rng.random(size=(n, k))
    groups = [np.array([0, 1, 2]), np.array([3, 4, 5, 6]), np.array([7, 8])]

    one_hot = _one_hot_vote_per_group(vote_share, groups, rng)
    for g in groups:
        assert np.all(one_hot[:, g].sum(axis=1) == 1)


def test_one_hot_vote_per_group_picks_the_true_max():
    vote_share = np.array([[0.1, 0.9, 0.2, 0.4, 0.4]])
    groups = [np.array([0, 1, 2]), np.array([3, 4])]
    rng = np.random.default_rng(0)

    one_hot = _one_hot_vote_per_group(vote_share, groups, rng)
    assert one_hot[0, 1]  # group 1: 0.9 is the clear winner
    assert not one_hot[0, 0] and not one_hot[0, 2]
    # group 2 is an exact tie (0.4 == 0.4) -- one of {3, 4} must win, not both/neither.
    assert one_hot[0, 3:5].sum() == 1


def test_one_hot_vote_per_group_ties_are_reproducible_with_same_seed():
    vote_share = np.tile([0.5, 0.5, 0.5, 0.5], (20, 1))
    groups = [np.array([0, 1, 2, 3])]

    one_hot_a = _one_hot_vote_per_group(vote_share, groups, np.random.default_rng(42))
    one_hot_b = _one_hot_vote_per_group(vote_share, groups, np.random.default_rng(42))
    np.testing.assert_array_equal(one_hot_a, one_hot_b)
    # sanity: ties really are broken (not always the same column across rows).
    winners = np.argmax(one_hot_a, axis=1)
    assert len(np.unique(winners)) > 1


def test_one_hot_vote_per_group_leaves_ungrouped_columns_untouched():
    vote_share = np.array([[0.9, 0.1, 0.7]])
    groups = [np.array([0, 1])]  # column 2 is ungrouped
    rng = np.random.default_rng(0)

    one_hot = _one_hot_vote_per_group(vote_share, groups, rng)
    assert not one_hot[0, 2]


def test_one_hot_vote_per_group_never_leaves_a_group_all_zero():
    """Even when every member has zero vote share (e.g. an attribute nobody
    ever annotated as present for a class), the group must still pick exactly
    one winner -- there is no valid "none of the above" in this ground truth
    representation (see ccbm.data module docstring for why that was rejected)."""
    vote_share = np.zeros((5, 4))
    groups = [np.array([0, 1, 2, 3])]
    rng = np.random.default_rng(0)

    one_hot = _one_hot_vote_per_group(vote_share, groups, rng)
    assert np.all(one_hot.sum(axis=1) == 1)


def test_load_zoo_shape_and_groups():
    data = load_zoo("datasets/zoo")
    assert data.concept_labels.shape == (101, 21)
    assert len(data.class_names) == 7
    # only "legs" is a genuine categorical group; the 15 booleans are ungrouped
    assert len(data.attribute_groups) == 1
    assert len(data.attribute_groups[0]) == 6
    # every legs group sums to 1 (one-hot), booleans are plain 0/1
    assert np.all(data.concept_labels[:, data.attribute_groups[0]].sum(axis=1) == 1)
    assert set(np.unique(data.concept_labels)) <= {0.0, 1.0}
    assert (data.split == 0).sum() + (data.split == 2).sum() == 101


def test_load_car_evaluation_shape_and_groups():
    data = load_car_evaluation("datasets/car_evaluation")
    assert data.concept_labels.shape == (1728, 21)
    assert data.class_names == ["unacc", "acc"]
    assert len(data.attribute_groups) == 6
    assert sorted(len(g) for g in data.attribute_groups) == [3, 3, 3, 4, 4, 4]
    for g in data.attribute_groups:
        assert np.all(data.concept_labels[:, g].sum(axis=1) == 1)
    assert set(np.unique(data.labels)) == {0, 1}


def test_load_mushroom_shape_and_groups():
    data = load_mushroom("datasets/mushroom")
    assert data.concept_labels.shape[0] == 8124
    assert data.class_names == ["e", "p"]
    assert len(data.attribute_groups) == 22
    for g in data.attribute_groups:
        assert np.all(data.concept_labels[:, g].sum(axis=1) == 1)


def test_load_nursery_shape_and_groups_drops_near_empty_class():
    data = load_nursery("datasets/nursery")
    assert data.concept_labels.shape[0] == 12958  # 12960 minus the 2 "recommend" rows
    assert "recommend" not in data.class_names
    assert len(data.class_names) == 4
    assert len(data.attribute_groups) == 8
    for g in data.attribute_groups:
        assert np.all(data.concept_labels[:, g].sum(axis=1) == 1)


def test_load_wbcatt_shape_and_groups():
    data = load_wbcatt("datasets/WBCAtt")
    assert data.concept_labels.shape == (10298, 31)
    assert data.class_names == ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
    assert len(data.attribute_groups) == 11
    for g in data.attribute_groups:
        assert np.all(data.concept_labels[:, g].sum(axis=1) == 1)
    tr, va, te = (data.split == 0).sum(), (data.split == 1).sum(), (data.split == 2).sum()
    assert (tr, va, te) == (6169, 1030, 3099)
    assert data.image_paths[0].endswith(".jpg")


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("melanoma", "MEL"),
        ("Superficial spreading melanoma", "MEL"),
        ("melanosis", "MISC"),  # must NOT false-match "melanoma"
        ("clark nevus", "NEV"),
        ("reed or spitz nevus", "NEV"),
        ("basal cell carcinoma", "BCC"),
        ("seborrheic keratosis", "SK"),
        ("dermatofibroma", "MISC"),
        ("vascular lesion", "MISC"),
    ],
)
def test_derm7pt_diagnosis_class(raw, expected):
    assert _derm7pt_diagnosis_class(raw) == expected


def _write_derm7pt_fixture(root):
    """A tiny synthetic derm7pt release (real data needs manual registration
    -- see load_derm7pt's docstring), covering one case per diagnosis bucket
    and a non-contiguous train/valid/test index assignment."""
    meta_dir = root / "meta"
    meta_dir.mkdir(parents=True)
    rows = [
        {"diagnosis": "melanoma", "pigment_network": "typical", "blue_whitish_veil": "absent",
         "vascular_structures": "absent", "pigmentation": "diffuse regular", "streaks": "regular",
         "dots_and_globules": "absent", "regression_structures": "absent", "derm": "a/1d.jpg"},
        {"diagnosis": "clark nevus", "pigment_network": "atypical", "blue_whitish_veil": "present",
         "vascular_structures": "comma", "pigmentation": "absent", "streaks": "absent",
         "dots_and_globules": "irregular", "regression_structures": "blue areas", "derm": "b/2d.jpg"},
        {"diagnosis": "basal cell carcinoma", "pigment_network": "absent", "blue_whitish_veil": "absent",
         "vascular_structures": "arborizing", "pigmentation": "absent", "streaks": "absent",
         "dots_and_globules": "absent", "regression_structures": "absent", "derm": "c/3d.jpg"},
        {"diagnosis": "seborrheic keratosis", "pigment_network": "absent", "blue_whitish_veil": "absent",
         "vascular_structures": "absent", "pigmentation": "absent", "streaks": "absent",
         "dots_and_globules": "absent", "regression_structures": "absent", "derm": "d/4d.jpg"},
        {"diagnosis": "melanosis", "pigment_network": "absent", "blue_whitish_veil": "absent",
         "vascular_structures": "absent", "pigmentation": "absent", "streaks": "absent",
         "dots_and_globules": "absent", "regression_structures": "absent", "derm": "e/5d.jpg"},
    ]
    with open(meta_dir / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name, idx in (("train", [0, 1]), ("valid", [2]), ("test", [3, 4])):
        with open(meta_dir / f"{name}_indexes.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["indexes"])
            w.writeheader()
            w.writerows({"indexes": i} for i in idx)


def test_load_derm7pt_shape_groups_and_split(tmp_path):
    _write_derm7pt_fixture(tmp_path)
    data = load_derm7pt(tmp_path)

    assert data.concept_labels.shape[0] == 5
    assert len(data.attribute_groups) == 7
    for g in data.attribute_groups:
        assert np.all(data.concept_labels[:, g].sum(axis=1) == 1)

    assert data.class_names == ["BCC", "NEV", "MEL", "MISC", "SK"]
    assert [data.class_names[y] for y in data.labels] == ["MEL", "NEV", "BCC", "SK", "MISC"]

    np.testing.assert_array_equal(data.split, [0, 0, 1, 2, 2])
    assert data.image_paths[0].endswith("a/1d.jpg")
