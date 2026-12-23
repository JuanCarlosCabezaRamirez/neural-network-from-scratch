import numpy as np
import pytest

from numpy_nn.data import stratified_split_indices


def make_labels():
    # 40 samples of class 0 and 60 of class 1, grouped by class on purpose.
    return np.repeat(np.array([0, 1], dtype=np.int64), [40, 60])


def split(labels, seed=0, val_fraction=0.15, test_fraction=0.15):
    rng = np.random.default_rng(seed)
    return stratified_split_indices(labels, val_fraction, test_fraction, rng)


def test_every_index_appears_exactly_once():
    parts = split(make_labels())

    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(100))
    for part in parts:
        assert part.ndim == 1
        assert part.dtype == np.int64


def test_exact_class_counts():
    labels = make_labels()
    train, val, test = split(labels)

    np.testing.assert_array_equal(np.bincount(labels[train]), [28, 42])
    np.testing.assert_array_equal(np.bincount(labels[val]), [6, 9])
    np.testing.assert_array_equal(np.bincount(labels[test]), [6, 9])


def test_uneven_class_sizes_stay_close_to_the_fractions():
    labels = np.repeat(np.arange(3), [23, 37, 51])
    _, val, test = split(labels, val_fraction=0.2, test_fraction=0.1)

    sizes = np.array([23, 37, 51])
    assert np.all(np.abs(np.bincount(labels[val], minlength=3) - 0.2 * sizes) < 1)
    assert np.all(np.abs(np.bincount(labels[test], minlength=3) - 0.1 * sizes) < 1)


def test_parts_are_shuffled():
    for part in split(make_labels()):
        assert not np.array_equal(part, np.sort(part))


def test_same_seed_same_split_and_different_seed_different_split():
    labels = make_labels()

    for first, second in zip(split(labels, seed=1), split(labels, seed=1)):
        np.testing.assert_array_equal(first, second)

    test_a = np.sort(split(labels, seed=1)[2])
    test_b = np.sort(split(labels, seed=2)[2])
    assert not np.array_equal(test_a, test_b)


def test_labels_are_not_modified():
    labels = make_labels()
    original = labels.copy()

    split(labels)

    np.testing.assert_array_equal(labels, original)


@pytest.mark.parametrize(
    "val_fraction, test_fraction",
    [(0.0, 0.2), (0.2, 0.0), (-0.1, 0.2), (0.2, 1.0), (0.5, 0.5), (np.nan, 0.2)],
)
def test_invalid_fractions_raise(val_fraction, test_fraction):
    with pytest.raises(ValueError):
        split(make_labels(), val_fraction=val_fraction, test_fraction=test_fraction)


@pytest.mark.parametrize(
    "labels",
    [
        np.array([], dtype=np.int64),
        np.zeros((10, 1), dtype=np.int64),
        np.zeros(10, dtype=np.float64),
    ],
)
def test_invalid_labels_raise(labels):
    with pytest.raises(ValueError):
        split(labels)


def test_class_too_small_for_all_parts_raises():
    labels = np.repeat(np.array([0, 1], dtype=np.int64), [50, 2])

    with pytest.raises(ValueError):
        split(labels)


def test_split_interleaved_labels_and_per_class_rounding():
    labels = np.tile([0, 1, 2], 10)
    train, val, test = split(labels, val_fraction=0.25, test_fraction=0.1)

    # Each class has 10 samples. Python rounds 2.5 to 2.
    np.testing.assert_array_equal(np.bincount(labels[train]), [7, 7, 7])
    np.testing.assert_array_equal(np.bincount(labels[val]), [2, 2, 2])
    np.testing.assert_array_equal(np.bincount(labels[test]), [1, 1, 1])
    indices = np.concatenate([train, val, test])
    np.testing.assert_array_equal(np.sort(indices), np.arange(labels.size))


def test_rounding_leaves_one_class_without_training_samples():
    labels = np.repeat([0, 1], [4, 10])

    # In class 0, validation and test each take round(4 * 0.4) = 2.
    with pytest.raises(ValueError):
        split(labels, val_fraction=0.4, test_fraction=0.4)
