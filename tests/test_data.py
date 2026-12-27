import numpy as np
import pytest
from numpy.testing import assert_array_equal

from numpy_nn.data import make_batches, split_indices

CASES = [(10, 3), (10, 5), (10, 10), (10, 1), (7, 20), (1, 1), (20, 4)]
NON_INTEGER_COUNTS = [
    10.0,
    2.5,
    np.float64(3.0),
    "10",
    None,
    True,
    False,
    np.bool_(True),
    np.bool_(False),
    np.timedelta64(1, "D"),
]


@pytest.mark.parametrize(("n", "b"), CASES)
def test_every_sample_appears_exactly_once(n, b):
    batches = make_batches(n, b, np.random.default_rng(0))
    all_indices = np.concatenate(batches)
    np.testing.assert_array_equal(np.sort(all_indices), np.arange(n))


@pytest.mark.parametrize(("n", "b"), CASES)
def test_batch_sizes(n, b):
    batches = make_batches(n, b, np.random.default_rng(0))
    expected = [b] * (n // b) + ([n % b] if n % b else [])
    if b > n:
        expected = [n]
    assert [len(batch) for batch in batches] == expected


def test_int8_batch_size_does_not_overflow():
    batches = make_batches(120, np.int8(50), np.random.default_rng(0))
    assert [len(batch) for batch in batches] == [50, 50, 20]
    assert_array_equal(np.sort(np.concatenate(batches)), np.arange(120))


@pytest.mark.parametrize("dtype", [np.int8, np.int64, np.uint8, np.uint64])
def test_numpy_integer_arguments_give_same_batches(dtype):
    expected = make_batches(20, 6, np.random.default_rng(42))
    actual = make_batches(dtype(20), dtype(6), np.random.default_rng(42))
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert_array_equal(a, b)


def test_indices_are_integers():
    batches = make_batches(10, 3, np.random.default_rng(0))
    assert all(np.issubdtype(batch.dtype, np.integer) for batch in batches)


def test_indices_are_shuffled():
    batches = make_batches(20, 5, np.random.default_rng(0))
    assert not np.array_equal(np.concatenate(batches), np.arange(20))


def test_same_seed_same_batches():
    first = make_batches(20, 6, np.random.default_rng(42))
    second = make_batches(20, 6, np.random.default_rng(42))
    assert len(first) == len(second)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


def test_different_seed_different_order():
    first = np.concatenate(make_batches(20, 6, np.random.default_rng(0)))
    second = np.concatenate(make_batches(20, 6, np.random.default_rng(1)))
    assert not np.array_equal(first, second)


def test_order_changes_between_epochs():
    rng = np.random.default_rng(0)
    epoch_1 = np.concatenate(make_batches(20, 6, rng))
    epoch_2 = np.concatenate(make_batches(20, 6, rng))
    assert not np.array_equal(epoch_1, epoch_2)


@pytest.mark.parametrize(("n", "b"), [(0, 3), (-5, 3), (10, 0), (10, -1)])
def test_invalid_arguments_raise(n, b):
    with pytest.raises(ValueError):
        make_batches(n, b, np.random.default_rng(0))


@pytest.mark.parametrize("value", NON_INTEGER_COUNTS)
def test_batches_reject_non_integer_arguments(value):
    rng = np.random.default_rng(0)
    with pytest.raises(TypeError, match="must be an integer"):
        make_batches(value, 3, rng)
    with pytest.raises(TypeError, match="must be an integer"):
        make_batches(10, value, rng)


@pytest.mark.parametrize(
    "n, b, error",
    [
        (0, 3, ValueError),
        (10, -1, ValueError),
        (10.0, 3, TypeError),
        (10, True, TypeError),
    ],
)
def test_invalid_batch_arguments_leave_rng_unchanged(n, b, error):
    rng = np.random.default_rng(42)
    before = rng.bit_generator.state
    with pytest.raises(error):
        make_batches(n, b, rng)
    assert rng.bit_generator.state == before


@pytest.mark.parametrize("value", NON_INTEGER_COUNTS)
def test_split_rejects_non_integer_sample_counts(value):
    rng = np.random.default_rng(42)
    before = rng.bit_generator.state
    with pytest.raises(TypeError, match="must be an integer"):
        split_indices(value, 0.2, 0.1, rng)
    assert rng.bit_generator.state == before


@pytest.mark.parametrize("dtype", [np.int8, np.int64, np.uint8, np.uint64])
def test_numpy_integer_sample_count_gives_same_split(dtype):
    expected = split_indices(103, 0.2, 0.1, np.random.default_rng(42))
    actual = split_indices(dtype(103), 0.2, 0.1, np.random.default_rng(42))
    for a, b in zip(actual, expected):
        assert_array_equal(a, b)


def test_split_is_a_partition():
    train, val, test = split_indices(100, 0.2, 0.1, np.random.default_rng(0))
    everything = np.concatenate([train, val, test])
    assert_array_equal(np.sort(everything), np.arange(100))


def test_split_sizes():
    train, val, test = split_indices(103, 0.2, 0.2, np.random.default_rng(0))
    assert (train.size, val.size, test.size) == (61, 21, 21)


def test_split_sizes_with_rounding():
    # 10 * 0.2 = 2, 10 * 0.3 = 3, so the train set gets the remaining 5
    train, val, test = split_indices(10, 0.2, 0.3, np.random.default_rng(0))
    assert (train.size, val.size, test.size) == (5, 2, 3)


def test_split_returns_integer_indices():
    for part in split_indices(100, 0.2, 0.1, np.random.default_rng(0)):
        assert np.issubdtype(part.dtype, np.integer)


def test_split_is_shuffled():
    train, _, _ = split_indices(100, 0.2, 0.1, np.random.default_rng(0))
    assert not np.array_equal(train, np.sort(train))


def test_split_same_seed_same_result():
    a = split_indices(100, 0.2, 0.1, np.random.default_rng(7))
    b = split_indices(100, 0.2, 0.1, np.random.default_rng(7))
    for part_a, part_b in zip(a, b):
        assert_array_equal(part_a, part_b)


def test_split_different_seed_different_result():
    a = split_indices(100, 0.2, 0.1, np.random.default_rng(7))
    b = split_indices(100, 0.2, 0.1, np.random.default_rng(8))
    assert not np.array_equal(a[0], b[0])


@pytest.mark.parametrize(
    "n_samples, val_fraction, test_fraction",
    [
        (0, 0.2, 0.1),  # no samples
        (100, 0.0, 0.1),  # empty validation set
        (100, 0.2, 0.0),  # empty test set
        (100, -0.1, 0.1),  # negative fraction
        (100, 1.0, 0.1),  # fraction not below 1
        (100, 0.5, 0.5),  # no samples left for training
        (100, 0.6, 0.5),  # sum above 1
        (5, 0.01, 0.2),  # val set rounds down to 0 samples
    ],
)
def test_split_invalid_arguments_raise(n_samples, val_fraction, test_fraction):
    with pytest.raises(ValueError):
        split_indices(n_samples, val_fraction, test_fraction, np.random.default_rng(0))
