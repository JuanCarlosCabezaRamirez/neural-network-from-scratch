import numpy as np
import pytest

from numpy_nn.metrics import confusion_matrix, majority_baseline_accuracy


def test_baseline_uses_the_training_majority():
    train_labels = np.array([0, 0, 0, 1])
    eval_labels = np.array([1, 1, 1, 0])

    result = majority_baseline_accuracy(train_labels, eval_labels)

    assert result == 0.25
    assert isinstance(result, float)


def test_baseline_tie_picks_the_smallest_label():
    train_labels = np.array([2, 1, 2, 1])

    assert majority_baseline_accuracy(train_labels, np.array([1, 1, 1, 2])) == 0.75


@pytest.mark.parametrize(
    "bad",
    [np.array([], dtype=np.int64), np.zeros((3, 1), dtype=np.int64), np.zeros(3)],
)
def test_baseline_invalid_labels_raise(bad):
    good = np.array([0, 1, 1])

    with pytest.raises(ValueError):
        majority_baseline_accuracy(bad, good)
    with pytest.raises(ValueError):
        majority_baseline_accuracy(good, bad)


def test_confusion_matrix_known_values():
    # Predictions are 0, 1, 1, 1; class 2 is never true and never predicted.
    logits = np.array([[2.0, 1, 0], [0, 2, 1], [0, 3, 1], [1, 5, 0]])
    labels = np.array([0, 0, 1, 1])

    matrix = confusion_matrix(logits, labels)

    np.testing.assert_array_equal(matrix, [[1, 1, 0], [0, 2, 0], [0, 0, 0]])
    assert matrix.dtype == np.int64


@pytest.mark.parametrize(
    "logits, labels",
    [
        (np.zeros(3), np.array([0, 1, 2])),
        (np.zeros((0, 3)), np.array([], dtype=np.int64)),
        (np.zeros((2, 3)), np.array([0])),
        (np.zeros((2, 3)), np.array([0.0, 1.0])),
        (np.zeros((2, 3)), np.array([0, 3])),
        (np.zeros((2, 3)), np.array([-1, 0])),
    ],
)
def test_confusion_matrix_invalid_inputs_raise(logits, labels):
    with pytest.raises(ValueError):
        confusion_matrix(logits, labels)


def test_baseline_uses_evaluation_size_and_original_label():
    train_labels = np.array([2, 2, 2, 1, 1])
    eval_labels = np.array([1, 2, 1])

    result = majority_baseline_accuracy(train_labels, eval_labels)

    assert result == pytest.approx(1 / 3)


def test_confusion_matrix_counts_all_classes_and_breaks_ties():
    logits = np.array([[0.0, 0, 2], [0, 2, 2], [1, 0, 0], [0, 0, 3]])
    labels = np.array([0, 2, 1, 2])

    # Predictions are 2, 1, 0, 2. Class 1 wins the tie with class 2.
    matrix = confusion_matrix(logits, labels)

    np.testing.assert_array_equal(matrix, [[0, 0, 1], [1, 0, 0], [0, 1, 1]])
