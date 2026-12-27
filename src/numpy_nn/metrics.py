import numpy as np
from numpy.typing import NDArray

from numpy_nn._types import FloatArray


def accuracy(logits: FloatArray, labels: NDArray[np.int64]) -> float:
    """Fraction of samples whose highest-scoring class equals the label.

    The prediction is the argmax of each row of logits. Softmax is not needed,
    as it does not change which entry is largest. If there is a tie, the prediction
    will be the first maximal class because it is NumPy's argmax behavior.

    Args:
        logits: Raw scores of shape (N, C).
        labels: Integer class indices of shape (N,).

    Returns:
        Accuracy in [0, 1] as a Python float.

    Raises:
        ValueError: If logits are not a non-empty 2D array, if labels do
            not have shape (N,), if labels are not of integer dtype or if
            any label is outside [0,C), where C is the number of columns of
            the logits matrix.
    """
    if logits.size == 0 or logits.ndim != 2:
        raise ValueError(
            f"Logits must be a non-empty 2D array, got shape {logits.shape}."
        )
    if labels.shape != (logits.shape[0],):
        raise ValueError(
            f"Labels must be an array of shape ({logits.shape[0]},), got shape {labels.shape}."
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"Labels can only contain integers, got that labels has type: {labels.dtype}."
        )
    if np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError(f"Labels must be between 0 and {logits.shape[1] - 1}.")
    pred = np.argmax(logits, axis=1)

    return float((pred == labels).mean())


def majority_baseline_accuracy(
    train_labels: NDArray[np.int64], eval_labels: NDArray[np.int64]
) -> float:
    """Compute the accuracy of a classifier that always predicts the most
    frequent class in the training dataset.
    If there is a tie in the most frequent class, the smallest class label will
    be selected.

    This metric can be used to put into perspective the accuracy of the model.

    Args:
        train_labels: Integer training labels of shape (N_train,).
        eval_labels: Integer labels of the dataset used to evaluate the
            baseline of shape (N_eval,).

    Returns:
        The fraction of evaluation samples that belong to the training majority
        class, as a Python float in [0,1].

    Raises:
        ValueError: If one of the arrays is empty, is not an integer array or
            is not 1D."""
    if (
        train_labels.ndim != 1
        or not train_labels.size
        or not np.issubdtype(train_labels.dtype, np.integer)
    ):
        raise ValueError("Training labels must be a non-empty integer 1D array.")
    if (
        eval_labels.ndim != 1
        or not eval_labels.size
        or not np.issubdtype(eval_labels.dtype, np.integer)
    ):
        raise ValueError("Evaluation labels must be a non-empty integer 1D array.")

    classes, counts = np.unique(train_labels, return_counts=True)
    most_frequent = int(classes[np.argmax(counts)])
    eval_mask = eval_labels == most_frequent

    return np.count_nonzero(eval_mask) / eval_mask.size


def confusion_matrix(
    logits: FloatArray, labels: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Count the predictions of each class for every true class.

    Every entry matrix[i,j] contains the number of samples whose true
    label is i and whose predicted label is j. The predicted class is the
    index of the largest logit of the row.

    The diagonal of the matrix contains the correct predictions. The
    remaining entries represent classification errors.

    Args:
        logits: Model's output after processing the data, of shape (N, C).
        labels: Integer class indices of shape (N,)

    Returns:
        An int64 array of shape (C,C) with true classes as rows and
        predicted classes as columns.

    Raises:
        ValueError: If logits is not a non-empty 2D array, labels is not an integer
            array of shape (N,) or any label is not in [0, C-1].
    """
    if not logits.size or logits.ndim != 2:
        raise ValueError(
            f"Expected logits to be a non-empty 2D array, got an array of shape {logits.shape} and {logits.size} size."
        )
    if not np.issubdtype(labels.dtype, np.integer) or labels.shape != (
        logits.shape[0],
    ):
        raise ValueError(
            f"Expected labels to be an integer array of shape ({logits.shape[0]},), got an array of shape {labels.shape} with dtype {labels.dtype}."
        )

    n_classes = logits.shape[1]
    if np.any(labels < 0) or np.any(labels >= n_classes):
        raise ValueError(f"Labels must be in [0, {n_classes - 1}].")

    predictions = np.argmax(logits, axis=1)
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for i, j in zip(labels, predictions):
        matrix[i, j] += 1

    return matrix
