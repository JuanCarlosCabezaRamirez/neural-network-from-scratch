import numpy as np
from numpy.typing import NDArray

from numpy_nn._validate import validate_integer


def make_batches(
    n_samples: int, batch_size: int, rng: np.random.Generator
) -> list[NDArray[np.int64]]:
    """Creates a partition of the sample indices, so the mini-batches
    are disjoint and cover all the dataset, which forms an epoch.

    The samples are splitted into batches of the same size, although the
    last batch can be smaller when ``batch_size`` does not divide ``n_samples``.

    The bigger the batches are, the more expensive is running the model steps,
    but with less noisy too. On the other hand, small batches make the steps more
    noisy, but it is less expensive.

    Args:
        n_samples: Number of samples N in the dataset. Must be positive.
        batch_size: Maximum number of indices per batch. Must be positive.
            If it exceeds ``n_samples``, a single batch is returned.
        rng: Generator that draws the permutation. Reusing the same
            generator across epochs gives a different order each epoch.

    Returns:
        List of integer arrays of shape (b_k,), with b_k = batch_size,
        except possibly the last one.

    Raises:
        TypeError: If ``n_samples`` or ``batch_size`` is not an integer or a NumPy integer; booleans
            and NumPy timedelta64 are rejected.
        ValueError: If ``n_samples`` or ``batch_size`` is not positive.
    """
    validate_integer("The number of samples", n_samples, minimum=1)
    validate_integer("The batch size", batch_size, minimum=1)

    n_samples = int(n_samples)
    batch_size = int(batch_size)

    perm = rng.permutation(n_samples)
    return [perm[i : i + batch_size] for i in range(0, n_samples, batch_size)]


def split_indices(
    n_samples: int, val_fraction: float, test_fraction: float, rng: np.random.Generator
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Split the sample indices into training, validation and test sets.
    Like ``make_batches``, this function partitions a random permutation
    of the sample indices.

    The numbers of validation and test samples are computed by rounding the
    result of multiplying their respective fractions by the number of samples.
    The remaining indices of samples are assigned to the training set.

    Args:
        n_samples: Total number of samples N. Must be positive.
        val_fraction: Fraction of samples that are assigned to validation.
        test_fraction: Fraction of samples that are assigned to testing.
        rng: Generator used to permute the sample indices.

    Returns:
        Three integer arrays containing the training, validation and
        test indices in that order, with shapes (n_train,), (n_val,)
        and (n_test,), respectively.

    Raises:
        TypeError: If ``n_samples`` is not an integer or a NumPy integer; booleans
            and NumPy timedelta64 are rejected.
        ValueError: If ``n_samples`` is not positive, if a fraction
            is outside the interval (0, 1), their sum is greater than or equal to 1,
            or any of the three sets is empty after rounding.
    """

    validate_integer("The number of samples", n_samples, minimum=1)
    n_samples = int(n_samples)

    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("Fractions must be a real number in (0,1)")
    if val_fraction + test_fraction >= 1:
        raise ValueError(
            f"Fractions should add less than 1, got {val_fraction + test_fraction} as its sum."
        )

    n_val = round(n_samples * val_fraction)
    n_test = round(n_samples * test_fraction)
    train_start = n_val + n_test

    if n_val <= 0 or n_test <= 0 or train_start >= n_samples:
        raise ValueError("All three sets must contain at least one sample.")

    perm = rng.permutation(n_samples)
    return perm[train_start:], perm[:n_val], perm[n_val:train_start]


def stratified_split_indices(
    labels: NDArray[np.int64],
    val_fraction: float,
    test_fraction: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Split the sample indices into training, validation and test sets.
    Unlike ``split_indices``, this function approximately preserves the original
    class proportions in every set.

    The numbers of validation and test samples are computed independently for each class
    by rounding the result of multiplying their respective fractions by the number of samples.
    The remaining samples of each class are assigned to training.

    Args:
        labels: Integer class labels of shape (N, ).
        val_fraction: Fraction of samples that are assigned to validation.
        test_fraction: Fraction of samples that are assigned to testing.
        rng: Generator used to permute the sample indices.

    Returns:
        Three integer arrays containing the training, validation and
        test indices in that order, with shapes (n_train,), (n_val,)
        and (n_test,), respectively.

    Raises:
        ValueError: If ``labels`` is not a non-empty integer 1D array, if a fraction
            is outside the interval (0, 1), their sum is greater than or equal to 1,
            or if any individual class lacks one of the three subsets after rounding.
    """
    if (
        labels.ndim != 1
        or not labels.size
        or not np.issubdtype(labels.dtype, np.integer)
    ):
        raise ValueError("Labels must be a non-empty 1D array of integers.")

    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("Fractions must be a real number in (0,1)")
    if val_fraction + test_fraction >= 1:
        raise ValueError(
            f"Fractions should add less than 1, got {val_fraction + test_fraction} as its sum."
        )

    train_parts = []
    val_parts = []
    test_parts = []

    for class_label in np.unique(labels):
        class_indices = np.flatnonzero(class_label == labels)

        class_train, class_val, class_test = split_indices(
            class_indices.size, val_fraction, test_fraction, rng
        )

        train_parts.append(class_indices[class_train])
        val_parts.append(class_indices[class_val])
        test_parts.append(class_indices[class_test])

    train = np.concatenate(train_parts)
    train = rng.permutation(train)

    val = np.concatenate(val_parts)
    val = rng.permutation(val)

    test = np.concatenate(test_parts)
    test = rng.permutation(test)

    return train, val, test
