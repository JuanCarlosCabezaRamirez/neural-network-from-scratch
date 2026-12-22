import numpy as np
from numpy.typing import NDArray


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
        ValueError: If ``n_samples`` or ``batch_size`` is not positive.
    """
    if n_samples <= 0:
        raise ValueError(f"The number of samples must be positive, got {n_samples}.")
    if batch_size <= 0:
        raise ValueError(f"The batch size must be positive, got {batch_size}.")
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
        ValueError: If ``n_samples`` is not positive, if a fraction
            is outside the interval (0, 1), their sum is greater than or equal to 1,
            or any of the three sets is empty after rounding.
    """

    if n_samples <= 0:
        raise ValueError(
            f"The number of samples must be a positive integer, got {n_samples}."
        )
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
