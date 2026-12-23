import numpy as np
from numpy.typing import NDArray


class Standardizer:
    """Standardize each feature using training statistics.

    In order to reduce the effect of differences in feature scales on the
    neural network, Standardizer transforms each feature according to the following
    formula:

        z = (x-mean) / scale, where x is the unstandardized feature, and the mean and
                              scale are computed independently for each whole feature.

    The Standardizer should be fitted only with the training dataset. Validation and
    test samples are transformed using these statistics in order to avoid data leakage.

    Attributes:
        mean: Mean of each training feature, of shape (n_features,).
        scale: Population standard deviation of each training feature. Constant features
            are assigned a scale of 1, to avoid division by zero.

        Both attributes are None, until ``fit`` is called.
    """

    def __init__(self) -> None:
        """Initialize the standardizer with None as mean and scale."""
        self.mean: NDArray[np.float64] | None = None
        self.scale: NDArray[np.float64] | None = None

    def fit(self, x: NDArray[np.float64]) -> "Standardizer":
        """Compute and store the mean and the scale of each feature.

        Constant features are assigned a scale of 1 to avoid division by zero.

        Calling ``fit`` again replaces the previously stored statistics.

        Args:
            x: Training inputs of shape (N, n_features), converted to a float64 array.

        Returns:
            The Standardizer with the mean and scale corresponding to x.

        Raises:
            ValueError: If x is not a non-empty 2D array."""
        x = np.asarray(x, dtype=np.float64)
        if not x.size or x.ndim != 2:
            raise ValueError(
                f"Expected a non-empty 2D array, got an array with {x.shape} shape and {x.size} elements."
            )

        mean = np.mean(x, axis=0)
        std = np.std(x, axis=0)

        condition = np.ptp(x, axis=0) == 0
        scale = np.where(condition, 1, std)

        self.mean = mean
        self.scale = scale

        return self

    def transform(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Standardize the inputs using the statistics stored by ``fit``.

        The corresponding mean is subtracted from each feature and the result is divided
        by its corresponding scale.

        The input array must have the same number of features, in the same order, as the
        training dataset. The mean and scale of the Standardizer remain the same, as does
        the input array.

        Args:
            x: Inputs of shape (N, n_features), converted to a float64 array.

        Returns:
            Standardized inputs with the same shape as x.

        Raises:
            RuntimeError: If ``fit`` has not been called.
            ValueError: If x is not a 2D array with the same number of features
                as the dataset used for fitting."""

        if self.mean is None or self.scale is None:
            raise RuntimeError("``fit`` must be called before ``transform``.")

        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.scale.size:
            raise ValueError(
                f"Expected a 2D array with {self.scale.size} columns, got an array with {x.shape} as shape."
            )

        return (x - self.mean) / self.scale
