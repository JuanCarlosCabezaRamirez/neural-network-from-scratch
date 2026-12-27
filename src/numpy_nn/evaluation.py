import numpy as np
from numpy.typing import NDArray

from numpy_nn._types import FloatArray
from numpy_nn.losses import MSELoss, SoftmaxCrossEntropy
from numpy_nn.sequential import Sequential


def evaluate(
    model: Sequential,
    loss: MSELoss | SoftmaxCrossEntropy,
    x: FloatArray,
    y: FloatArray | NDArray[np.int64],
) -> float:
    """Compute the loss of a model on a given dataset.

    The dataset is passed through the model to obtain
    predictions. These predictions are passed alongside
    the real targets to a given loss function.

    Args:
        model: Network whose predictions are evaluated.
        loss: Loss function used to compare predictions and targets.
        x: Inputs of shape (N, n_features).
        y: Targets with the same shape as the predictions for MSELoss,
            or integer class indices of shape (N,) for
            SoftmaxCrossEntropy.

    Returns:
        Mean loss on the dataset as a Python float.
    """

    return loss.forward(model.forward(x), y)
