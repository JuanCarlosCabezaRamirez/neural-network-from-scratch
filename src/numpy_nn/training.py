from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from numpy_nn.data import make_batches
from numpy_nn.evaluation import evaluate
from numpy_nn.losses import MSELoss, SoftmaxCrossEntropy
from numpy_nn.optimizers import SGD
from numpy_nn.sequential import Sequential


@dataclass
class History:
    """Store the evolution of the loss and metric during training
    and validation. Each non-empty list contains one value per epoch,
    chronologically ordered. Lists of not requested quantities
    remain empty.

    Attributes:
        train_loss: Mean training loss for each epoch.
        train_metric: Metric evaluated on the training dataset after
            each epoch, if a metric was provided.
        val_loss: Loss evaluated on the validation dataset after each
            epoch, if validation data was provided.
        val_metric: Metric evaluated on the validation dataset after
            each epoch, if both validation data and a metric were
            provided.
    """

    train_loss: list[float] = field(default_factory=list)
    train_metric: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_metric: list[float] = field(default_factory=list)


def train(
    model: Sequential,
    loss: MSELoss | SoftmaxCrossEntropy,
    optimizer: SGD,
    x: NDArray[np.float64],
    y: NDArray[np.float64] | NDArray[np.int64],
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
    x_val: NDArray[np.float64] | None = None,
    y_val: NDArray[np.float64] | NDArray[np.int64] | None = None,
    metric: Callable[[NDArray[np.float64], NDArray[np.int64]], float] | None = None,
) -> History:
    """Train ``model`` with mini-batch gradient descent.

    Each epoch draws a shuffle of the sample indices. For every batch
    it runs forward, loss, backward and one optimizer step, in that order.
    The dataset is never modified.

    The reported epoch loss is the sample-weighted mean (1/N) * sum_k
    b_k * L_k, so a smaller last batch would count proportionally.

    If validation data is provided, the validation loss is computed
    after each epoch.

    An optional metric can also be evaluated on
    the training and validation datasets.

    Args:
        model: Network to train. Its parameters are updated in place.
        loss: Loss whose ``forward`` returns the batch mean.
        optimizer: Applies one update per batch.
        x: Inputs of shape (N, n_features).
        y: Targets with N rows: float targets for MSELoss, integer class
            indices of shape (N,) for SoftmaxCrossEntropy.
        epochs: Number of passes over the data. Must be a positive int.
        batch_size: Samples per batch. Must be positive (checked by
            ``make_batches``).
        rng: Generator used for shuffling.
        x_val: Optional validation inputs of shape (N_val, n_features).
        y_val: Optional validation targets following the same
            conventions as ``y``, but with N_val samples.
        metric: Optional function that receives the model predictions
            and targets and returns a scalar performance measure.

    Returns:
        A History object containing the training loss. If validation datasets
        are provided, it will also contain validation losses.
        If a metric is given, the History object will have the training metric
        and, if validation datasets are provided, the validation metric.

    Raises:
        TypeError: If ``epochs`` is not an int.
        ValueError: If ``epochs`` is not positive, ``x`` is not 2D,
            ``y`` and ``x`` have different numbers of rows, or
            ``batch_size`` or the dataset size is not positive.
            Also, if only one of ``x_val`` and ``y_val`` is provided,
            ``x_val`` is not 2D or the validation inputs and targets
            have different numbers of rows.
    """

    if not isinstance(epochs, int):
        raise TypeError(f"Epochs must be an integer, got {type(epochs)}.")
    if epochs <= 0:
        raise ValueError(f"Epochs must be positive, got {epochs}.")
    if x.ndim != 2:
        raise ValueError(f"x must be a 2D array, got {x.ndim}D array.")
    if y.shape[0] != x.shape[0]:
        raise ValueError(
            f"y must have the same rows as x, got {y.shape[0]} rows from y and {x.shape[0]} from x."
        )
    if x_val is None and y_val is not None or x_val is not None and y_val is None:
        raise ValueError(
            "Validation data and validation labels must be both given or both None."
        )

    if x_val is not None and x_val.ndim != 2:
        raise ValueError("Validation data, if given, must be 2D.")

    if x_val is not None and x_val.shape[0] != y_val.shape[0]:
        raise ValueError(
            f"Expected validation data and validation labels to have the same number of rows, got {x_val.shape[0]} and {y_val.shape[0]}."
        )

    history = History()
    for _ in range(epochs):
        loss_sum = 0.0
        batches = make_batches(x.shape[0], batch_size, rng)
        for batch in batches:
            loss_sum += loss.forward(model.forward(x[batch]), y[batch]) * batch.size
            model.backward(loss.backward())
            optimizer.step(model.parameters())
        history.train_loss.append(loss_sum / x.shape[0])
        if metric is not None:
            history.train_metric.append(metric(model.forward(x), y))

        if x_val is not None:
            history.val_loss.append(evaluate(model, loss, x_val, y_val))
            if metric is not None:
                history.val_metric.append(metric(model.forward(x_val), y_val))

    return history
