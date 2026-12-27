from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from numpy_nn._validate import validate_integer
from numpy_nn.data import make_batches
from numpy_nn.evaluation import evaluate
from numpy_nn.losses import MSELoss, SoftmaxCrossEntropy
from numpy_nn.optimizers import SGD, AdamW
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
    optimizer: SGD | AdamW,
    x: NDArray[np.float64],
    y: NDArray[np.float64] | NDArray[np.int64],
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
    x_val: NDArray[np.float64] | None = None,
    y_val: NDArray[np.float64] | NDArray[np.int64] | None = None,
    metric: Callable[[NDArray[np.float64], NDArray[np.int64]], float] | None = None,
    l2: float = 0.0,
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

    If L2 regularization is enabled (l2 is greater than zero), the derivative of
    the regularization penalty is added to each weight gradient after backpropagation
    and before the optimizer step, so the regularization contribution is included
    in the weight gradients used by the optimizer. Thus, the regularization term is
    included in the computation of the optimizer's velocity or moments. This is known as
    coupled L2 regularization.

    L2 regularization and AdamW's decoupled weight decay are independent. Therefore,
    enabling both applies both regularization mechanisms.

    Training and validation losses stored in History exclude the regularization penalty.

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
        l2: L2 regularization coefficient. It is initialized to zero by default.

    Returns:
        A History object containing the training loss. If validation datasets
        are provided, it will also contain validation losses.
        If a metric is given, the History object will have the training metric
        and, if validation datasets are provided, the validation metric.

    Raises:
        TypeError: If ``epochs`` is not an integer or a NumPy integer.
        ValueError: If ``epochs`` is not positive, ``x`` is not 2D,
            ``y`` and ``x`` have different numbers of rows, or
            ``batch_size`` or the dataset size is not positive.
            Also, if only one of ``x_val`` and ``y_val`` is provided,
            ``x_val`` is not 2D or the validation inputs and targets
            have different numbers of rows. Also, if ``l2`` is negative
            or not finite, or if loss is an instance of MSELoss and y
            contains non-finite values.
    """
    validate_integer("Epochs", epochs, minimum=1)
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

    if not l2 >= 0 or not np.isfinite(l2):
        raise ValueError(f"Expected l2 to be a non-negative finite number, got {l2}.")

    if isinstance(loss, MSELoss) and not np.all(np.isfinite(y)):
        raise ValueError(
            "Training targets must contain only finite values when using MSELoss."
        )

    history = History()
    for _ in range(epochs):
        loss_sum = 0.0
        batches = make_batches(x.shape[0], batch_size, rng)
        for batch in batches:
            loss_sum += loss.forward(model.forward(x[batch]), y[batch]) * batch.size
            model.backward(loss.backward())
            parameters = model.parameters()
            if l2:
                parameters = _apply_l2(parameters, l2)
            optimizer.step(parameters)
        history.train_loss.append(loss_sum / x.shape[0])

        if metric is not None:
            history.train_metric.append(metric(model.forward(x), y))

        if x_val is not None:
            history.val_loss.append(evaluate(model, loss, x_val, y_val))
            if metric is not None:
                history.val_metric.append(metric(model.forward(x_val), y_val))

    return history


def _apply_l2(
    parameters: list[tuple[NDArray[np.float64], NDArray[np.float64] | None]], l2: float
) -> list[tuple[NDArray[np.float64], NDArray[np.float64] | None]]:
    """Add the contribution of L2 regularization to weight gradients.

    For a weight matrix W, the contribution of its L2 regularization penalty
    to the training objective is:

        L2(W) = (l2 / 2) * sum(W**2)

    Its derivative with respect to W is:

        dL2/dW = l2 * W

    This term is added to the gradient obtained during backpropagation (coupled weight decay).
    Parameters with more than one dimension are regularized, whereas biases conserve their original
    gradients. If a gradient is None, the corresponding pair remains unchanged. The optimizer will
    raise a RuntimeError if this pair is passed to it.

    Parameters themselves remain untouched.

    Args:
        parameters: (parameter, gradient) pairs.
        l2: L2 regularization coefficient.

    Returns:
        A list of pairs containing the original parameters and the corresponding
        regularized gradients, when the parameter is a weight and the gradient is
        not None.
    """
    l2_parameters = []
    for parameter, grad in parameters:
        if grad is not None and parameter.ndim > 1:
            grad = grad + l2 * parameter

        l2_parameters.append((parameter, grad))

    return l2_parameters
