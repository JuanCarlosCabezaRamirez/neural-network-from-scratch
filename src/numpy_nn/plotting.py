import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from numpy_nn.sequential import Sequential
from numpy_nn.training import History


def decision_grid(
    model: Sequential,
    x: NDArray[np.float64],
    resolution: int = 200,
    margin: float = 0.5,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """Compute the predicted classes on a two-dimensional grid.

    The grid covers the range of both input features, extended by
    ``margin`` on each side with ``resolution`` points per axis.

    Returns the horizontal coordinates, vertical coordinates and
    predicted classes as three arrays of shape (resolution, resolution).
    """

    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != 2:
        raise ValueError(
            f"x must be a 2D array with exactly two columns and at least one row, got array of shape {x.shape}."
        )
    if resolution < 2:
        raise ValueError(
            f"Resolution must be at least 2, got {resolution} as resolution."
        )
    if margin < 0:
        raise ValueError(f"Margin cannot be negative, got {margin} as margin.")

    minimums = np.min(x, axis=0)
    minimums -= margin
    maximums = np.max(x, axis=0)
    maximums += margin

    x_linspace = np.linspace(minimums[0], maximums[0], resolution)
    y_linspace = np.linspace(minimums[1], maximums[1], resolution)

    xx, yy = np.meshgrid(x_linspace, y_linspace)

    xx_flat = np.ravel(xx)
    yy_flat = np.ravel(yy)

    points = np.column_stack((xx_flat, yy_flat))

    logits = model.forward(points)
    predictions = np.argmax(logits, axis=1)
    classes = predictions.reshape(np.shape(xx))

    return xx, yy, classes


def plot_history(history: History) -> Figure:
    """Plot the evolution of the training and validation losses.

    If a metric was recorded during training, its evolution is
    shown in a second panel.
    """

    if not history.train_loss:
        raise ValueError("Training loss history cannot be empty.")

    if len(history.val_loss) != len(history.train_loss) and history.val_loss:
        raise ValueError(
            "Validation loss history must have the same length that train loss history."
        )
    if len(history.val_metric) != len(history.train_loss) and history.val_metric:
        raise ValueError(
            "Validation metric history must have the same length that train loss history."
        )
    if len(history.train_metric) != len(history.train_loss) and history.train_metric:
        raise ValueError(
            "Training metric history must have the same length that train loss history."
        )

    epochs_arr = np.arange(1, len(history.train_loss) + 1)

    has_metric = bool(history.train_metric) or bool(history.val_metric)

    figure = Figure(figsize=(10, 4), layout="constrained")

    axes = figure.subplots(1, 1 + int(has_metric), squeeze=False)[0]

    loss_ax = axes[0]

    loss_ax.plot(epochs_arr, history.train_loss, label="train")
    if history.val_loss:
        loss_ax.plot(epochs_arr, history.val_loss, label="validation")

    loss_ax.set_ylabel("loss")

    if has_metric:
        metric_ax = axes[1]

        if history.train_metric:
            metric_ax.plot(epochs_arr, history.train_metric, label="train")

        if history.val_metric:
            metric_ax.plot(epochs_arr, history.val_metric, label="validation")

        metric_ax.set_ylabel("metric")

    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    return figure


def plot_decision_boundary(
    model: Sequential,
    x: NDArray[np.float64],
    y: NDArray[np.int64],
    title: str | None = None,
    resolution: int = 200,
    margin: float = 0.5,
) -> Figure:
    """Visualize the decision regions learned by the network.

    The background represents the predicted classes, while the
    colors of the points represent their true labels.
    """

    if y.shape[0] != x.shape[0]:
        raise ValueError("x and y must have the same number of samples.")

    xx, yy, classes = decision_grid(model, x, resolution, margin)

    n_classes = int(max(classes.max(), y.max())) + 1
    colors = [f"C{k}" for k in range(n_classes)]
    levels = np.arange(n_classes + 1) - 0.5

    figure = Figure(figsize=(6, 6), layout="constrained")
    axes = figure.subplots()

    axes.contourf(xx, yy, classes, levels=levels, colors=colors, alpha=0.3)

    for k in range(n_classes):
        mask = y == k
        axes.scatter(x[mask, 0], x[mask, 1], color=colors[k], label=f"class {k}")

    axes.legend()

    if title is not None:
        axes.set_title(title)

    axes.set_aspect("equal")

    return figure
