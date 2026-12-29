import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from numpy_nn._types import FloatArray, IntegerArray
from numpy_nn.sequential import Sequential
from numpy_nn.training import History


def decision_grid(
    model: Sequential,
    x: FloatArray,
    resolution: int = 200,
    margin: float = 0.5,
) -> tuple[FloatArray, FloatArray, IntegerArray]:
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


def plot_history(
    history: History,
    title: str | None = None,
    loss_label: str = "Loss",
    metric_label: str = "Metric",
) -> Figure:
    """Plot the evolution of the training and validation losses.

    If a metric was recorded during training, its evolution is
    shown in a second panel.

    The optional title applies to the entire figure. The loss label and metric label
    specify the vertical axis labels.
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

    figsize = (10, 4) if has_metric else (6, 4)
    figure = Figure(figsize=figsize, layout="constrained")

    axes = figure.subplots(1, 1 + int(has_metric), squeeze=False, sharex=True)[0]
    if title:
        figure.suptitle(title)

    loss_ax = axes[0]

    loss_ax.plot(epochs_arr, history.train_loss, label="Training")
    if history.val_loss:
        loss_ax.plot(epochs_arr, history.val_loss, label="Validation", linestyle="--")

    loss_ax.set_ylabel(loss_label, labelpad=10)

    if has_metric:
        metric_ax = axes[1]

        if history.train_metric:
            metric_ax.plot(epochs_arr, history.train_metric, label="Training")

        if history.val_metric:
            metric_ax.plot(
                epochs_arr, history.val_metric, label="Validation", linestyle="--"
            )

        metric_ax.set_ylabel(metric_label, labelpad=10)

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    return figure


def plot_decision_boundary(
    model: Sequential,
    x: FloatArray,
    y: IntegerArray,
    title: str | None = None,
    resolution: int = 200,
    margin: float = 0.5,
) -> Figure:
    """Visualize the decision regions learned by the network.

    The background represents the predicted classes, while the
    colors of the points represent their true labels.
    """

    figure = Figure(figsize=(6, 6), layout="constrained")
    axes = figure.subplots()

    _draw_decision_boundary(axes, model, x, y, resolution, margin)
    axes.legend()

    if title is not None:
        axes.set_title(title)

    return figure


def plot_confusion_matrix(matrix: IntegerArray, title: str | None = None) -> Figure:
    """Visualize a confusion matrix as a heatmap.

    Rows represent true classes and columns represent predicted classes.
    Each cell displays its count. A darker blue cell means a larger count
    inside it.

    The input must be a non-empty square matrix.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError(
            f"Matrix must be a non-empty 2D array and square, got an array of shape {matrix.shape}."
        )

    figsize = (6, 6) if matrix.shape[0] > 2 else (4, 4)
    figure = Figure(figsize=figsize, layout="constrained")
    axes = figure.subplots()
    figure.suptitle(title)
    axes.imshow(matrix, cmap="Blues", vmin=0)
    n_classes = matrix.shape[0]
    max_count = matrix.max()
    threshold = max_count * 3 / 5
    for i in range(n_classes):
        for j in range(n_classes):
            if matrix[j, i] == 0:
                color = "Gray"
            else:
                color = "White" if matrix[j, i] > threshold else "Black"
            axes.text(i, j, matrix[j, i], ha="center", va="center", color=color)

    ticks = np.arange(n_classes)

    axes.set_xticks(ticks)
    axes.set_xlabel("Predicted class", labelpad=10)

    axes.set_yticks(ticks)
    axes.set_ylabel("True class", labelpad=10)

    return figure


def plot_regression(
    x_train: FloatArray,
    y_train: FloatArray,
    x_grid: FloatArray,
    y_reference: FloatArray,
    y_pred: FloatArray,
    title: str | None = None,
) -> Figure:
    """Plot training observations alongside the reference and predicted curves.

    All inputs must be non-empty column vectors, x_grid should be ordered and both curves
    should have the same number of points as the grid.
    """

    for name, array in (
        ("x_train", x_train),
        ("y_train", y_train),
        ("x_grid", x_grid),
        ("y_reference", y_reference),
        ("y_pred", y_pred),
    ):
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != 1:
            raise ValueError(
                f"{name} must be a 2D array with exactly one column and at least one row, got array of shape {array.shape}."
            )

    if x_train.shape[0] != y_train.shape[0]:
        raise ValueError("x_train and y_train must have the same number of samples.")
    if not (x_grid.shape[0] == y_reference.shape[0] == y_pred.shape[0]):
        raise ValueError(
            "x_grid, y_reference and y_pred must have the same number of points."
        )

    figure = Figure(figsize=(8, 4), layout="constrained")
    axes = figure.subplots()

    axes.scatter(
        x_train[:, 0],
        y_train[:, 0],
        color="C0",
        alpha=0.45,
        label="Training observations",
    )
    axes.plot(
        x_grid[:, 0],
        y_reference[:, 0],
        color="0.2",
        linestyle="--",
        linewidth=1.6,
        label="Reference function",
        zorder=3,
    )
    axes.plot(
        x_grid[:, 0], y_pred[:, 0], color="C1", linewidth=2.2, label="Model prediction"
    )

    axes.set_xlabel("x", labelpad=10)
    axes.set_ylabel("y", labelpad=10)
    axes.legend()
    axes.grid(True, alpha=0.3)

    if title is not None:
        axes.set_title(title)

    return figure


def plot_validation_comparison(
    histories: dict[str, History],
    title: str | None = None,
    loss_label: str = "Validation loss",
    metric_label: str = "Validation metric",
    log_loss: bool = False,
) -> Figure:
    """Compare validation loss and metric across experiments.

    Dictionary keys label the curves in both panels. Each history must contain
    one validation loss and metric per epoch. If ``log_loss`` is True, validation
    losses must be finite and positive.
    """
    if not histories:
        raise ValueError("Histories cannot be empty.")

    for name, history in histories.items():
        if not history.val_loss:
            raise ValueError(f"Experiment {name} has no validation losses.")
        if not history.val_metric:
            raise ValueError(f"Experiment {name} has no validation metrics.")
        if len(history.val_loss) != len(history.val_metric):
            raise ValueError(
                f"Validation losses and metrics for experiment {name} must have the same length."
            )
        if log_loss and any(
            not np.isfinite(value) or value <= 0 for value in history.val_loss
        ):
            raise ValueError(
                f"Experiment {name} requires finite, positive losses for logarithmic scaling."
            )

    figure = Figure(figsize=(10, 4), layout="constrained")
    loss_ax, metric_ax = figure.subplots(1, 2, sharex=True)
    if title:
        figure.suptitle(title)

    linestyles = ("-", "--")
    markers = ("o", "s", "^", "D")
    for i, (name, history) in enumerate(histories.items()):
        epochs = np.arange(1, len(history.val_loss) + 1)
        marker_index = i % len(markers)
        style = {
            "color": f"C{i}",
            "label": name,
            "linestyle": linestyles[i % len(linestyles)],
            "linewidth": 1.2,
            "marker": markers[marker_index],
            "markersize": 4,
            "markevery": (5 * marker_index, 20) if len(epochs) >= 20 else 1,
        }
        loss_ax.plot(epochs, history.val_loss, **style)
        metric_ax.plot(epochs, history.val_metric, **style)

    loss_ax.set_ylabel(loss_label, labelpad=10)
    metric_ax.set_ylabel(metric_label, labelpad=10)
    for ax in (loss_ax, metric_ax):
        ax.set_xlabel("Epoch", labelpad=10)
        ax.legend()
        ax.grid(True, alpha=0.3)

    if log_loss:
        loss_ax.set_yscale("log")
        loss_ax.yaxis.set_major_formatter("{x:g}")
        loss_ax.yaxis.set_minor_formatter("{x:g}")

    return figure


def _draw_decision_boundary(
    ax: Axes,
    model: Sequential,
    x: FloatArray,
    y: IntegerArray,
    resolution: int,
    margin: float,
) -> None:
    """Draw the decision regions and observations on the given axes.

    Each class has a label so the caller can display a legend.
    """

    if y.shape[0] != x.shape[0]:
        raise ValueError("x and y must have the same number of samples.")

    xx, yy, classes = decision_grid(model, x, resolution, margin)

    n_classes = int(max(classes.max(), y.max())) + 1
    colors = [f"C{k}" for k in range(n_classes)]
    levels = np.arange(n_classes + 1) - 0.5

    ax.contourf(xx, yy, classes, levels=levels, colors=colors, alpha=0.2)

    for k in range(n_classes):
        mask = y == k
        ax.scatter(
            x[mask, 0],
            x[mask, 1],
            color=colors[k],
            s=30,
            alpha=0.9,
            edgecolors="white",
            linewidths=0.4,
            label=f"Class {k}",
        )

    ax.set_aspect("equal")


def plot_boundary_loss_comparison(
    results: dict[str, tuple[Sequential, History]],
    x_train: FloatArray,
    y_train: IntegerArray,
    title: str | None = None,
    loss_label: str = "Loss",
    resolution: int = 200,
    margin: float = 0.5,
) -> Figure:
    """Compare decision boundaries and loss histories across experiments.

    Each column shows a model's decision regions on the same training data
    and its training and validation losses. The dictionary keys serve as
    column titles.
    """

    if not results:
        raise ValueError("Results cannot be empty.")

    for name, (_, history) in results.items():
        if not history.train_loss:
            raise ValueError(f"Experiment {name} has no training losses.")
        if not history.val_loss:
            raise ValueError(f"Experiment {name} has no validation losses.")
        if len(history.train_loss) != len(history.val_loss):
            raise ValueError(
                f"Training and validation losses for {name} must have the same length."
            )

    n = len(results)
    figure = Figure(figsize=(4 * n, 5.5), layout="constrained")
    axes = figure.subplots(2, n, sharex="row", sharey="row", squeeze=False)
    if title:
        figure.suptitle(title)

    for i, (name, (model, history)) in enumerate(results.items()):
        boundary_ax = axes[0, i]
        _draw_decision_boundary(
            boundary_ax, model, x_train, y_train, resolution, margin
        )
        boundary_ax.set_title(name)

        loss_ax = axes[1, i]
        epochs = np.arange(1, len(history.train_loss) + 1)
        loss_ax.plot(epochs, history.train_loss, label="Training")
        loss_ax.plot(epochs, history.val_loss, label="Validation", linestyle="--")
        loss_ax.set_xlabel("Epoch")
        loss_ax.grid(True, alpha=0.3)

    axes[1, 0].set_ylabel(loss_label, labelpad=10)

    classes, _ = axes[0, 0].get_legend_handles_labels()
    losses, _ = axes[1, 0].get_legend_handles_labels()

    figure.legend(
        handles=classes + losses,
        loc="outside lower center",
        ncols=4 if n > 1 else 2,
        frameon=False,
    )

    return figure
