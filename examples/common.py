"""Shared training, validation, testing and plotting procedure for the examples."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from numpy_nn._types import FloatArray
from numpy_nn.activations import Tanh
from numpy_nn.data import split_indices, stratified_split_indices
from numpy_nn.layers import Dense
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.metrics import accuracy, confusion_matrix, majority_baseline_accuracy
from numpy_nn.optimizers import SGD, AdamW
from numpy_nn.plotting import (
    plot_confusion_matrix,
    plot_decision_boundary,
    plot_history,
)
from numpy_nn.preprocessing import Standardizer
from numpy_nn.sequential import Sequential
from numpy_nn.training import train

# Untuned starting values
FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
BATCH_SIZE = 15
VAL_FRACTION = 0.2
TEST_FRACTION = 0.2


def run_experiment(
    name: str,
    x: FloatArray,
    y: NDArray[np.int64],
    hidden: int,
    epochs: int,
    split_seed: int,
    init_seed: int,
    shuffle_seed: int,
    optimizer: SGD | AdamW,
    l2: float = 0.0,
    stratified: bool = False,
    standardize: bool = False,
    report_test: bool = False,
) -> None:
    """Train and evaluate a classification network on a given dataset.

    Split the data into training, validation and test sets, optionally
    approximately preserving class proportions depending on ``stratified``.

    If ``standardize`` is True, statistics are computed from the
    training inputs and used to transform the training and validation inputs.
    Test inputs are also transformed if ``report_test`` is True.

    Then, train a network with one hidden layer using the given optimizer and
    applying optional L2 regularization. It saves the training history figure
    and for inputs with two features, it also saves the decision boundary figure.
    For inputs with a different number of features and if ``report_test`` is enabled, a
    confusion matrix is saved.

    If ``report_test`` is True, evaluate the final model on the test set and
    print its loss, accuracy and majority class baseline.
    """

    print("=" * 30)
    print(f"Experiment '{name}'")
    print("=" * 30)

    rng_split = np.random.default_rng(split_seed)
    rng_init = np.random.default_rng(init_seed)
    rng_shuffle = np.random.default_rng(shuffle_seed)

    if stratified:
        train_indices, val_indices, test_indices = stratified_split_indices(
            y, VAL_FRACTION, TEST_FRACTION, rng_split
        )

    else:
        train_indices, val_indices, test_indices = split_indices(
            x.shape[0], VAL_FRACTION, TEST_FRACTION, rng_split
        )

    if standardize:
        standardizer = Standardizer()
        standardizer.fit(x[train_indices])
        x_train = standardizer.transform(x[train_indices])
        x_val = standardizer.transform(x[val_indices])
        if report_test:
            x_test = standardizer.transform(x[test_indices])

    else:
        x_train = x[train_indices]
        x_val = x[val_indices]
        if report_test:
            x_test = x[test_indices]

    y_train = y[train_indices]
    y_val = y[val_indices]
    if report_test:
        y_test = y[test_indices]

    print(f"Samples: {x.shape[0]}")
    print(f"Training: {train_indices.size}")
    print(f"Validation: {val_indices.size}")
    print(f"Test: {test_indices.size}")
    print(f"Hidden neurons: {hidden}")
    print(f"Epochs: {epochs}\n")

    n_classes = int(y.max()) + 1

    model = Sequential(
        [
            Dense(x.shape[1], hidden, rng_init),
            Tanh(),
            Dense(hidden, n_classes, rng_init),
        ]
    )

    loss = SoftmaxCrossEntropy()

    metric = accuracy
    history = train(
        model,
        loss,
        optimizer,
        x_train,
        y_train,
        epochs,
        BATCH_SIZE,
        rng_shuffle,
        x_val,
        y_val,
        metric,
        l2=l2,
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    history_figure = plot_history(history)
    history_path = name + "_history.png"
    history_figure_path = FIGURES_DIR / history_path
    history_figure.savefig(history_figure_path)
    print(f"History figure saved in {history_figure_path}.\n")

    if x.shape[1] == 2:
        boundary_figure = plot_decision_boundary(model, x_train, y_train)
        boundary_path = name + "_boundary.png"
        boundary_figure_path = FIGURES_DIR / boundary_path
        boundary_figure.savefig(boundary_figure_path)
        print(f"Decision boundary figure saved in {boundary_figure_path}.\n")

    print(
        f"Final training\n\tLoss: {history.train_loss[-1]:.3f}. \n\tAccuracy: {history.train_metric[-1]:.3f}.\n\n Final validation\n\tLoss: {history.val_loss[-1]:.3f}. \n\tAccuracy: {history.val_metric[-1]:.3f}.\n"
    )
    print(
        f"Best validation \n\tEpoch: {np.argmin(history.val_loss) + 1}. \n\tLoss: {np.min(history.val_loss):.3f}.\n"
    )

    if report_test:
        logits = model.forward(x_test)

        if x.shape[1] != 2:
            matrix = confusion_matrix(logits, y_test)
            confusion_matrix_figure = plot_confusion_matrix(matrix)
            confusion_matrix_path = name + "_confusion_matrix.png"
            confusion_matrix_figure_path = FIGURES_DIR / confusion_matrix_path
            confusion_matrix_figure.savefig(confusion_matrix_figure_path)
            print(f"Confusion matrix figure saved in {confusion_matrix_figure_path}.\n")

        test_loss = loss.forward(logits, y_test)
        test_accuracy = accuracy(logits, y_test)
        test_baseline_accuracy = majority_baseline_accuracy(y_train, y_test)

        print(
            f"Final test \n\tLoss: {test_loss:.3f}. \n\tAccuracy: {test_accuracy:.3f}.\n\tBaseline accuracy: {test_baseline_accuracy:.3f}.\n"
        )
