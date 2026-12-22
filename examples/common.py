"""Shared training, validation, testing and plotting procedure for the examples."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from numpy_nn.activations import Tanh
from numpy_nn.data import split_indices
from numpy_nn.evaluation import evaluate
from numpy_nn.layers import Dense
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.metrics import accuracy
from numpy_nn.optimizers import SGD
from numpy_nn.plotting import plot_decision_boundary, plot_history
from numpy_nn.sequential import Sequential
from numpy_nn.training import train

# Untuned starting values
FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
BATCH_SIZE = 15
VAL_FRACTION = 0.2
TEST_FRACTION = 0.2
LR = 0.1


def run_experiment(
    name: str,
    x: NDArray[np.float64],
    y: NDArray[np.int64],
    hidden: int,
    epochs: int,
    split_seed: int,
    init_seed: int,
    shuffle_seed: int,
) -> None:
    """Train and evaluate a classification network on a given dataset.

    Split the data into training, validation and test sets.
    Then, train a network with one hidden layer and save the
    training history and decision boundary figures.

    The test set is evaluated once training has finished.
    """

    print("=" * 30)
    print(f"Experiment '{name}'")
    print("=" * 30)

    rng_split = np.random.default_rng(split_seed)
    rng_init = np.random.default_rng(init_seed)
    rng_shuffle = np.random.default_rng(shuffle_seed)
    train_indices, val_indices, test_indices = split_indices(
        x.shape[0], VAL_FRACTION, TEST_FRACTION, rng_split
    )

    print(f"Samples: {x.shape[0]}")
    print(f"Training: {train_indices.size}")
    print(f"Validation: {val_indices.size}")
    print(f"Test: {test_indices.size}")
    print(f"Hidden neurons: {hidden}")
    print(f"Epochs: {epochs}\n")

    x_train = x[train_indices]
    y_train = y[train_indices]
    x_val = x[val_indices]
    y_val = y[val_indices]

    n_classes = int(y.max()) + 1

    model = Sequential(
        [Dense(2, hidden, rng_init), Tanh(), Dense(hidden, n_classes, rng_init)]
    )
    loss = SoftmaxCrossEntropy()
    optimizer = SGD(LR)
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
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    history_figure = plot_history(history)
    history_path = name + "_history.png"
    history_figure_path = FIGURES_DIR / history_path
    history_figure.savefig(history_figure_path)
    print(f"History figure saved in {history_figure_path}.\n")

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

    x_test = x[test_indices]
    y_test = y[test_indices]

    test_loss = evaluate(model, loss, x_test, y_test)
    test_accuracy = accuracy(model.forward(x_test), y_test)

    print(f"Final test \n\tLoss: {test_loss:.3f}. \n\tAccuracy: {test_accuracy:.3f}.\n")
