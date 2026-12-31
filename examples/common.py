"""Shared training, validation, testing and plotting procedure for the examples."""

from pathlib import Path

import numpy as np

from numpy_nn._types import FloatArray, IntegerArray
from numpy_nn.activations import Tanh
from numpy_nn.data import split_indices, stratified_split_indices
from numpy_nn.layers import Dense
from numpy_nn.losses import MSELoss, SoftmaxCrossEntropy
from numpy_nn.metrics import accuracy, confusion_matrix, majority_baseline_accuracy
from numpy_nn.optimizers import SGD, AdamW
from numpy_nn.preprocessing import Standardizer
from numpy_nn.sequential import Sequential
from numpy_nn.training import History, train

# Shared experiment settings
FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
BATCH_SIZE = 15
VAL_FRACTION = 0.2
TEST_FRACTION = 0.2
FIGURE_DPI = 150


def run_experiment(
    name: str,
    x: FloatArray,
    y: IntegerArray | FloatArray,
    hidden: int,
    epochs: int,
    split_seed: int,
    init_seed: int,
    shuffle_seed: int,
    loss: SoftmaxCrossEntropy | MSELoss,
    optimizer: SGD | AdamW,
    l2: float = 0.0,
    stratified: bool = False,
    standardize: bool = False,
    save_figures: bool = True,
    verbose: bool = True,
    report_test: bool = False,
) -> tuple[Sequential, History, IntegerArray]:
    """Train and evaluate a classification or regression network on a given dataset.

    Split the data into training, validation and test sets, optionally
    approximately preserving class proportions depending on ``stratified``.

    If ``standardize`` is True, statistics are computed from the
    training inputs and used to transform the training and validation inputs.
    Test inputs are also transformed if ``report_test`` is True.

    Then, train a network with one hidden layer using the given loss and optimizer,
    applying optional L2 regularization.

    If ``save_figures`` is True, save the training history figure. In classification problems,
    it also saves the decision boundary figure for inputs with two input features.

    If ``report_test`` is True, evaluate the final model on the test set.
    For classification experiments, also report accuracy and majority class baseline.
    If ``save_figures`` is True, save a confusion matrix unless the inputs have exactly
    two features.

    If ``verbose``, print experiment configurations, and final training and validation results
    during the run.

    Returns:
        The trained model, the training history and the indices of the training samples
        in the original dataset.
    """

    if verbose:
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

    if verbose:
        print(f"Samples: {x.shape[0]}")
        print(f"Training: {train_indices.size}")
        print(f"Validation: {val_indices.size}")
        print(f"Test: {test_indices.size}")
        print(f"\nHidden neurons: {hidden}")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {BATCH_SIZE}")
        print(f"Optimizer: {_format_optimizer(optimizer)}")
        print(f"L2: {l2}")
        print(f"\nStandardization: {standardize}")
        print(f"Stratification: {stratified}")
        print(f"\nSplit seed: {split_seed}")
        print(f"Initialization seed: {init_seed}")
        print(f"Shuffle seed: {shuffle_seed}")

    is_regression = isinstance(loss, MSELoss)

    if is_regression:
        n_outputs = y.shape[1]
    else:
        n_outputs = int(y.max()) + 1

    model = Sequential(
        [
            Dense(x.shape[1], hidden, rng_init),
            Tanh(),
            Dense(hidden, n_outputs, rng_init),
        ]
    )

    if not is_regression:
        metric = accuracy
    else:
        metric = None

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

    if save_figures:
        from numpy_nn.plotting import (
            plot_confusion_matrix,
            plot_decision_boundary,
            plot_history,
        )

        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        format_name = _format_experiment_name(name)
        history_title = "Training history - " + format_name
        if is_regression:
            loss_label = "Mean squared error"
            metric_label = ""
        else:
            loss_label = "Cross-entropy"
            metric_label = "Accuracy"

        history_figure = plot_history(history, history_title, loss_label, metric_label)
        history_path = name + "_history.png"
        history_figure_path = FIGURES_DIR / history_path
        history_figure.savefig(history_figure_path, dpi=FIGURE_DPI)
        if verbose:
            print(f"History figure saved in {history_figure_path}.\n")

    if x.shape[1] == 2 and not is_regression and save_figures:
        decision_boundary_title = "Decision boundary - " + format_name
        boundary_figure = plot_decision_boundary(
            model, x_train, y_train, decision_boundary_title
        )
        boundary_path = name + "_boundary.png"
        boundary_figure_path = FIGURES_DIR / boundary_path
        boundary_figure.savefig(boundary_figure_path, dpi=FIGURE_DPI)
        if verbose:
            print(f"Decision boundary figure saved in {boundary_figure_path}.\n")

    if verbose:
        print(f"Final training\n\tLoss: {history.train_loss[-1]:.3f}.")
        if not is_regression:
            print(f"\tAccuracy: {history.train_metric[-1]:.3f}.")

        print(f"\nFinal validation\n\tLoss: {history.val_loss[-1]:.3f}.")
        if not is_regression:
            print(f"\tAccuracy: {history.val_metric[-1]:.3f}.")
        print(
            f"\nBest validation \n\tEpoch: {np.argmin(history.val_loss) + 1}. \n\tLoss: {np.min(history.val_loss):.3f}.\n"
        )

    if report_test:
        logits = model.forward(x_test)

        if x.shape[1] != 2 and not is_regression and save_figures:
            matrix_title = "Confusion matrix - " + format_name
            matrix = confusion_matrix(logits, y_test)
            confusion_matrix_figure = plot_confusion_matrix(matrix, matrix_title)
            confusion_matrix_path = name + "_confusion_matrix.png"
            confusion_matrix_figure_path = FIGURES_DIR / confusion_matrix_path
            confusion_matrix_figure.savefig(
                confusion_matrix_figure_path, dpi=FIGURE_DPI
            )
            if verbose:
                print(
                    f"Confusion matrix figure saved in {confusion_matrix_figure_path}.\n"
                )

        test_loss = loss.forward(logits, y_test)
        if not is_regression:
            test_accuracy = accuracy(logits, y_test)
            test_baseline_accuracy = majority_baseline_accuracy(y_train, y_test)

        print(f"Final test \n\tLoss: {test_loss:.3f}.")
        if not is_regression:
            print(
                f"\tAccuracy: {test_accuracy:.3f}.\n\tBaseline accuracy: {test_baseline_accuracy:.3f}.\n"
            )

    return model, history, train_indices


def _format_optimizer(optimizer: SGD | AdamW) -> str:
    """Return a string describing the optimizer and its hyperparameters."""
    if isinstance(optimizer, SGD):
        return f"SGD(lr={optimizer.lr}, momentum={optimizer.momentum})"
    else:
        return f"AdamW(lr={optimizer.lr}, beta1={optimizer.beta1}, beta2={optimizer.beta2}, eps={optimizer.eps}, weight_decay={optimizer.weight_decay})"


def _format_experiment_name(name: str) -> str:
    "Return a readable name for figure titles from the experiment name."
    special_names = {"xor": "XOR", "sgd": "SGD", "adamw": "AdamW"}
    words = (special_names.get(part, part.title()) for part in name.split("_"))
    return " ".join(words)
