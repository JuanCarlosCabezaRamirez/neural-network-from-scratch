"""Investigate the effect of L2 regularization on overlapping Gaussian clouds.

Train a network on a small dataset using three different regularization coefficients,
including zero. The remaining hyperparameters are shared by the three experiments.
The test set is excluded from the comparison.

We can appreciate that, in this experiment, the stronger regularization coefficient reduces
overfitting and results in a lower final validation loss, although the final validation
accuracy remains the same.
"""

import numpy as np
from common import FIGURE_DPI, FIGURES_DIR, run_experiment

from numpy_nn.datasets import make_blobs
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.optimizers import SGD
from numpy_nn.plotting import plot_boundary_loss_comparison
from numpy_nn.sequential import Sequential
from numpy_nn.training import History

# Experiment configuration
DATA_SEED = 0
SPLIT_SEED = 1
INIT_SEED = 2
SHUFFLE_SEED = 3
STD = 2.5
N_CLASSES = 2
RADIUS = 3.0
N_SAMPLES = 100
HIDDEN = 64
EPOCHS = 1000
L2_CONFIGURATIONS = {"no_l2": 0.0, "weak_l2": 0.001, "strong_l2": 0.01}


def main() -> None:
    rng_data = np.random.default_rng(DATA_SEED)
    x, y = make_blobs(N_SAMPLES, N_CLASSES, STD, rng_data, RADIUS)
    loss = SoftmaxCrossEntropy()
    results: dict[str, tuple[Sequential, History]] = {}
    reference_indices = None

    for run_name, l2 in L2_CONFIGURATIONS.items():
        optimizer = SGD(lr=0.1)
        model, history, train_indices = run_experiment(
            run_name,
            x,
            y,
            HIDDEN,
            EPOCHS,
            SPLIT_SEED,
            INIT_SEED,
            SHUFFLE_SEED,
            loss,
            optimizer=optimizer,
            l2=l2,
        )
        results[f"L2 = {l2:g}"] = (model, history)
        if reference_indices is None:
            reference_indices = train_indices
        elif not np.array_equal(reference_indices, train_indices):
            raise ValueError("Experiments must use the same training samples.")

    title = "L2 regularization comparison on decision boundaries and loss"
    loss_label = "Cross-entropy"
    figure = plot_boundary_loss_comparison(
        results, x[reference_indices], y[reference_indices], title, loss_label
    )
    figure.savefig(FIGURES_DIR / "regularization_comparison.png", dpi=FIGURE_DPI)


if __name__ == "__main__":
    main()
