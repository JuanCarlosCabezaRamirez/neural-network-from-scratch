"""Train a neural network to approximate a sine function from noisy observations."""

import numpy as np
from common import FIGURE_DPI, FIGURES_DIR, run_experiment

from numpy_nn.losses import MSELoss
from numpy_nn.optimizers import AdamW
from numpy_nn.plotting import plot_regression

# Experiment configuration
DATA_SEED = 0
SPLIT_SEED = 1
INIT_SEED = 2
SHUFFLE_SEED = 3

N_SAMPLES = 500
X_MIN = -np.pi
X_MAX = np.pi
NOISE_STD = 0.1
HIDDEN = 32
EPOCHS = 300
NAME = "regression"
GRID_SIZE = 500


def main() -> None:
    rng_data = np.random.default_rng(DATA_SEED)
    x = rng_data.uniform(X_MIN, X_MAX, size=(N_SAMPLES, 1))
    y_clean = np.sin(x)
    noise = rng_data.normal(0, NOISE_STD, size=x.shape)
    y = y_clean + noise
    loss = MSELoss()
    optimizer = AdamW()
    model, _, train_indices = run_experiment(
        NAME,
        x,
        y,
        HIDDEN,
        EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        loss,
        optimizer,
        report_test=True,
    )
    x_grid = np.linspace(X_MIN, X_MAX, num=GRID_SIZE).reshape(-1, 1)
    y_reference = np.sin(x_grid)
    y_pred = model.forward(x_grid)
    figure = plot_regression(
        x[train_indices], y[train_indices], x_grid, y_reference, y_pred
    )
    figure.savefig(FIGURES_DIR / "regression.png", dpi=FIGURE_DPI)


if __name__ == "__main__":
    main()
