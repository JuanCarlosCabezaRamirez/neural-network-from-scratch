"""Train a neural network on noisy Gaussian clouds centered on a circle."""

import numpy as np
from common import run_experiment

from numpy_nn.datasets import make_blobs
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.optimizers import SGD

# Experiment configuration
DATA_SEED = 0
SPLIT_SEED = 1
INIT_SEED = 2
SHUFFLE_SEED = 3
N_SAMPLES = 300
N_CLASSES = 3
STD = 0.8
RADIUS = 3.0
HIDDEN = 8
EPOCHS = 300
NAME = "blobs"


def main() -> None:
    rng_data = np.random.default_rng(DATA_SEED)
    x, y = make_blobs(N_SAMPLES, N_CLASSES, STD, rng_data, RADIUS)
    loss = SoftmaxCrossEntropy()
    run_experiment(
        NAME,
        x,
        y,
        HIDDEN,
        EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        loss,
        optimizer=SGD(lr=0.1),
        report_test=True,
    )


if __name__ == "__main__":
    main()
