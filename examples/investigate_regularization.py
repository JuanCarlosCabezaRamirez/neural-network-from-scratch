"""Investigate the effect of L2 regularization on overlapping Gaussian clouds.

Train a network on a small dataset using three different regularization coefficients,
including zero. The remaining hyperparameters are shared by the three experiments.
The test set is excluded from the comparison.

We can appreciate that, in this experiment, the stronger regularization coefficient reduces
overfitting and results in a lower final validation loss, although the final validation
accuracy remains the same.
"""

import numpy as np
from common import run_experiment

from numpy_nn.datasets import make_blobs
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.optimizers import SGD

# Untuned starting values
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
NO_L2 = 0.0
WEAK_L2 = 0.001
STRONGER_L2 = 0.01
NO_L2_NAME = "original"
WEAK_L2_NAME = "weak_regularization"
STRONGER_L2_NAME = "stronger_regularization"


def main() -> None:
    rng_data = np.random.default_rng(DATA_SEED)
    x, y = make_blobs(N_SAMPLES, N_CLASSES, STD, rng_data, RADIUS)
    loss = SoftmaxCrossEntropy()
    optimizer = SGD(lr=0.1)

    run_experiment(
        NO_L2_NAME,
        x,
        y,
        HIDDEN,
        EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        loss,
        optimizer=optimizer,
        l2=NO_L2,
    )

    run_experiment(
        WEAK_L2_NAME,
        x,
        y,
        HIDDEN,
        EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        loss,
        optimizer=optimizer,
        l2=WEAK_L2,
    )

    run_experiment(
        STRONGER_L2_NAME,
        x,
        y,
        HIDDEN,
        EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        loss,
        optimizer=optimizer,
        l2=STRONGER_L2,
    )


if __name__ == "__main__":
    main()
