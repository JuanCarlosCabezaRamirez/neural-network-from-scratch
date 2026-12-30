"""Explore overfitting and generalization in two neural networks trained on overlapping Gaussian clouds."""

from math import erfc, sqrt

import numpy as np
from common import run_experiment

from numpy_nn.datasets import make_blobs
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.optimizers import AdamW

# Experiment configuration
DATA_SEED_A = 0
DATA_SEED_B = 1
SPLIT_SEED = 2
INIT_SEED = 3
SHUFFLE_SEED = 4
STD = 2.5
N_CLASSES = 2
RADIUS = 3.0
A_SAMPLES = 500
A_HIDDEN = 8
A_EPOCHS = 200
A_NAME = "large_overlap"
B_SAMPLES = 100
B_HIDDEN = 64
B_EPOCHS = 1000
B_NAME = "small_overlap"


def ceiling(std: float) -> float:
    """Compute Bayes accuracy for the binary case.

    For more than two classes, gives a lower bound on Bayes accuracy.
    """
    if std == 0:
        return 1.0

    distance = RADIUS * np.sin(np.pi / N_CLASSES)
    p_error = erfc(distance / (std * sqrt(2))) / 2

    if N_CLASSES > 2:
        p_error *= 2

    return max(1 / N_CLASSES, 1 - p_error)


def main() -> None:
    rng_data_A = np.random.default_rng(DATA_SEED_A)
    rng_data_B = np.random.default_rng(DATA_SEED_B)
    x_A, y_A = make_blobs(A_SAMPLES, N_CLASSES, STD, rng_data_A, RADIUS)
    x_B, y_B = make_blobs(B_SAMPLES, N_CLASSES, STD, rng_data_B, RADIUS)
    loss = SoftmaxCrossEntropy()
    optimizer_A = AdamW()
    optimizer_B = AdamW(weight_decay=0.02)

    run_experiment(
        A_NAME,
        x_A,
        y_A,
        A_HIDDEN,
        A_EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        loss,
        optimizer=optimizer_A,
        l2=0.01,
    )
    print(f"Theoretical accuracy: {ceiling(STD):.3f}.\n")

    run_experiment(
        B_NAME,
        x_B,
        y_B,
        B_HIDDEN,
        B_EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        loss,
        optimizer=optimizer_B,
    )
    print(f"Theoretical accuracy: {ceiling(STD):.3f}.\n")


if __name__ == "__main__":
    main()
