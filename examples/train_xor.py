"""Train a neural network on noisy XOR."""

import numpy as np
from common import run_experiment

from numpy_nn.datasets import make_xor
from numpy_nn.optimizers import SGD

# Untuned starting values
DATA_SEED = 0
SPLIT_SEED = 1
INIT_SEED = 2
SHUFFLE_SEED = 3
N_SAMPLES = 400
NOISE = 0.1
HIDDEN = 8
EPOCHS = 300
NAME = "xor"


def main() -> None:
    rng_data = np.random.default_rng(DATA_SEED)
    x, y = make_xor(N_SAMPLES, NOISE, rng_data)
    run_experiment(
        NAME,
        x,
        y,
        HIDDEN,
        EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        optimizer=SGD(lr=0.1),
    )


if __name__ == "__main__":
    main()
