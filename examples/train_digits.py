"""Train a neural network to recognize handwritten digits from 8x8 grayscale images."""

from common import run_experiment

from numpy_nn.datasets import load_digits_xy
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.optimizers import AdamW

# Experiment configuration
SPLIT_SEED = 0
INIT_SEED = 1
SHUFFLE_SEED = 2
HIDDEN = 128
EPOCHS = 300
NAME = "digits"


def main() -> None:
    x, y = load_digits_xy()
    loss = SoftmaxCrossEntropy()
    optimizer = AdamW(weight_decay=0.01)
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
        optimizer=optimizer,
        stratified=True,
        standardize=True,
        report_test=True,
    )


if __name__ == "__main__":
    main()
