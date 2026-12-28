"""Compare ordinary SGD, SGD with momentum, Adam and AdamW on the Digits dataset.

Each experiment uses the same network architecture and seeds.
Learning rates are configured for each optimizer.

The test set and confusion matrix are excluded from the comparison."""

from common import run_experiment

from numpy_nn.datasets import load_digits_xy
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.optimizers import SGD, AdamW

# Untuned starting values
SPLIT_SEED = 0
INIT_SEED = 1
SHUFFLE_SEED = 2
HIDDEN = 128
EPOCHS = 300
LR_SGD = 0.1
LR_MOMENTUM = 0.01
M_MOMENTUM = 0.9
LR_ADAM = 0.001
LR_ADAMW = 0.001
WEIGHT_DECAY_ADAMW = 0.01
NAME_SGD = "digits_sgd"
NAME_MOMENTUM = "digits_momentum"
NAME_ADAM = "digits_adam"
NAME_ADAMW = "digits_adamw"


def main() -> None:
    x, y = load_digits_xy()
    loss = SoftmaxCrossEntropy()
    optimizer_sgd = SGD(lr=LR_SGD)
    optimizer_momentum = SGD(lr=LR_MOMENTUM, momentum=M_MOMENTUM)
    optimizer_adam = AdamW(lr=LR_ADAM)
    optimizer_adamw = AdamW(lr=LR_ADAMW, weight_decay=WEIGHT_DECAY_ADAMW)

    run_experiment(
        NAME_SGD,
        x,
        y,
        HIDDEN,
        EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        loss,
        optimizer=optimizer_sgd,
        stratified=True,
        standardize=True,
    )

    run_experiment(
        NAME_MOMENTUM,
        x,
        y,
        HIDDEN,
        EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        loss,
        optimizer=optimizer_momentum,
        stratified=True,
        standardize=True,
    )

    run_experiment(
        NAME_ADAM,
        x,
        y,
        HIDDEN,
        EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        loss,
        optimizer=optimizer_adam,
        stratified=True,
        standardize=True,
    )

    run_experiment(
        NAME_ADAMW,
        x,
        y,
        HIDDEN,
        EPOCHS,
        SPLIT_SEED,
        INIT_SEED,
        SHUFFLE_SEED,
        loss,
        optimizer=optimizer_adamw,
        stratified=True,
        standardize=True,
    )


if __name__ == "__main__":
    main()
