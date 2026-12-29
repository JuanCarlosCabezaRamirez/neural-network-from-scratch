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
OPTIMIZER_FACTORIES = {
    "digits_sgd": lambda: SGD(lr=0.1),
    "digits_momentum": lambda: SGD(lr=0.01, momentum=0.9),
    "digits_adam": lambda: AdamW(lr=0.001),
    "digits_adamw": lambda: AdamW(lr=0.001, weight_decay=0.01),
}


def main() -> None:
    x, y = load_digits_xy()
    loss = SoftmaxCrossEntropy()
    for optimizer_name, make_optimizer in OPTIMIZER_FACTORIES.items():
        run_experiment(
            optimizer_name,
            x,
            y,
            HIDDEN,
            EPOCHS,
            SPLIT_SEED,
            INIT_SEED,
            SHUFFLE_SEED,
            loss,
            optimizer=make_optimizer(),
            stratified=True,
            standardize=True,
        )


if __name__ == "__main__":
    main()
