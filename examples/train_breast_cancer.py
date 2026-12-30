"""Train a neural network to classify breast masses as malignant or benign
using the Breast Cancer Wisconsin dataset."""

from common import run_experiment

from numpy_nn.datasets import load_breast_cancer_xy
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.optimizers import SGD

# Experiment configuration
SPLIT_SEED = 0
INIT_SEED = 1
SHUFFLE_SEED = 2
HIDDEN = 60
EPOCHS = 300
NAME = "breast_cancer_classification"


def main() -> None:
    x, y = load_breast_cancer_xy()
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
        stratified=True,
        standardize=True,
        report_test=True,
    )


if __name__ == "__main__":
    main()
