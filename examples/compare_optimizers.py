"""Compare ordinary SGD, SGD with momentum, Adam and AdamW on the Digits dataset.

Each experiment uses the same network architecture and seeds.
Learning rates are configured for each optimizer.

The test set and confusion matrix are excluded from the comparison."""

from common import FIGURE_DPI, FIGURES_DIR, run_experiment

from numpy_nn.datasets import load_digits_xy
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.optimizers import SGD, AdamW
from numpy_nn.training import History

# Experiment configuration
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
    from numpy_nn.plotting import plot_validation_comparison

    x, y = load_digits_xy()
    loss = SoftmaxCrossEntropy()
    histories: dict[str, History] = {}
    names = {
        "digits_sgd": "SGD",
        "digits_momentum": "SGD with momentum",
        "digits_adam": "Adam",
        "digits_adamw": "AdamW",
    }
    for optimizer_name, make_optimizer in OPTIMIZER_FACTORIES.items():
        name = names[optimizer_name]
        _, histories[name], _ = run_experiment(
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
    title = "Optimizer comparison - Digits"
    loss_label = "Validation cross-entropy (log scale)"
    metric_label = "Validation accuracy"
    figure = plot_validation_comparison(
        histories, title, loss_label, metric_label, log_loss=True
    )
    figure.savefig(FIGURES_DIR / "optimizer_comparison.png", dpi=FIGURE_DPI)


if __name__ == "__main__":
    main()
