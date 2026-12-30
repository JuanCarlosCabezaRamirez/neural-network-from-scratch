"""Compare optimizers on the Digits dataset across multiple random seeds.

All experiments use the same network architecture. Each optimizer is evaluated
across all the initialization and shuffle seed pairs.

Report the mean and sample standard deviation of the final validation loss,
final validation accuracy, best validation loss and best validation epoch.

The test set is excluded from the comparison.
"""

import numpy as np
from common import run_experiment
from compare_optimizers import EPOCHS, HIDDEN, OPTIMIZER_FACTORIES, SPLIT_SEED

from numpy_nn.datasets import load_digits_xy
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.training import History

# (Initialization seed, shuffle seed) pairs
SEED_PAIRS = ((1, 2), (11, 12), (21, 22), (31, 32), (41, 42))


def main() -> None:
    x, y = load_digits_xy()
    loss = SoftmaxCrossEntropy()
    histories: dict[str, dict[tuple[int, int], History]] = {}
    names = {
        "digits_sgd": "SGD",
        "digits_momentum": "SGD with momentum",
        "digits_adam": "Adam",
        "digits_adamw": "AdamW",
    }
    reference_indices = None
    for optimizer_name, make_optimizer in OPTIMIZER_FACTORIES.items():
        histories[optimizer_name] = {}
        for init_seed, shuffle_seed in SEED_PAIRS:
            _, histories[optimizer_name][(init_seed, shuffle_seed)], train_indices = (
                run_experiment(
                    optimizer_name,
                    x,
                    y,
                    HIDDEN,
                    EPOCHS,
                    SPLIT_SEED,
                    init_seed,
                    shuffle_seed,
                    loss,
                    optimizer=make_optimizer(),
                    stratified=True,
                    standardize=True,
                    save_figures=False,
                    verbose=False,
                )
            )

            if reference_indices is None:
                reference_indices = train_indices
            else:
                np.testing.assert_array_equal(
                    reference_indices,
                    train_indices,
                    "All experiments must have the same training indices.",
                )

    print(
        f"Results across {len(SEED_PAIRS)} seed pairs (mean ± sample standard deviation)\n"
    )
    for optimizer_name, seed_histories in histories.items():
        final_validation_losses = []
        final_validation_accuracies = []
        best_validation_losses = []
        best_validation_epochs = []
        for history in seed_histories.values():
            final_validation_losses.append(history.val_loss[-1])
            final_validation_accuracies.append(history.val_metric[-1])
            best_validation_losses.append(min(history.val_loss))
            best_validation_epochs.append(np.argmin(history.val_loss) + 1)

        print(f"{names[optimizer_name]}:")

        mean_final_validation_loss = np.mean(final_validation_losses)
        std_final_validation_loss = np.std(final_validation_losses, ddof=1)
        print(
            f"\tFinal validation loss: {mean_final_validation_loss:.4f} ± {std_final_validation_loss:.4f}"
        )

        mean_final_validation_accuracy = np.mean(final_validation_accuracies)
        std_final_validation_accuracy = np.std(final_validation_accuracies, ddof=1)
        print(
            f"\tFinal validation accuracy: {mean_final_validation_accuracy:.2%} ± {std_final_validation_accuracy:.2%}"
        )

        mean_best_validation_loss = np.mean(best_validation_losses)
        std_best_validation_loss = np.std(best_validation_losses, ddof=1)
        print(
            f"\tBest validation loss: {mean_best_validation_loss:.4f} ± {std_best_validation_loss:.4f}"
        )

        mean_best_validation_epoch = np.mean(best_validation_epochs)
        std_best_validation_epoch = np.std(best_validation_epochs, ddof=1)
        print(
            f"\tBest validation epoch: {mean_best_validation_epoch:.1f} ± {std_best_validation_epoch:.1f}\n"
        )


if __name__ == "__main__":
    main()
