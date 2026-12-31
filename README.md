# Neural Network from Scratch with NumPy

[![CI](https://github.com/JuanCarlosCabezaRamirez/neural-network-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/JuanCarlosCabezaRamirez/neural-network-from-scratch/actions/workflows/ci.yml)

The project implements a fully connected neural network from scratch in Python using NumPy. Forward propagation, backpropagation and optimization algorithms are implemented manually, without automatic differentiation or deep learning frameworks. The network supports both classification and regression, achieving 98.05% test accuracy on the Digits dataset.

I developed this project to approach machine learning from a mathematical perspective. I used calculus to derive the gradients required for backpropagation and conducted reproducible experiments to investigate the effects of different optimization and regularization techniques.

![XOR decision boundary](docs/images/xor_boundary.png)
*XOR training samples and the decision boundary learned by the neural network.*

## Features

The project implements the following features.

| Category | Functionality |
|---|---|
| Architecture | Fully connected layers (`Dense`) and sequential composition (`Sequential`) |
| Activation functions | ReLU, Sigmoid and Tanh |
| Loss functions | Softmax cross-entropy and mean squared error |
| Optimizers | SGD, SGD with momentum, Adam and AdamW |
| Regularization | Coupled L2 regularization and decoupled weight decay |
| Training | Validation and training history |
| Data preparation | Mini-batches, shuffling, random and stratified splitting, feature standardization |
| Datasets | Synthetic XOR, sine regression and Gaussian blobs, Breast Cancer and Digits |
| Evaluation | Accuracy, majority-class baseline and confusion matrix |
| Visualization | Learning curves, decision boundaries, regression plots and experimental comparisons |
| Verification | Automated tests and continuous integration |

The project implements the `AdamW` class. The Adam optimizer is obtained by setting its `weight_decay` parameter to zero, which is the default value.

The project supports coupled L2 regularization, which adds the penalty gradient to the gradient passed to the optimizer. It also implements decoupled weight decay, which directly shrinks the weights during the AdamW update. Both regularization techniques apply only to weights, excluding biases.

## Installation

### Requirements

The project needs the following dependencies.

| Dependency | Purpose |
|---|---|
| Python 3.10+ | Runtime |
| NumPy | Numerical computations |

The following optional dependencies provide additional functionality.

| Dependency | Purpose |
|---|---|
| Matplotlib | Visualization |
| scikit-learn | Loading real datasets |
| pytest and Ruff | Testing and code quality |

Most experiments in the [examples directory](examples/) require Matplotlib to generate figures. Experiments that rely exclusively on `run_experiment` can disable figure generation by setting `save_figures=False`. Scikit-learn is required to load the Breast Cancer Wisconsin (Diagnostic) and Digits datasets.

### Repository setup

Clone the repository and enter its root directory.

```bash
git clone https://github.com/JuanCarlosCabezaRamirez/neural-network-from-scratch.git
cd neural-network-from-scratch
```

#### Virtual environment

It is recommended to create a virtual environment to isolate dependencies. On some systems, particularly Linux and macOS, you may need to use `python3` instead of `python` when creating the environment.

```bash
python -m venv .venv
```

Activate the virtual environment on Windows using PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate the virtual environment on Linux and macOS.

```bash
source .venv/bin/activate
```

### Installation options

| Purpose | Command |
|---|---|
| Core library | `python -m pip install .` |
| Visualization | `python -m pip install ".[plots]"` |
| Real datasets | `python -m pip install ".[real-data]"` |
| All examples | `python -m pip install ".[plots,real-data]"` |
| Development | `python -m pip install -e ".[dev]"` |

The distribution name is `numpy-nn`, while the Python import name is `numpy_nn`. The commands must be executed from the repository root. The development installation includes all optional dependencies and enables editable installation. For users interested in reproducing the project's results, I recommend the **All examples** installation.

## Quick start

The following example demonstrates how to build, train and evaluate a neural network on the XOR dataset using only the core installation.

```python
import numpy as np

from numpy_nn.activations import Tanh
from numpy_nn.data import split_indices
from numpy_nn.datasets import make_xor
from numpy_nn.layers import Dense
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.metrics import accuracy
from numpy_nn.optimizers import SGD
from numpy_nn.sequential import Sequential
from numpy_nn.training import train

x, y = make_xor(n_samples=400, noise=0.1, rng=np.random.default_rng(0))
train_indices, _, test_indices = split_indices(
    n_samples=len(x), val_fraction=0.2, test_fraction=0.2, rng=np.random.default_rng(1)
)

rng_init = np.random.default_rng(2)
model = Sequential([Dense(2, 8, rng_init), Tanh(), Dense(8, 2, rng_init)])

train(
    model=model,
    loss=SoftmaxCrossEntropy(),
    optimizer=SGD(lr=0.1),
    x=x[train_indices],
    y=y[train_indices],
    epochs=300,
    batch_size=15,
    rng=np.random.default_rng(3),
)

logits = model.forward(x[test_indices])
print(f"Test accuracy: {accuracy(logits, y[test_indices]):.2%}")
```
**Expected output**

```text
Test accuracy: 100.00%
```

## Mathematical foundations

### Forward propagation

Each dense layer performs the following affine transformation.

$$
Z = XW + 1_Nb^T
$$

Here, $Z$ is the output matrix, $X$ is the input matrix, $W$ is the weight matrix, $b$ is the bias vector and $1_N$ is a column vector of $N$ ones. Multiplication by $1_N$ replicates the transposed bias vector across all observations.

Nonlinear activation functions such as ReLU, sigmoid and hyperbolic tangent are applied element-wise to the output of a dense layer, enabling the network to learn nonlinear relationships such as those present in the XOR problem.

$$
A = f(Z)
$$

Here, $A$ is the activated output of the dense layer.

### Backpropagation

Let $G = \frac{\partial L}{\partial Z}$ denote the gradient of the loss with respect to the pre-activation matrix. By applying the chain rule, I obtained the following gradients.

$$
\begin{aligned}
\frac{\partial L}{\partial W} &= X^T G \\
\frac{\partial L}{\partial b} &= G^T 1_N \\
\frac{\partial L}{\partial X} &= GW^T
\end{aligned}
$$

The optimizer uses the weight and bias gradients to update the network parameters, while the input gradient allows backpropagation to continue through previous layers.

Detailed derivations of forward propagation, backpropagation,
loss functions, optimization algorithms and regularization
techniques are available in the
[mathematical documentation](docs/mathematics.md).

## Experiments and results

The neural network was evaluated on synthetic and real datasets across different experiments. Detailed methodology, configurations, results and conclusions are available in the [experimental documentation](docs/experiments.md).

### Classification

The network was evaluated on four classification datasets.

| Dataset | Classes | Test accuracy | Majority baseline |
|---|---:|---:|---:|
| XOR | 2 | 100.00% | 42.50% |
| Gaussian blobs | 3 | 100.00% | 33.33% |
| Breast Cancer | 2 | 96.46% | 62.83% |
| Digits | 10 | 98.05% | 10.03% |

Each result corresponds to a single training run evaluated on its test set. The majority baseline reports the accuracy on the test set of always predicting the most frequent class on the training set.

### Regression

In this experiment, the neural network was trained to approximate the sine function from noisy observations, whose Gaussian noise had a standard deviation of 0.1.

The network achieved the following results.

| Dataset | Training MSE | Validation MSE | Test MSE |
|---|---:|---:|---:|
| Sine regression | 0.012624 | 0.009576 | 0.009272 |

![Sine regression](docs/images/regression.png)
*Neural network predictions compared with the underlying
sine function and noisy training observations.*

### Optimizer comparison

Four optimizer configurations were compared on the Digits dataset. Each configuration was evaluated across the same five initialization and shuffling seed pairs. The table reports the mean results across the five runs for each configuration.

| Optimizer | Final validation loss | Best validation loss | Final validation accuracy |
|---|---:|---:|---:|
| SGD | 0.1287 | 0.1231 | 96.82% |
| SGD with momentum | 0.1294 | 0.1238 | 96.82% |
| Adam | 0.1810 | 0.1128 | 96.99% |
| AdamW | 0.1757 | 0.1123 | 96.99% |


### Regularization

Three L2 coefficients were compared on overlapping Gaussian blobs. Each configuration was evaluated in a single run, keeping the random seeds and all other hyperparameters fixed. The configurations achieved the following results.

| L2 coefficient | Final training loss | Final validation loss | Final validation accuracy |
|---|---:|---:|---:|
| 0 | 0.055619 | 1.383161 | 85% |
| 0.001 | 0.076236 | 1.188403 | 85% |
| 0.01 | 0.159534 | 0.461488 | 85% |

![L2 regularization comparison](docs/images/regularization_comparison.png)
*Decision boundaries and learning curves for different L2 coefficients.*

## Project structure and usage

### Project structure

| Directory | Responsibility |
|---|---|
| [`src/numpy_nn/`](src/numpy_nn/) | Neural network implementation |
| [`examples/`](examples/) | Executable experiments and shared experiment utilities |
| [`tests/`](tests/) | Automated tests and numerical gradient verification |
| [`docs/`](docs/) | Mathematical foundations and experimental documentation |
| [`.github/workflows/`](.github/workflows/) | Continuous integration workflows |

### Running experiments

The following commands should be executed from the repository root after installing the dependencies using the **All examples** installation.

#### Individual experiments
```bash
python examples/train_xor.py
python examples/train_blobs.py
python examples/train_breast_cancer.py
python examples/train_digits.py
python examples/train_regression.py
```

#### Experimental comparisons
```bash
# Compare optimizers using a single seed pair and generate validation curves
python examples/compare_optimizers.py

# Compare optimizers across five seed pairs and report aggregate statistics
python examples/compare_across_seeds.py

# Compare three L2 coefficients using overlapping Gaussian blobs
python examples/investigate_regularization.py
```

Generated figures are saved in the local `figures` directory, which is created automatically when needed. The figures used in the documentation are stored in [`docs/images/`](docs/images/).

## Testing and continuous integration

### Testing

The automated test suite covers:

- Individual components and their mathematical correctness.
- Numerical gradient verification using central finite differences.
- End-to-end training.
- Input validation and numerical stability.
- Reproducibility using fixed random seeds.

After installing the development dependencies, run the test suite from the repository root.

```bash
python -m pytest
```

### Continuous integration

GitHub Actions runs the following checks automatically on pushes and pull requests.

| Job | Responsibility |
|---|---|
| Lint | Ruff linting and formatting checks |
| Test | Automated tests on Python 3.10 through 3.14 |
| Smoke | Verify that a small network can train with only NumPy installed |

The continuous integration workflow is defined in [ci.yml](.github/workflows/ci.yml).

## Limitations and future work

### Current limitations

The framework supports only sequential networks with fully connected layers and runs on the CPU using NumPy. Manual differentiation requires an explicit backward implementation for each new layer.

Model serialization and early stopping are currently unsupported, and the framework has been evaluated only on relatively small datasets.

The limitations of the experimental methodology are discussed
in the [experimental documentation](docs/experiments.md#7-limitations).

### Future work

I would like to introduce the following extensions in the future.

| Extension | Purpose |
|---|---|
| Xavier and He initialization | Adapt initialization to different activation functions |
| Early stopping | Reduce overfitting by monitoring validation performance |
| Dropout | Introduce an additional regularization technique |
| Learning rate scheduling | Adapt the learning rate throughout training |
| Model serialization | Save and restore trained models |

## AI assistance

I manually implemented the neural network core, derived the gradients used in backpropagation and conducted the experiments.

I used AI tools to discuss mathematical concepts and design decisions, review code, assist with debugging and improve the documentation. The automated test suite was generated using AI.

## License

This project is licensed under the [MIT License](LICENSE).