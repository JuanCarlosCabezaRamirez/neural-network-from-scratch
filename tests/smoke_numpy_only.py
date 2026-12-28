from importlib.util import find_spec

import numpy as np

from numpy_nn.activations import Tanh
from numpy_nn.datasets import make_xor
from numpy_nn.layers import Dense
from numpy_nn.losses import SoftmaxCrossEntropy
from numpy_nn.optimizers import SGD
from numpy_nn.sequential import Sequential
from numpy_nn.training import train

assert find_spec("matplotlib") is None
assert find_spec("sklearn") is None

rng = np.random.default_rng(0)
x, y = make_xor(4, noise=0.0, rng=rng)
model = Sequential([Dense(2, 4, rng), Tanh(), Dense(4, 2, rng)])

history = train(
    model, SoftmaxCrossEntropy(), SGD(lr=0.01), x, y, epochs=1, batch_size=4, rng=rng
)

assert len(history.train_loss) == 1
assert np.isfinite(history.train_loss[0])
