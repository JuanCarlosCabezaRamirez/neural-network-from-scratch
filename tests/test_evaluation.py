import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from numpy_nn.activations import Tanh
from numpy_nn.evaluation import evaluate
from numpy_nn.layers import Dense
from numpy_nn.losses import MSELoss, SoftmaxCrossEntropy
from numpy_nn.sequential import Sequential


def make_linear_model() -> Sequential:
    layer = Dense(2, 1, rng=np.random.default_rng(0))
    layer.weights[...] = np.array([[1.0], [2.0]])
    layer.biases[...] = np.array([0.5])
    return Sequential([layer])


def make_zero_model() -> Sequential:
    layer = Dense(2, 2, rng=np.random.default_rng(0))
    layer.weights[...] = 0.0
    layer.biases[...] = 0.0
    return Sequential([layer])


X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
Y = np.array([[1.0], [2.0], [5.0]])
LABELS = np.array([0, 1, 1], dtype=np.int64)


def test_known_value_mse():
    value = evaluate(make_linear_model(), MSELoss(), X, Y)
    assert_allclose(value, 11 / 12, rtol=1e-12)


def test_known_value_cross_entropy():
    value = evaluate(make_zero_model(), SoftmaxCrossEntropy(), X, LABELS)
    assert_allclose(value, np.log(2), rtol=1e-12)


def test_equals_manual_composition():
    rng = np.random.default_rng(1)
    model = Sequential([Dense(2, 4, rng=rng), Tanh(), Dense(4, 2, rng=rng)])
    expected = SoftmaxCrossEntropy().forward(model.forward(X), LABELS)
    assert evaluate(model, SoftmaxCrossEntropy(), X, LABELS) == expected


def test_returns_python_float():
    value = evaluate(make_linear_model(), MSELoss(), X, Y)
    # np.float64 is a subclass of float, so isinstance would not detect it
    assert type(value) is float


def test_is_repeatable():
    model = make_linear_model()
    loss = MSELoss()
    assert evaluate(model, loss, X, Y) == evaluate(model, loss, X, Y)


def test_parameters_unchanged():
    model = make_linear_model()
    before = [p.copy() for p, _ in model.parameters()]
    evaluate(model, MSELoss(), X, Y)
    after = [p for p, _ in model.parameters()]
    for b, a in zip(before, after):
        assert_array_equal(a, b)


def test_inputs_not_mutated():
    x, y = X.copy(), Y.copy()
    evaluate(make_linear_model(), MSELoss(), x, y)
    assert_array_equal(x, X)
    assert_array_equal(y, Y)


def test_mse_empty_set_raises():
    with pytest.raises(ValueError):
        evaluate(make_linear_model(), MSELoss(), np.empty((0, 2)), np.empty((0, 1)))


def test_mse_shape_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate(make_linear_model(), MSELoss(), X, np.zeros((3, 2)))


def test_cross_entropy_wrong_label_length_raises():
    with pytest.raises(ValueError):
        evaluate(
            make_zero_model(),
            SoftmaxCrossEntropy(),
            X,
            np.array([0, 1], dtype=np.int64),
        )
