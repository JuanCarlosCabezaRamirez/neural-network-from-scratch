import numpy as np
import pytest
from gradcheck import numerical_gradient
from numpy.testing import assert_allclose

from numpy_nn.activations import Tanh
from numpy_nn.layers import Dense
from numpy_nn.losses import MSELoss, SoftmaxCrossEntropy
from numpy_nn.optimizers import SGD, AdamW
from numpy_nn.sequential import Sequential
from numpy_nn.training import _apply_l2, train


def _network():
    rng = np.random.default_rng(0)
    return Sequential([Dense(3, 4, rng), Tanh(), Dense(4, 2, rng)])


def _data():
    rng = np.random.default_rng(1)
    return rng.normal(size=(6, 3)), rng.integers(0, 2, size=6)


def _train_one_step(l2):
    model = _network()
    x, y = _data()
    history = train(
        model,
        SoftmaxCrossEntropy(),
        SGD(lr=0.1),
        x,
        y,
        epochs=1,
        batch_size=6,
        rng=np.random.default_rng(2),
        l2=l2,
    )
    return model, history


@pytest.mark.parametrize("l2", [-0.1, np.nan, np.inf])
def test_invalid_l2_raises(l2):
    with pytest.raises(ValueError):
        _train_one_step(l2)


def test_apply_l2_known_values():
    w, b = np.array([[1.0, 2.0]]), np.array([1.0])
    grad_w, grad_b = np.array([[3.0, 4.0]]), np.array([5.0])
    (new_w, new_grad_w), (new_b, new_grad_b) = _apply_l2(
        [(w, grad_w), (b, grad_b)], 0.5
    )
    assert new_w is w and new_b is b
    assert_allclose(new_grad_w, [[3.5, 5.0]])
    assert_allclose(new_grad_b, [5.0])
    assert_allclose(grad_w, [[3.0, 4.0]])


def test_apply_l2_keeps_missing_gradient():
    assert _apply_l2([(np.ones((2, 2)), None)], 0.5)[0][1] is None


def test_l2_gradient_matches_finite_differences():
    model, loss, l2 = _network(), SoftmaxCrossEntropy(), 0.5
    x, y = _data()
    loss.forward(model.forward(x), y)
    model.backward(loss.backward())
    pairs = _apply_l2(model.parameters(), l2)

    def objective(*_):  # the arrays are perturbed in place
        penalty = sum(np.sum(p**2) for p, _ in model.parameters() if p.ndim > 1)
        return loss.forward(model.forward(x), y) + 0.5 * l2 * penalty

    for parameter, grad in pairs:
        numerical = numerical_gradient(objective, parameter)
        assert_allclose(grad, numerical, rtol=1e-6, atol=1e-8)


def test_train_applies_l2_to_weights_only():
    initial = [p.copy() for p, _ in _network().parameters()]
    plain, plain_history = _train_one_step(0.0)
    regularized, regularized_history = _train_one_step(0.5)

    for start, (p, g), (p_l2, g_l2) in zip(
        initial, plain.parameters(), regularized.parameters()
    ):
        shrink = 0.1 * 0.5 * start if start.ndim > 1 else 0.0
        assert_allclose(p_l2, p - shrink)
        assert_allclose(g_l2, g)  # layer gradients exclude the penalty

    # One batch: the loss is measured before the update, without the penalty.
    assert_allclose(regularized_history.train_loss, plain_history.train_loss)


@pytest.mark.parametrize(
    "l2, weight_decay, expected_weight",
    [
        (0.0, 0.0, 2.0),
        (0.5, 0.0, 1.95),
        (0.0, 0.5, 1.90),
        (0.5, 0.5, 1.85),
    ],
)
def test_l2_and_adamw_decay_have_different_effects(l2, weight_decay, expected_weight):
    layer = Dense(1, 1, rng=np.random.default_rng(0))
    layer.weights.fill(2.0)
    model = Sequential([layer])

    optimizer = AdamW(
        lr=0.1,
        eps=1.0,
        weight_decay=weight_decay,
    )

    x = np.zeros((1, 1))
    y = np.zeros((1, 1))

    history = train(
        model,
        MSELoss(),
        optimizer,
        x,
        y,
        epochs=1,
        batch_size=1,
        rng=np.random.default_rng(1),
        x_val=x,
        y_val=y,
        l2=l2,
    )

    assert_allclose(layer.weights, [[expected_weight]])
    assert_allclose(layer.biases, [0.0])
    assert_allclose(layer.grad_weights, [[0.0]])
    assert_allclose(history.train_loss, [0.0])
    assert_allclose(history.val_loss, [0.0])
