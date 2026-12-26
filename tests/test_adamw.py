import weakref

import numpy as np
import pytest
from numpy.testing import assert_allclose

from numpy_nn.optimizers import AdamW

# Hand-computed for w0 = 1, lr = 0.1, gradients 2 then -1.
DELTA = 0.1 * (0.08 / 0.19) / np.sqrt(0.004996 / 0.001999)
FIRST, SECOND = 0.9, 0.9 - DELTA


@pytest.mark.parametrize(
    "name, value",
    [
        (name, value)
        for name, values in {
            "lr": [0.0, -0.1, np.nan, np.inf],
            "eps": [0.0, -1e-8, np.nan, np.inf],
            "beta1": [-0.1, 1.0, np.nan],
            "beta2": [-0.1, 1.0, np.nan],
            "weight_decay": [-0.1, 10.0, np.nan, np.inf],
        }.items()
        for value in values
    ],
)
def test_invalid_arguments_raise(name, value):
    with pytest.raises(ValueError):
        AdamW(**{"lr": 0.1, name: value})


@pytest.mark.parametrize(
    "shape, weight_decay, first, second",
    [
        ((1,), 0.0, FIRST, SECOND),
        ((1, 1), 0.0, FIRST, SECOND),
        ((1, 1), 0.5, 0.85, 0.8075 - DELTA),
        ((1,), 0.5, FIRST, SECOND),  # 1D (bias): never decayed
    ],
)
def test_known_values(shape, weight_decay, first, second):
    w = np.ones(shape)
    optimizer = AdamW(lr=0.1, weight_decay=weight_decay)
    optimizer.step([(w, np.full(shape, 2.0))])
    assert_allclose(w, np.full(shape, first))
    optimizer.step([(w, np.full(shape, -1.0))])
    assert_allclose(w, np.full(shape, second))


def test_zero_gradient_decays_only_weights():
    weights, biases = np.full((2, 3), 2.0), np.full(3, 2.0)
    AdamW(lr=0.1, weight_decay=0.5).step(
        [(weights, np.zeros((2, 3))), (biases, np.zeros(3))]
    )
    assert_allclose(weights, np.full((2, 3), 1.9))
    assert_allclose(biases, np.full(3, 2.0))


def test_first_step_ignores_gradient_scale():
    small, large = np.ones(2), np.ones(2)
    grad = np.array([2.0, -3.0])
    AdamW(lr=0.1).step([(small, grad)])
    AdamW(lr=0.1).step([(large, 1000 * grad)])
    assert_allclose(small, [0.9, 1.1])
    assert_allclose(large, [0.9, 1.1])


def test_state_follows_parameter_when_order_changes():
    a, b = np.ones(2), np.ones(2)
    grad_a, grad_b = np.full(2, 1.0), np.full(2, -2.0)
    optimizer = AdamW(lr=0.1)
    optimizer.step([(a, grad_a), (b, grad_b)])
    optimizer.step([(b, grad_b), (a, grad_a)])
    assert_allclose(a, [0.8, 0.8])
    assert_allclose(b, [1.2, 1.2])


def test_new_parameter_has_its_own_step_count():
    old, new = np.ones(1), np.ones(1)
    optimizer = AdamW(lr=0.1)
    optimizer.step([(old, np.array([2.0]))])
    optimizer.step([(new, np.array([2.0]))])
    assert_allclose(new, [FIRST])


def test_gradients_are_not_modified():
    w = np.ones((2, 2))
    grad = np.full((2, 2), 2.0)
    AdamW(lr=0.1, weight_decay=0.5).step([(w, grad)])
    assert_allclose(grad, np.full((2, 2), 2.0))


@pytest.mark.parametrize(
    "bad_grad, error", [(None, RuntimeError), (np.ones(2), ValueError)]
)
def test_failed_step_keeps_parameters_and_state(bad_grad, error):
    w, other = np.array([1.0]), np.array([1.0])
    optimizer = AdamW(lr=0.1)
    optimizer.step([(w, np.array([2.0]))])
    with pytest.raises(error):
        optimizer.step([(w, np.array([5.0])), (other, bad_grad)])
    assert_allclose(w, [FIRST])
    assert_allclose(other, [1.0])
    optimizer.step([(w, np.array([-1.0]))])
    assert_allclose(w, [SECOND])


def test_optimizer_keeps_parameters_alive():
    optimizer = AdamW(lr=0.1)
    w = np.ones(3)
    reference = weakref.ref(w)
    optimizer.step([(w, np.ones(3))])
    del w
    assert reference() is not None
