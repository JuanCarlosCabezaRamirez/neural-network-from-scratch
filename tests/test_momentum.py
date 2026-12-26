import weakref

import numpy as np
import pytest
from numpy.testing import assert_allclose

from numpy_nn.optimizers import SGD


@pytest.mark.parametrize("momentum", [-0.1, 1.0, 1.5, np.nan, np.inf, -np.inf])
def test_invalid_momentum_raises(momentum):
    with pytest.raises(ValueError):
        SGD(lr=0.1, momentum=momentum)


@pytest.mark.parametrize(
    "momentum, expected", [(0.0, [0.8, 0.6, 0.8]), (0.9, [0.8, 0.42, 0.278])]
)
def test_known_values(momentum, expected):
    w = np.array([1.0])
    optimizer = SGD(lr=0.1, momentum=momentum)
    for g, value in zip([2.0, 2.0, -2.0], expected):
        optimizer.step([(w, np.array([g]))])
        assert_allclose(w, [value])


def test_velocity_follows_parameter_when_order_changes():
    a, b = np.ones(2), np.ones(2)
    grad_a, grad_b = np.full(2, 1.0), np.full(2, -2.0)
    optimizer = SGD(lr=0.1, momentum=0.5)
    optimizer.step([(a, grad_a), (b, grad_b)])
    optimizer.step([(b, grad_b), (a, grad_a)])
    assert_allclose(a, [0.75, 0.75])
    assert_allclose(b, [1.5, 1.5])


def test_momentum_does_not_modify_gradients():
    w = np.ones(3)
    first, second = np.full(3, 2.0), np.full(3, -1.0)
    optimizer = SGD(lr=0.1, momentum=0.9)
    optimizer.step([(w, first)])
    optimizer.step([(w, second)])
    assert_allclose(first, np.full(3, 2.0))
    assert_allclose(second, np.full(3, -1.0))


@pytest.mark.parametrize(
    "bad_grad, error", [(None, RuntimeError), (np.ones(2), ValueError)]
)
def test_failed_step_keeps_parameters_and_velocity(bad_grad, error):
    w, other = np.array([1.0]), np.array([1.0])
    grad = np.array([2.0])
    optimizer = SGD(lr=0.1, momentum=0.9)
    optimizer.step([(w, grad)])
    with pytest.raises(error):
        optimizer.step([(w, grad), (other, bad_grad)])
    assert_allclose(w, [0.8])
    assert_allclose(other, [1.0])
    optimizer.step([(w, grad)])
    assert_allclose(w, [0.42])


def test_optimizer_keeps_parameters_alive():
    optimizer = SGD(lr=0.1, momentum=0.9)
    w = np.ones(3)
    reference = weakref.ref(w)
    optimizer.step([(w, np.ones(3))])
    del w
    assert reference() is not None
