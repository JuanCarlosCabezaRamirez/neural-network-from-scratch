import numpy as np
import pytest
from numpy.testing import assert_allclose

from numpy_nn.preprocessing import Standardizer


def make_data():
    rng = np.random.default_rng(0)
    return rng.normal(loc=[5.0, -100.0, 0.0], scale=[0.1, 50.0, 3.0], size=(60, 3))


def test_known_values():
    x = np.array([[1.0, 10.0], [3.0, 30.0]])
    scaler = Standardizer().fit(x)

    assert_allclose(scaler.mean, [2.0, 20.0])
    assert_allclose(scaler.scale, [1.0, 10.0])
    assert_allclose(scaler.transform(x), [[-1.0, -1.0], [1.0, 1.0]])


def test_training_data_gets_zero_mean_and_unit_std():
    x = make_data()
    z = Standardizer().fit(x).transform(x)

    assert_allclose(z.mean(axis=0), 0.0, atol=1e-10)
    assert_allclose(z.std(axis=0), 1.0)


def test_transform_uses_training_statistics_only():
    scaler = Standardizer().fit(np.array([[0.0], [2.0]]))

    assert_allclose(scaler.transform(np.array([[5.0], [7.0]])), [[4.0], [6.0]])
    assert_allclose(scaler.mean, [1.0])
    assert_allclose(scaler.scale, [1.0])


@pytest.mark.parametrize("value", [0.0, 0.1, 1234.567])
def test_constant_feature(value):
    x = np.column_stack([np.full(7, value), np.arange(7.0)])
    scaler = Standardizer().fit(x)
    z = scaler.transform(x)

    assert scaler.scale[0] == 1.0
    assert_allclose(z[:, 0], 0.0, atol=1e-12)
    assert np.isfinite(z).all()


def test_integer_input():
    x = np.array([[0], [1]])

    assert_allclose(Standardizer().fit(x).transform(x), [[-1.0], [1.0]])


def test_inputs_are_not_modified():
    x = make_data()
    original = x.copy()

    Standardizer().fit(x).transform(x)

    np.testing.assert_array_equal(x, original)


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError):
        Standardizer().transform(np.ones((2, 2)))


@pytest.mark.parametrize("x", [np.ones(3), np.ones((0, 3)), np.ones((3, 0))])
def test_fit_rejects_bad_shapes(x):
    with pytest.raises(ValueError):
        Standardizer().fit(x)


@pytest.mark.parametrize("x", [np.ones(3), np.ones((4, 1)), np.ones((4, 4))])
def test_transform_rejects_bad_shapes(x):
    scaler = Standardizer().fit(make_data())

    with pytest.raises(ValueError):
        scaler.transform(x)


def test_transform_feature_constant_only_during_training():
    train = np.array([[5.0, 0.0], [5.0, 4.0]])
    val = np.array([[7.0, 6.0], [5.0, 2.0], [4.0, 0.0]])
    scaler = Standardizer().fit(train)

    z = scaler.transform(val)

    assert_allclose(z, [[2.0, 2.0], [0.0, 0.0], [-1.0, -1.0]])
    assert_allclose(scaler.mean, [5.0, 2.0])
    assert_allclose(scaler.scale, [1.0, 2.0])
