import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_digits

from numpy_nn.datasets import load_breast_cancer_xy, load_digits_xy

LOADERS = [load_breast_cancer_xy, load_digits_xy]


@pytest.mark.parametrize(
    "loader, n_samples, n_features, n_classes",
    [(load_breast_cancer_xy, 569, 30, 2), (load_digits_xy, 1797, 64, 10)],
)
def test_loader_shapes_dtypes_and_classes(loader, n_samples, n_features, n_classes):
    x, y = loader()

    assert x.shape == (n_samples, n_features)
    assert y.shape == (n_samples,)
    assert x.dtype == np.float64
    assert y.dtype == np.int64
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(np.unique(y), np.arange(n_classes))


def test_breast_cancer_class_counts():
    _, y = load_breast_cancer_xy()

    np.testing.assert_array_equal(np.bincount(y), [212, 357])


def test_digits_are_raw_pixel_values():
    x, _ = load_digits_xy()

    assert x.min() == 0.0
    assert x.max() == 16.0


@pytest.mark.parametrize("loader", LOADERS)
def test_loader_returns_independent_arrays(loader):
    x_first, y_first = loader()
    x_expected, y_expected = x_first.copy(), y_first.copy()
    x_first[:] = -1.0
    y_first[:] = -1

    x_second, y_second = loader()

    np.testing.assert_array_equal(x_second, x_expected)
    np.testing.assert_array_equal(y_second, y_expected)


@pytest.mark.parametrize(
    "loader, source",
    [
        (load_breast_cancer_xy, load_breast_cancer),
        (load_digits_xy, load_digits),
    ],
)
def test_loaders_preserve_source_rows_and_labels(loader, source):
    x_expected, y_expected = source(return_X_y=True)
    x, y = loader()

    np.testing.assert_array_equal(x, x_expected)
    np.testing.assert_array_equal(y, y_expected)
