import numpy as np
import pytest
from matplotlib.figure import Figure

from numpy_nn.plotting import plot_confusion_matrix


def test_plot_shows_matrix_counts_and_axis_labels():
    matrix = np.array([[5, 1], [2, 7]])

    figure = plot_confusion_matrix(matrix)

    assert isinstance(figure, Figure)
    axes = figure.axes[0]
    np.testing.assert_array_equal(axes.images[0].get_array(), matrix)
    written = {(t.get_position(), t.get_text()) for t in axes.texts}
    # Positions are (column, row).
    assert written == {((0, 0), "5"), ((1, 0), "1"), ((0, 1), "2"), ((1, 1), "7")}
    assert "predicted" in axes.get_xlabel().lower()
    assert "true" in axes.get_ylabel().lower()


def test_confusion_matrix_custom_title():
    matrix = np.array([[5, 1], [2, 7]])
    figure = plot_confusion_matrix(matrix, title="Test predictions")

    assert figure.get_suptitle() == "Test predictions"


def test_confusion_matrix_rejects_empty_matrix():
    with pytest.raises(ValueError, match="non-empty"):
        plot_confusion_matrix(np.empty((0, 0), dtype=np.int64))


@pytest.mark.parametrize("matrix", [np.zeros(3), np.zeros((2, 3))])
def test_plot_rejects_non_square_matrix(matrix):
    with pytest.raises(ValueError):
        plot_confusion_matrix(matrix)


def test_multiclass_plot_includes_zeros_and_class_ticks():
    matrix = np.array([[4, 0, 1], [2, 5, 0], [0, 3, 6]])
    ax = plot_confusion_matrix(matrix).axes[0]

    np.testing.assert_array_equal(ax.get_xticks(), [0, 1, 2])
    np.testing.assert_array_equal(ax.get_yticks(), [0, 1, 2])
    assert len(ax.texts) == matrix.size
    written = {text.get_position(): text.get_text() for text in ax.texts}
    for (row, col), count in np.ndenumerate(matrix):
        assert written[col, row] == str(count)
