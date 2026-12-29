from copy import deepcopy

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.testing import assert_allclose, assert_array_equal

from numpy_nn.activations import Tanh
from numpy_nn.layers import Dense
from numpy_nn.plotting import (
    decision_grid,
    plot_boundary_loss_comparison,
    plot_decision_boundary,
    plot_history,
    plot_regression,
    plot_validation_comparison,
)
from numpy_nn.sequential import Sequential
from numpy_nn.training import History

# Points with x0 in [-1, 3] and x1 in [-2, 4]
POINTS = np.array([[-1.0, -2.0], [3.0, 1.0], [0.5, 4.0]])
SPLIT_ON_X0 = [[-1.0, 1.0], [0.0, 0.0]]  # class 1 exactly when x0 > 0
SPLIT_ON_X1 = [[0.0, 0.0], [-1.0, 1.0]]  # class 1 exactly when x1 > 0

X = np.array([[-1.0, -1.0], [2.0, 1.0], [1.0, -2.0], [-2.0, 2.0]])
Y = np.array([0, 1, 1, 0], dtype=np.int64)


def linear_model(weights) -> Sequential:
    layer = Dense(2, 2, rng=np.random.default_rng(0))
    layer.weights[...] = np.array(weights, dtype=np.float64)
    layer.biases[...] = 0.0
    return Sequential([layer])


def params_of(model: Sequential):
    return [p.copy() for p, _ in model.parameters()]


def lines_by_label(ax) -> dict:
    return {line.get_label(): line.get_ydata() for line in ax.lines}


def full_history() -> History:
    return History(
        train_loss=[1.0, 0.5, 0.25],
        train_metric=[0.5, 0.7, 0.9],
        val_loss=[1.2, 0.8, 0.9],
        val_metric=[0.4, 0.6, 0.7],
    )


def boundary_results() -> dict[str, tuple[Sequential, History]]:
    return {
        "Vertical": (linear_model(SPLIT_ON_X0), full_history()),
        "Horizontal": (
            linear_model(SPLIT_ON_X1),
            History(train_loss=[0.6, 0.3], val_loss=[0.7, 0.5]),
        ),
    }


# ------------------------------------------------------------- decision_grid


def test_grid_shapes_and_dtype():
    xx, yy, classes = decision_grid(
        linear_model(SPLIT_ON_X0), POINTS, resolution=30, margin=0.5
    )
    assert xx.shape == yy.shape == classes.shape == (30, 30)
    assert np.issubdtype(classes.dtype, np.integer)


def test_grid_covers_data_plus_margin():
    xx, yy, _ = decision_grid(
        linear_model(SPLIT_ON_X0), POINTS, resolution=30, margin=0.5
    )
    assert_allclose([xx.min(), xx.max()], [-1.5, 3.5])
    assert_allclose([yy.min(), yy.max()], [-2.5, 4.5])


def test_grid_orientation():
    # xx must vary along columns and yy along rows, both increasing.
    xx, yy, _ = decision_grid(
        linear_model(SPLIT_ON_X0), POINTS, resolution=30, margin=0.5
    )
    assert np.all(xx == xx[0])
    assert np.all(yy == yy[:, :1])
    assert np.all(np.diff(xx[0]) > 0)
    assert np.all(np.diff(yy[:, 0]) > 0)


def test_regions_follow_x0_boundary():
    xx, _, classes = decision_grid(
        linear_model(SPLIT_ON_X0), POINTS, resolution=30, margin=0.5
    )
    away_from_boundary = np.abs(xx) > 1e-9  # a tie at exactly 0 goes to class 0
    assert_array_equal(
        classes[away_from_boundary], (xx > 0)[away_from_boundary].astype(int)
    )


def test_regions_follow_x1_boundary():
    # Checks that feature 1 is the vertical axis (the column order of the points)
    _, yy, classes = decision_grid(
        linear_model(SPLIT_ON_X1), POINTS, resolution=30, margin=0.5
    )
    away_from_boundary = np.abs(yy) > 1e-9
    assert_array_equal(
        classes[away_from_boundary], (yy > 0)[away_from_boundary].astype(int)
    )


def test_grid_cells_match_pointwise_forward_pass():
    # Independent of any linear structure: every sampled cell must equal the
    # prediction for that single point.
    rng = np.random.default_rng(3)
    model = Sequential([Dense(2, 6, rng=rng), Tanh(), Dense(6, 3, rng=rng)])
    xx, yy, classes = decision_grid(model, POINTS, resolution=20, margin=1.0)
    for i, j in [(0, 0), (3, 17), (19, 5), (10, 10), (19, 19)]:
        point = np.array([[xx[i, j], yy[i, j]]])
        assert classes[i, j] == np.argmax(model.forward(point), axis=1)[0]


def test_grid_does_not_change_model_or_input():
    model = linear_model(SPLIT_ON_X0)
    before = params_of(model)
    points = POINTS.copy()
    decision_grid(model, points, resolution=10)
    assert_array_equal(points, POINTS)
    for b, a in zip(before, params_of(model)):
        assert_array_equal(a, b)


@pytest.mark.parametrize(
    "x, resolution, margin",
    [
        (np.zeros(5), 10, 0.5),  # not 2D
        (np.zeros((5, 3)), 10, 0.5),  # not 2 columns
        (np.empty((0, 2)), 10, 0.5),  # no points
        (np.zeros((5, 2)), 1, 0.5),  # resolution too small
        (np.zeros((5, 2)), 10, -0.1),  # negative margin
    ],
)
def test_grid_invalid_arguments_raise(x, resolution, margin):
    with pytest.raises(ValueError):
        decision_grid(linear_model(SPLIT_ON_X0), x, resolution, margin)


# -------------------------------------------------------------- plot_history


def test_full_history_has_two_panels():
    fig = plot_history(full_history())
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2


def test_history_custom_title_and_labels():
    fig = plot_history(
        full_history(),
        title="Training history",
        loss_label="Cross-entropy",
        metric_label="Accuracy",
    )
    assert fig.get_suptitle() == "Training history"
    assert fig.axes[0].get_ylabel() == "Cross-entropy"
    assert fig.axes[1].get_ylabel() == "Accuracy"


def test_loss_panel_matches_history():
    h = full_history()
    lines = lines_by_label(plot_history(h).axes[0])
    assert set(lines) == {"Training", "Validation"}
    assert_array_equal(lines["Training"], h.train_loss)
    assert_array_equal(lines["Validation"], h.val_loss)


def test_metric_panel_matches_history():
    h = full_history()
    lines = lines_by_label(plot_history(h).axes[1])
    assert set(lines) == {"Training", "Validation"}
    assert_array_equal(lines["Training"], h.train_metric)
    assert_array_equal(lines["Validation"], h.val_metric)


def test_x_axis_is_epochs_starting_at_one():
    fig = plot_history(full_history())
    for ax in fig.axes:
        for line in ax.lines:
            assert_array_equal(line.get_xdata(), [1, 2, 3])


def test_only_train_loss_gives_one_panel_one_line():
    fig = plot_history(History(train_loss=[1.0, 0.5]))
    assert len(fig.axes) == 1
    assert set(lines_by_label(fig.axes[0])) == {"Training"}


def test_validation_loss_without_metrics_gives_one_panel_two_lines():
    fig = plot_history(History(train_loss=[1.0, 0.5], val_loss=[1.1, 0.7]))
    assert len(fig.axes) == 1
    assert set(lines_by_label(fig.axes[0])) == {"Training", "Validation"}


def test_train_metric_without_validation_gives_train_line_in_metric_panel():
    fig = plot_history(History(train_loss=[1.0, 0.5], train_metric=[0.6, 0.8]))
    assert len(fig.axes) == 2
    assert set(lines_by_label(fig.axes[1])) == {"Training"}


def test_empty_history_raises():
    with pytest.raises(ValueError):
        plot_history(History())


def test_mismatched_history_lengths_raise():
    with pytest.raises(ValueError):
        plot_history(History(train_loss=[1.0, 0.5, 0.25], val_loss=[1.0, 0.5]))


def test_history_figure_can_be_saved(tmp_path):
    path = tmp_path / "history.png"
    plot_history(full_history()).savefig(path)
    assert path.stat().st_size > 0


def test_history_shows_legend_on_each_panel():
    fig = plot_history(full_history())

    for ax in fig.axes:
        legend = ax.get_legend()
        assert legend is not None
        assert legend.get_visible()
        assert [text.get_text() for text in legend.get_texts()] == [
            "Training",
            "Validation",
        ]


# ------------------------------------------------------ plot_decision_boundary


def test_boundary_returns_figure_with_one_axes():
    fig = plot_decision_boundary(linear_model(SPLIT_ON_X0), X, Y, resolution=30)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1


def test_boundary_legend_has_one_entry_per_class():
    fig = plot_decision_boundary(linear_model(SPLIT_ON_X0), X, Y, resolution=30)
    _, labels = fig.axes[0].get_legend_handles_labels()
    assert labels == ["Class 0", "Class 1"]


def test_boundary_scatter_holds_the_points_of_each_class():
    fig = plot_decision_boundary(linear_model(SPLIT_ON_X0), X, Y, resolution=30)
    handles, _ = fig.axes[0].get_legend_handles_labels()
    for k, handle in enumerate(handles):
        assert_array_equal(np.asarray(handle.get_offsets()), X[Y == k])


def test_boundary_title():
    fig = plot_decision_boundary(
        linear_model(SPLIT_ON_X0), X, Y, title="my title", resolution=30
    )
    assert fig.axes[0].get_title() == "my title"


def test_boundary_does_not_change_model_or_data():
    model = linear_model(SPLIT_ON_X0)
    before = params_of(model)
    x, y = X.copy(), Y.copy()
    plot_decision_boundary(model, x, y, resolution=30)
    assert_array_equal(x, X)
    assert_array_equal(y, Y)
    for b, a in zip(before, params_of(model)):
        assert_array_equal(a, b)


def test_boundary_label_length_mismatch_raises():
    with pytest.raises(ValueError):
        plot_decision_boundary(linear_model(SPLIT_ON_X0), X, Y[:-1])


def test_boundary_figure_can_be_saved(tmp_path):
    path = tmp_path / "boundary.png"
    plot_decision_boundary(linear_model(SPLIT_ON_X0), X, Y, resolution=30).savefig(path)
    assert path.stat().st_size > 0


def test_boundary_shows_class_legend():
    fig = plot_decision_boundary(linear_model(SPLIT_ON_X0), X, Y, resolution=30)
    legend = fig.axes[0].get_legend()

    assert legend is not None
    assert legend.get_visible()
    assert [text.get_text() for text in legend.get_texts()] == [
        "Class 0",
        "Class 1",
    ]


# ------------------------------------------------------------ plot_regression


def test_regression_plots_training_points_and_both_curves():
    x_train = np.array([[-1.0], [1.0]])
    y_train = np.array([[0.8], [1.1]])
    x_grid = np.array([[-1.0], [0.0], [1.0]])
    y_reference = x_grid**2
    y_pred = y_reference + 0.1

    fig = plot_regression(x_train, y_train, x_grid, y_reference, y_pred, title="Fit")

    assert isinstance(fig, Figure)
    (ax,) = fig.axes
    (points,) = ax.collections
    assert_array_equal(points.get_offsets(), np.column_stack((x_train, y_train)))
    assert len(ax.lines) == 2
    for line in ax.lines:
        assert_array_equal(line.get_xdata(), x_grid[:, 0])
    lines = lines_by_label(ax)
    assert_array_equal(lines["Reference function"], y_reference[:, 0])
    assert_array_equal(lines["Model prediction"], y_pred[:, 0])
    assert ax.get_xlabel() == "x"
    assert ax.get_ylabel() == "y"
    assert ax.get_title() == "Fit"
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        "Training observations",
        "Reference function",
        "Model prediction",
    ]


def test_regression_does_not_change_inputs():
    x_train = np.array([[1.0], [-1.0]])
    y_train = np.array([[1.1], [0.8]])
    x_grid = np.array([[0.0], [-1.0], [2.0]])
    y_reference = x_grid**2
    y_pred = y_reference + 0.1
    inputs = (x_train, y_train, x_grid, y_reference, y_pred)
    before = [array.copy() for array in inputs]

    plot_regression(*inputs)

    for array, original in zip(inputs, before):
        assert_array_equal(array, original)


def test_regression_figure_can_be_saved_without_title(tmp_path):
    x = np.array([[0.0], [1.0]])
    fig = plot_regression(x, x, x, x, x)
    assert fig.axes[0].get_title() == ""
    path = tmp_path / "regression.png"
    fig.savefig(path)
    assert path.stat().st_size > 0


def test_regression_rejects_empty_columns():
    empty = np.empty((0, 1))
    with pytest.raises(ValueError):
        plot_regression(empty, empty, empty, empty, empty)


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("shape", [(2,), (2, 1, 1), (2, 2), (3, 1)])
def test_regression_invalid_shape_or_length_raises(index, shape):
    arrays = [np.zeros((2, 1)) for _ in range(5)]
    arrays[index] = np.zeros(shape)
    with pytest.raises(ValueError):
        plot_regression(*arrays)


# ------------------------------------------------- plot_validation_comparison


def test_validation_comparison_plots_each_history_over_its_own_epochs():
    histories = {
        "SGD": full_history(),
        "AdamW": History(val_loss=[0.8, 0.3], val_metric=[0.7, 0.9]),
    }
    loss_ax, metric_ax = plot_validation_comparison(histories).axes

    for ax in (loss_ax, metric_ax):
        assert len(ax.lines) == len(histories)
        assert [t.get_text() for t in ax.get_legend().get_texts()] == list(histories)

    for i, (name, history) in enumerate(histories.items()):
        epochs = np.arange(1, len(history.val_loss) + 1)
        assert loss_ax.lines[i].get_color() == metric_ax.lines[i].get_color()
        for ax, values in (
            (loss_ax, history.val_loss),
            (metric_ax, history.val_metric),
        ):
            line = ax.lines[i]
            assert line.get_label() == name
            assert_array_equal(line.get_xdata(), epochs)
            assert_array_equal(line.get_ydata(), values)


def test_validation_comparison_layout_and_default_labels():
    fig = plot_validation_comparison({"SGD": full_history()})
    assert isinstance(fig, Figure)
    assert fig.get_constrained_layout()
    loss_ax, metric_ax = fig.axes
    assert loss_ax.get_gridspec().get_geometry() == (1, 2)
    assert loss_ax.get_shared_x_axes().joined(loss_ax, metric_ax)
    assert not loss_ax.get_shared_y_axes().joined(loss_ax, metric_ax)
    assert loss_ax.get_ylabel() == "Validation loss"
    assert metric_ax.get_ylabel() == "Validation metric"
    for ax in fig.axes:
        assert ax.get_xlabel() == "Epoch"
        assert ax.get_xscale() == ax.get_yscale() == "linear"
        for gridline in ax.get_xgridlines() + ax.get_ygridlines():
            assert gridline.get_visible()


def test_validation_comparison_custom_title_and_labels():
    fig = plot_validation_comparison(
        {"SGD": full_history()},
        title="Optimizers",
        loss_label="Cross-entropy",
        metric_label="Accuracy",
    )
    assert fig.get_suptitle() == "Optimizers"
    assert fig.axes[0].get_ylabel() == "Cross-entropy"
    assert fig.axes[1].get_ylabel() == "Accuracy"


@pytest.mark.parametrize(
    "histories",
    [
        {},
        {"SGD": History(val_metric=[0.5])},
        {"SGD": History(val_loss=[0.9])},
        {
            "SGD": full_history(),
            "AdamW": History(val_loss=[0.9, 0.8], val_metric=[0.6]),
        },
    ],
)
def test_validation_comparison_rejects_invalid_histories(histories):
    with pytest.raises(ValueError):
        plot_validation_comparison(histories)


def test_validation_comparison_log_loss():
    history = full_history()
    fig = plot_validation_comparison({"SGD": history}, log_loss=True)
    loss_ax, metric_ax = fig.axes

    assert loss_ax.get_yscale() == "log"
    assert metric_ax.get_yscale() == "linear"
    assert_array_equal(loss_ax.lines[0].get_ydata(), history.val_loss)
    assert_array_equal(metric_ax.lines[0].get_ydata(), history.val_metric)


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_validation_comparison_rejects_invalid_log_losses(value):
    history = full_history()
    history.val_loss[1] = value
    with pytest.raises(ValueError):
        plot_validation_comparison({"SGD": history}, log_loss=True)


def test_validation_comparison_does_not_change_histories():
    histories = {
        "SGD": full_history(),
        "AdamW": History(val_loss=[0.8, 0.3], val_metric=[0.7, 0.9]),
    }
    before = deepcopy(histories)

    plot_validation_comparison(histories, log_loss=True)

    assert histories == before


def test_validation_comparison_figure_can_be_saved(tmp_path):
    path = tmp_path / "validation_comparison.png"
    plot_validation_comparison({"SGD": full_history()}).savefig(path)
    assert path.stat().st_size > 0


# ---------------------------------------------- plot_boundary_loss_comparison


def test_boundary_comparison_layout():
    results = boundary_results()
    fig = plot_boundary_loss_comparison(
        results, X, Y, title="Boundaries", resolution=20
    )

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2 * len(results)
    assert fig.axes[0].get_gridspec().get_geometry() == (2, len(results))
    assert fig.get_suptitle() == "Boundaries"
    assert [ax.get_title() for ax in fig.axes[: len(results)]] == list(results)


def test_boundary_comparison_shows_training_points():
    fig = plot_boundary_loss_comparison(boundary_results(), X, Y, resolution=20)

    for ax in fig.axes[:2]:
        handles, labels = ax.get_legend_handles_labels()
        assert labels == ["Class 0", "Class 1"]
        for k, handle in enumerate(handles):
            assert_array_equal(np.asarray(handle.get_offsets()), X[Y == k])


def test_boundary_comparison_uses_correct_models(monkeypatch):
    regions = {}
    original_contourf = Axes.contourf

    def record_contourf(ax, xx, yy, classes, *args, **kwargs):
        regions[ax] = (xx, yy, classes)
        return original_contourf(ax, xx, yy, classes, *args, **kwargs)

    monkeypatch.setattr(Axes, "contourf", record_contourf)
    fig = plot_boundary_loss_comparison(boundary_results(), X, Y, resolution=20)

    xx, _, vertical = regions[fig.axes[0]]
    _, yy, horizontal = regions[fig.axes[1]]
    assert_array_equal(vertical, xx > 0)
    assert_array_equal(horizontal, yy > 0)


def test_boundary_comparison_plots_correct_losses():
    results = boundary_results()
    fig = plot_boundary_loss_comparison(results, X, Y, resolution=20)

    for ax, (_, history) in zip(fig.axes[2:], results.values(), strict=True):
        lines = lines_by_label(ax)
        assert set(lines) == {"Training", "Validation"}
        assert_array_equal(lines["Training"], history.train_loss)
        assert_array_equal(lines["Validation"], history.val_loss)
        epochs = np.arange(1, len(history.train_loss) + 1)
        for line in ax.lines:
            assert_array_equal(line.get_xdata(), epochs)


def test_boundary_comparison_shares_limits():
    fig = plot_boundary_loss_comparison(boundary_results(), X, Y, resolution=20)
    boundary_0, boundary_1, loss_0, loss_1 = fig.axes

    for left, right in ((boundary_0, boundary_1), (loss_0, loss_1)):
        assert left.get_shared_x_axes().joined(left, right)
        assert left.get_shared_y_axes().joined(left, right)
        assert_allclose(left.get_xlim(), right.get_xlim())
        assert_allclose(left.get_ylim(), right.get_ylim())

    assert not boundary_0.get_shared_x_axes().joined(boundary_0, loss_0)
    assert not boundary_0.get_shared_y_axes().joined(boundary_0, loss_0)


def test_boundary_comparison_preserves_inputs():
    results = boundary_results()
    x, y = X.copy(), Y.copy()
    before = {
        name: (params_of(model), deepcopy(history))
        for name, (model, history) in results.items()
    }

    plot_boundary_loss_comparison(results, x, y, resolution=20)

    assert_array_equal(x, X)
    assert_array_equal(y, Y)
    assert results.keys() == before.keys()
    for name, (model, history) in results.items():
        params, original_history = before[name]
        assert history == original_history
        for original, current in zip(params, params_of(model), strict=True):
            assert_array_equal(original, current)


def test_boundary_comparison_can_be_saved(tmp_path):
    path = tmp_path / "boundary_comparison.png"
    fig = plot_boundary_loss_comparison(boundary_results(), X, Y, resolution=20)
    fig.savefig(path)
    assert path.stat().st_size > 0


@pytest.mark.parametrize(
    "results",
    [
        {},
        {"Vertical": (linear_model(SPLIT_ON_X0), History(val_loss=[0.5]))},
        {"Vertical": (linear_model(SPLIT_ON_X0), History(train_loss=[0.6]))},
        {
            "Vertical": (
                linear_model(SPLIT_ON_X0),
                History(train_loss=[0.6, 0.3], val_loss=[0.7]),
            )
        },
    ],
)
def test_boundary_comparison_rejects_invalid_results(results):
    with pytest.raises(ValueError):
        plot_boundary_loss_comparison(results, X, Y, resolution=20)
