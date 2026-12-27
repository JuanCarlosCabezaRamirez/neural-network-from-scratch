import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from numpy_nn.activations import Tanh
from numpy_nn.datasets import make_blobs, make_xor
from numpy_nn.evaluation import evaluate
from numpy_nn.layers import Dense
from numpy_nn.losses import MSELoss, SoftmaxCrossEntropy
from numpy_nn.metrics import accuracy
from numpy_nn.optimizers import SGD
from numpy_nn.sequential import Sequential
from numpy_nn.training import History, train

N = 50
BATCH = 20  # 50 samples -> batches of 20, 20, 10


def make_model(seed: int = 1) -> Sequential:
    rng = np.random.default_rng(seed)
    return Sequential([Dense(2, 8, rng=rng), Tanh(), Dense(8, 2, rng=rng)])


def make_data(seed: int, n: int = N):
    return make_blobs(n, 2, 0.8, np.random.default_rng(seed))


class CountingSGD(SGD):
    def __init__(self, lr: float) -> None:
        super().__init__(lr)
        self.calls = 0

    def step(self, parameters) -> None:
        self.calls += 1
        super().step(parameters)


def base_args() -> dict:
    x, y = make_data(0)
    return {
        "model": make_model(),
        "loss": SoftmaxCrossEntropy(),
        "optimizer": SGD(0.1),
        "x": x,
        "y": y,
        "epochs": 4,
        "batch_size": BATCH,
        "rng": np.random.default_rng(2),
    }


def fit(**overrides):
    """Run train with the base arguments; return (model, history)."""
    args = base_args()
    args.update(overrides)
    return args["model"], train(**args)


def params_of(model: Sequential):
    return [p.copy() for p, _ in model.parameters()]


# ---------------------------------------------------------------- basic loop


def test_returns_history_with_one_loss_per_epoch():
    _, history = fit(epochs=4)
    assert isinstance(history, History)
    assert len(history.train_loss) == 4
    assert all(type(v) is float for v in history.train_loss)


def test_one_optimizer_step_per_batch():
    opt = CountingSGD(0.1)
    fit(optimizer=opt, epochs=4)
    assert opt.calls == 4 * 3  # ceil(50 / 20) = 3 batches per epoch


def test_mse_accepts_finite_training_targets():
    y = np.linspace(-1.0, 1.0, 2 * N).reshape(N, 2)
    _, history = fit(loss=MSELoss(), y=y, epochs=1)
    assert np.isfinite(history.train_loss[0])


def test_epoch_loss_is_sample_weighted():
    # With a negligible learning rate the weights never change, so every
    # batch is measured at the same weights and the weighted mean must equal
    # the loss on the whole dataset. An unweighted mean of the batch losses
    # (20, 20, 10 samples) would differ.
    x, y = make_data(0)
    model, history = fit(optimizer=SGD(1e-300), epochs=1)
    expected = evaluate(model, SoftmaxCrossEntropy(), x, y)
    assert_allclose(history.train_loss[0], expected, rtol=1e-10)


def test_loss_decreases_on_separable_problem():
    _, history = fit(epochs=30)
    assert history.train_loss[-1] < history.train_loss[0]


def test_same_seed_same_history():
    _, h1 = fit()
    _, h2 = fit()
    assert h1.train_loss == h2.train_loss


def test_different_shuffle_seed_different_history():
    _, h1 = fit(rng=np.random.default_rng(2))
    _, h2 = fit(rng=np.random.default_rng(3))
    assert h1.train_loss != h2.train_loss


def test_dataset_not_modified():
    x, y = make_data(0)
    x_copy, y_copy = x.copy(), y.copy()
    fit(x=x, y=y)
    assert_array_equal(x, x_copy)
    assert_array_equal(y, y_copy)


def test_parameters_are_updated():
    model = make_model()
    before = params_of(model)
    fit(model=model)
    after = params_of(model)
    assert any(not np.array_equal(b, a) for b, a in zip(before, after))


# ------------------------------------------------------- history contents


def test_all_lists_filled_when_everything_requested():
    xv, yv = make_data(1, 30)
    _, history = fit(epochs=3, x_val=xv, y_val=yv, metric=accuracy)
    assert len(history.train_loss) == 3
    assert len(history.train_metric) == 3
    assert len(history.val_loss) == 3
    assert len(history.val_metric) == 3


def test_nothing_requested_leaves_extra_lists_empty():
    _, history = fit()
    assert history.train_metric == []
    assert history.val_loss == []
    assert history.val_metric == []


def test_metric_without_validation_fills_only_train_metric():
    _, history = fit(epochs=3, metric=accuracy)
    assert len(history.train_metric) == 3
    assert history.val_loss == []
    assert history.val_metric == []


def test_validation_without_metric_fills_only_val_loss():
    xv, yv = make_data(1, 30)
    _, history = fit(epochs=3, x_val=xv, y_val=yv)
    assert len(history.val_loss) == 3
    assert history.train_metric == []
    assert history.val_metric == []


def test_histories_are_not_shared_between_calls():
    _, h1 = fit(epochs=2)
    _, h2 = fit(epochs=2)
    assert h1 is not h2
    assert h1.train_loss is not h2.train_loss


def test_one_epoch_values_match_direct_evaluation():
    # Metrics and val_loss are measured at the end-of-epoch weights, so after
    # a single epoch they must equal a direct evaluation of the trained model.
    x, y = make_data(0)
    xv, yv = make_data(1, 30)
    model, history = fit(epochs=1, x_val=xv, y_val=yv, metric=accuracy)
    assert_allclose(
        history.val_loss[0],
        evaluate(model, SoftmaxCrossEntropy(), xv, yv),
        rtol=1e-12,
    )
    assert history.val_metric[0] == accuracy(model.forward(xv), yv)
    assert history.train_metric[0] == accuracy(model.forward(x), y)


def test_metrics_lie_in_unit_interval():
    xv, yv = make_data(1, 30)
    _, history = fit(epochs=5, x_val=xv, y_val=yv, metric=accuracy)
    for value in history.train_metric + history.val_metric:
        assert 0.0 <= value <= 1.0


def test_validation_does_not_change_training_trajectory():
    xv, yv = make_data(1, 30)
    model_a, h_a = fit(epochs=5)
    model_b, h_b = fit(epochs=5, x_val=xv, y_val=yv, metric=accuracy)
    assert h_a.train_loss == h_b.train_loss
    for pa, pb in zip(params_of(model_a), params_of(model_b)):
        assert_array_equal(pa, pb)


def test_validation_data_not_modified():
    xv, yv = make_data(1, 30)
    xv_copy, yv_copy = xv.copy(), yv.copy()
    fit(x_val=xv, y_val=yv, metric=accuracy)
    assert_array_equal(xv, xv_copy)
    assert_array_equal(yv, yv_copy)


# ------------------------------------------------------------- invalid input


@pytest.mark.parametrize("epochs", [0, -3])
def test_non_positive_epochs_raise_value_error(epochs):
    with pytest.raises(ValueError):
        fit(epochs=epochs)


def test_non_integer_epochs_raise_type_error():
    with pytest.raises(TypeError):
        fit(epochs=2.5)


def test_x_must_be_2d():
    with pytest.raises(ValueError):
        fit(x=np.zeros(N))


def test_x_and_y_must_have_same_number_of_rows():
    with pytest.raises(ValueError):
        fit(y=np.zeros(N - 1, dtype=np.int64))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_mse_rejects_non_finite_targets_before_training(value):
    y = np.zeros((N, 2))
    y[-1, 1] = value
    opt = CountingSGD(0.1)
    rng = np.random.default_rng(2)
    before = rng.bit_generator.state

    with pytest.raises(ValueError, match="finite"):
        fit(loss=MSELoss(), y=y, optimizer=opt, rng=rng)

    assert opt.calls == 0
    assert rng.bit_generator.state == before


@pytest.mark.parametrize("batch_size", [0, -1])
def test_non_positive_batch_size_raises(batch_size):
    with pytest.raises(ValueError):
        fit(batch_size=batch_size)


def test_only_x_val_given_raises():
    xv, _ = make_data(1, 30)
    with pytest.raises(ValueError):
        fit(x_val=xv)


def test_only_y_val_given_raises():
    _, yv = make_data(1, 30)
    with pytest.raises(ValueError):
        fit(y_val=yv)


def test_x_val_must_be_2d():
    _, yv = make_data(1, 30)
    with pytest.raises(ValueError):
        fit(x_val=np.zeros(30), y_val=yv)


def test_validation_length_mismatch_raises():
    xv, yv = make_data(1, 30)
    with pytest.raises(ValueError):
        fit(x_val=xv, y_val=yv[:-1])


def test_invalid_arguments_fail_before_any_training():
    xv, yv = make_data(1, 30)
    model = make_model()
    before = params_of(model)
    with pytest.raises(ValueError):
        fit(model=model, x_val=xv, y_val=yv[:-1])
    for b, a in zip(before, params_of(model)):
        assert_array_equal(a, b)


# ------------------------------------------------------------- end to end


def test_learns_xor():
    x, y = make_xor(200, 0.1, np.random.default_rng(0))
    x_test, y_test = make_xor(200, 0.1, np.random.default_rng(1))
    model, history = fit(
        model=make_model(1),
        x=x,
        y=y,
        x_val=x_test,
        y_val=y_test,
        metric=accuracy,
        epochs=300,
        batch_size=20,
    )
    assert accuracy(model.forward(x_test), y_test) > 0.9
    assert history.val_metric[-1] > 0.9
