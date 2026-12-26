from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray


def _validate_pairs(
    parameters: Iterable[tuple[NDArray[np.float64], NDArray[np.float64] | None]],
) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Validate the parameter-gradient pairs before updating the neural network.

    The iterable is converted to a list in order to keep being able to iterate over it after
    validation.

    Args:
        parameters: An iterable which consists of parameter-gradient pairs.

    Returns:
        A list of parameter-gradient pairs containing the original arrays.

    Raises:
        RuntimeError: If any gradient is None.
        ValueError: If a parameter does not have the same shape as its corresponding gradient.
    """
    parameters = list(parameters)
    for parameter, grad in parameters:
        if grad is None:
            raise RuntimeError("Gradient must not be None.")
        if parameter.shape != grad.shape:
            raise ValueError(
                f"Expected same shape for parameter and gradient, got {parameter.shape} and {grad.shape}"
            )
    return parameters


class SGD:
    """Stochastic Gradient Descent with optional momentum.

    If momentum is zero, we update each parameter (P) by subtracting its
    corresponding gradient (g) multiplied by the learning rate (lr):

        P = P - lr * g

    When momentum is enabled, each parameter has its associated velocity (v)
    and the update changes to:

        v = momentum * v + g
        P = P - lr * v

    With momentum, gradients that repeatedly point in a similar direction make a
    stronger update, whereas gradients that oscillate between iterations have less
    impactful updates.

    The update is done in place, so the layers see the new values. Gradients
    are not modified by the optimizer.
    """

    def __init__(self, lr: float, momentum: float = 0.0) -> None:
        """Store the learning rate and momentum coefficient, as well as initialize
        the dictionary that will contain the parameters and their corresponding velocities.

        Args:
            lr: Learning rate.
            momentum: Fraction of the last velocity that is retained at the
                update. If momentum is zero, we obtain ordinary SGD.

        Raises:
            ValueError: If ``lr`` is not positive and finite, or ``momentum``
                is not in [0,1).
        """
        if not lr > 0 or not np.isfinite(lr):
            raise ValueError(f"Expected a positive finite learning rate, got {lr}.")
        if not 0 <= momentum < 1:
            raise ValueError(f"Expected momentum to be in [0,1), got {momentum}.")
        self.lr = lr
        self.momentum = momentum
        self._velocities: dict[
            int, tuple[NDArray[np.float64], NDArray[np.float64]]
        ] = {}

    def step(
        self,
        parameters: Iterable[tuple[NDArray[np.float64], NDArray[np.float64] | None]],
    ) -> None:
        """Apply one gradient descent step to every parameter.

        If momentum is not zero, velocities are stored using the identity of each
        parameter, so changing the order of the parameters does not change their
        corresponding velocities. A reference to the parameter is kept alongside its
        velocity to prevent its identifier from being reused by other array.
        Each velocity is initialized as a NumPy array of zeros.

        All pairs are validated before any parameter is changed, in order to leave
        the network untouched if validation fails.

        Args:
            parameters: (parameter, gradient) pairs.

        Raises:
            RuntimeError: If a gradient is None (``backward`` was not called).
            ValueError: If a gradient and its parameter have different shapes.
        """
        parameters = _validate_pairs(parameters)

        if self.momentum:
            for parameter, grad in parameters:
                key = id(parameter)
                if key not in self._velocities:
                    self._velocities[key] = (np.zeros_like(parameter), parameter)

                velocity = self._velocities[key][0]
                velocity *= self.momentum
                velocity += grad
                parameter -= velocity * self.lr

        else:
            for parameter, grad in parameters:
                parameter -= self.lr * grad


class AdamW:
    """Adam optimizer with optional decoupled weight decay.

    Adam tries to remember the direction of recent gradients, as momentum
    in SGD does, as well as how large these gradients have been. For this purpose,
    Adam stores the first moment (m), which is an exponential moving average of the
    gradients, and the second moment (v), which is an exponential moving average of
    the squared gradients.

    Parameters (P) are updated following the next steps:

        First, we update first and second moments:
            m = m * beta1 + (1 - beta1) * gradient
            v = v * beta2 + (1 - beta2) * gradient** 2

            Beta1 and beta2 are two fixed values that are used to compute the moments.
            The first moment has a similar formula to the computation of velocity in SGD
            with momentum, as both try to catch the same property.
            In the second moment, squaring the gradient makes its values non-negative,
            so v ends up storing a reference of how big the latest gradients have been.

        Then we correct the values of v and m:
            m_hat = m / (1 - beta1 ** t), where t is the number of updates of the corresponding parameter.
            v_hat = v / (1- beta2 ** t)

            We correct both moments because we initialize m and v to zero. To prevent this
            initialization from biasing the moments towards zero, we divide by 1 minus the corresponding
            beta to the power of the number of updates, so the coefficients of both moments are
            normalized (they add up to 1).

        If the parameter is a weight, not a bias, and weight decay is enabled, we compute:

            P = P - P * lr * weight_decay, where lr is the learning rate

        Finally:
            P = P - lr * m_hat / (sqrt(v_hat) + epsilon), where epsilon is a very small positive
                                                                value that always prevents division by zero.

    Setting ``weight_decay`` to zero gives ordinary Adam.

    Parameters are updated in place and the gradients received by the optimizer remain unchanged.
    """

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        """Initialize the hyperparameters of AdamW and the dictionary ``_state`` that will contain the first moment,
        the second moment, the count of steps done and a reference to each parameter.

        Args:
            lr: Learning rate.
            beta1: Coefficient of the exponential moving average of the gradients.
            beta2: Coefficient of the exponential moving average of the squared gradients.
            eps: Small constant added to the denominator to avoid division by zero.
            weight_decay: Coefficient controlling how much the weights shrink at each step.
                It is initialized to zero by default.

        Raises:
            ValueError: If ``lr`` or ``eps`` is not positive and finite, either beta is outside
                [0, 1) or the product of ``lr`` and ``weight_decay`` is outside [0,1).
        """

        if not lr > 0 or not np.isfinite(lr):
            raise ValueError(f"Expected a positive finite learning rate, got {lr}.")
        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError(
                f"Expected betas to be in [0,1), got {beta1} as beta1 and {beta2} as beta2."
            )
        if not eps > 0 or not np.isfinite(eps):
            raise ValueError(
                f"Epsilon must be a positive finite number, got {eps} as epsilon."
            )
        if not 0 <= weight_decay * lr < 1:
            raise ValueError(
                f"Expected weight decay multiplied by learning rate to be in [0,1), got {weight_decay * lr}."
            )

        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self._state: dict[
            int,
            tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], int],
        ] = {}

    def step(
        self,
        parameters: Iterable[tuple[NDArray[np.float64], NDArray[np.float64] | None]],
    ) -> None:
        """Apply one AdamW update to every parameter.

        Each parameter has its own first moment and second moment, which are initialized to NumPy
        arrays of zeros when the parameter is first encountered.
        The state is associated with the identity of each parameter, in order to avoid that
        changing the order of the parameters changes their related values.
        We store in the state of each parameter its moments as well as a reference to the
        parameter and the count of steps done. The reference keeps the parameter alive, preventing
        Python from reusing its parameter identifier for another object. The step count enables
        us to compute the correction of the moments.

        Corrected moments are only used to compute the current update. The uncorrected moments
        are the ones which are stored in the state.

        Weight decay is only applied to parameters with more than one dimension; i.e. weights, but
        not biases.

        All pairs are validated before any parameter is changed, in order to leave
        the network untouched if validation fails.

        Args:
            parameters: (parameter, gradient) pairs.

        Raises:
            RuntimeError: If a gradient is None (``backward`` was not called).
            ValueError: If a gradient and its parameter have different shapes.

        """
        parameters = _validate_pairs(parameters)

        for parameter, grad in parameters:
            key = id(parameter)
            if key not in self._state:
                self._state[key] = (
                    np.zeros_like(parameter),
                    np.zeros_like(parameter),
                    parameter,
                    0,
                )

            first_moment, second_moment, parameter_ref, step_count = self._state[key]
            step_count += 1
            self._state[key] = (
                first_moment,
                second_moment,
                parameter_ref,
                step_count,
            )

            first_moment *= self.beta1
            first_moment += (1 - self.beta1) * grad
            corrected_first_moment = first_moment / (1 - self.beta1**step_count)

            second_moment *= self.beta2
            second_moment += (1 - self.beta2) * grad**2
            corrected_second_moment = second_moment / (1 - self.beta2**step_count)

            if parameter.ndim > 1:
                parameter *= 1 - self.lr * self.weight_decay

            parameter -= (
                self.lr
                * corrected_first_moment
                / (np.sqrt(corrected_second_moment) + self.eps)
            )
