from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class Dense:
    """Fully connected layer that computes ``Y = x @ W + b``.

    Every neuron of n_neurons computes a weighted sum of the inputs, plus the bias.

    Weights are drawn from a Gaussian distribution with mean 0 and standard deviation of 1/sqrt(n_inputs)
    to avoid neuron's numbers growing without bound with the layer width.
    Biases start at zero.
    """

    def __init__(
        self, n_inputs: int, n_neurons: int, rng: np.random.Generator | None = None
    ) -> None:
        """Initialize the parameters.

        Args:
            n_inputs: Number of input features.
            n_neurons: Number of neurons (output features).
            rng: Random generator for reproducibility. If None, rng = np.random.default_rng() is used.

        Raises:
            TypeError: If ``n_inputs`` or ``n_neurons`` is not an integer or a NumPy integer; booleans
                and NumPy timedelta64 are rejected.
            ValueError: If ``n_inputs`` or ``n_neurons`` is not positive.
        """
        for name, value in (
            ("number of inputs", n_inputs),
            ("number of neurons", n_neurons),
        ):
            if not isinstance(value, (int, np.integer)) or isinstance(
                value, (bool, np.timedelta64)
            ):
                raise TypeError(f"The {name} must be an integer.")

            if value < 1:
                raise ValueError(f"The {name} must be positive.")
        if rng is None:
            rng = np.random.default_rng()

        n_inputs = int(n_inputs)
        n_neurons = int(n_neurons)

        self.weights = rng.normal(0, 1 / np.sqrt(n_inputs), size=(n_inputs, n_neurons))
        self.biases = np.zeros((n_neurons,))
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons

        self._x: NDArray[np.float64] | None = None
        self.grad_weights: NDArray[np.float64] | None = None
        self.grad_biases: NDArray[np.float64] | None = None

    def forward(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute the layer output for a batch of samples and stores a reference to x,
        so modifying x in place before backward gives wrong gradients.

        Args:
            x: Input batch, shape (N, n_inputs), one sample per row.

        Returns:
            Array of shape (N, n_neurons).

        Raises:
            ValueError: If ``x`` is not 2D or its second dimension is not n_inputs.
        """
        if x.ndim != 2:
            raise ValueError(
                f"Expected a 2D array, got {x.ndim}D array with shape {x.shape}."
            )

        elif x.shape[1] != self.n_inputs:
            raise ValueError(
                f"Expected ({x.shape[0]}, {self.n_inputs}) shape, got ({x.shape[0]}, {x.shape[1]})."
            )

        self._x = x

        return x @ self.weights + self.biases

    def backward(self, dy: NDArray[np.float64]) -> NDArray[np.float64]:
        """Backpropagate the loss gradient through the layer.

        Given dy = dL/dY, the gradient of the loss with respect to this layer's
        output, apply the chain rule to obtain the gradients with respect to the
        parameters and the input. For Y = X @ W + b:

            dL/dW = X.T @ dY          (n_inputs, n_neurons)
            dL/db = dY summed over N  (n_neurons,)
            dL/dX = dY @ W.T          (N, n_inputs)

        The parameter gradients are stored in ``grad_weights`` and
        ``grad_biases``, overwriting any previous values so they do not
        accumulate.

        Args:
            dy: Gradient of the loss with respect to the layer output, shape (N, n_neurons).

        Returns:
            Gradient of the loss with respect to the layer input, shape (N, n_inputs).

        Raises:
            RuntimeError: If ``forward`` has not been called.
            ValueError: If ``dy`` does not have the required shape.
        """
        if self._x is None:
            raise RuntimeError("Backward pass must be done after forward pass.")

        expected_shape = (self._x.shape[0], self.n_neurons)
        if dy.shape != expected_shape:
            raise ValueError(f"Expected dy of shape {expected_shape}, got {dy.shape}.")

        self.grad_weights = self._x.T @ dy
        self.grad_biases = dy.sum(axis=0)
        dx = dy @ self.weights.T
        return dx

    def parameters(
        self,
    ) -> list[tuple[NDArray[np.float64], NDArray[np.float64] | None]]:
        """Return the trainable parameters with their gradients.

        Returns:
            ``[(weights, grad_weights), (biases, grad_biases)]`` with shapes
            (n_inputs, n_neurons) and (n_neurons,). The arrays are the layer's
            own objects, not copies. The gradients are None until ``backward``
            has been called. Each ``backward`` replaces them, so call this
            method again after a backward pass.
        """
        return [(self.weights, self.grad_weights), (self.biases, self.grad_biases)]
