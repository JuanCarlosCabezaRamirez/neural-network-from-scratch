from typing import Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]
IntegerArray: TypeAlias = NDArray[np.int64]
ParameterGradient: TypeAlias = tuple[FloatArray, FloatArray | None]


class Layer(Protocol):
    def forward(self, x: FloatArray) -> FloatArray: ...
    def backward(self, dy: FloatArray) -> FloatArray: ...
    def parameters(self) -> list[ParameterGradient]: ...
