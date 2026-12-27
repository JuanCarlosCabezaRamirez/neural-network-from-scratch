from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]
ParameterGradient: TypeAlias = tuple[FloatArray, FloatArray | None]
