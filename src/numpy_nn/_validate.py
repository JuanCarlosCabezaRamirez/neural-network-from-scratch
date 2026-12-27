import numpy as np


def validate_integer(name: str, value: int, minimum: int | None = None) -> None:
    """Validate if a given value is an integer instance. If ``minimum`` is not None, the given
    value must also be greater than or equal to that minimum.

    Only integers and NumPy integers are accepted, whereas bools and NumPy timedelta64 are rejected.
    """
    if not isinstance(value, (int, np.integer)) or isinstance(
        value, (bool, np.timedelta64)
    ):
        raise TypeError(f"{name} must be an integer, but got {type(value)}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, but got {value}.")
