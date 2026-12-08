"""Runtime contracts and test data from native Pyrefly shape annotations."""

from ._contract import ContractError, ShapeError, check_shapes
from ._generate import example_kwargs, kwargs_strategy

__all__ = [
    "ContractError",
    "ShapeError",
    "check_shapes",
    "example_kwargs",
    "kwargs_strategy",
]
