"""Runtime contracts and test data from native Pyrefly shape annotations."""

from ._contract import ContractError, ShapeError, check_shapes
from ._generate import example_kwargs, kwargs_strategy
from ._instances import bind_shape_fields, check_init, check_method

__all__ = [
    "ContractError",
    "ShapeError",
    "bind_shape_fields",
    "check_init",
    "check_method",
    "check_shapes",
    "example_kwargs",
    "kwargs_strategy",
]
