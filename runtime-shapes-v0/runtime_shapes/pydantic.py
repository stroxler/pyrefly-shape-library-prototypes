"""Opt-in Pydantic v2 integration for native NumPy shape types."""

from __future__ import annotations

from typing import Self

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from ._contract import ShapeError
from ._instances import bind_shape_fields, field_specs


class ShapeModel(BaseModel):
    """A model that checks shared shape parameters across its NumPy fields."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("*", mode="before")
    @classmethod
    def _convert_array(cls, value: object, info: ValidationInfo):
        if (name := info.field_name) is None:
            return value
        spec = next(
            (
                spec
                for owner in cls.__mro__
                if (spec := field_specs(owner).get(name)) is not None
            ),
            None,
        )
        if spec is not None and spec.target is np.ndarray and isinstance(value, list):
            # A JSON array has no dtype. In-memory ndarrays keep their real dtype.
            return np.asarray(value, dtype=spec.dtype)
        return value

    @field_serializer("*", mode="wrap", when_used="json")
    def _serialize_array(self, value, handler):
        if isinstance(value, np.ndarray):
            return value.tolist()
        return handler(value)

    @model_validator(mode="after")
    def _enforce_shape_parameters(self) -> Self:
        try:
            bind_shape_fields(self)
        except ShapeError as error:
            if error.field is None:
                raise
            raise ValidationError.from_exception_data(
                type(self).__name__,
                [
                    {
                        "type": "value_error",
                        "loc": (error.field,),
                        "input": getattr(self, error.field),
                        "ctx": {"error": error},
                    }
                ],
            ) from error
        return self
