"""Opt-in Pydantic v2 integration for native NumPy shape types."""

from __future__ import annotations

from typing import Self

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    GetJsonSchemaHandler,
    ValidationError,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic_core import CoreSchema, PydanticCustomError, core_schema

from ._contract import ShapeError
from ._instances import bind_shape_fields, field_specs


def _json_projection(node):
    # Pydantic accepts ndarray instances, but has no JSON representation for
    # that leaf. Replace the leaf only for schema generation, not validation.
    if isinstance(node, dict):
        if node.get("type") == "is-instance" and node.get("cls") is np.ndarray:
            projected = core_schema.list_schema()
            if "metadata" in node:
                projected["metadata"] = node["metadata"]
            return projected
        return {
            key: _json_projection(value) if key != "metadata" else value
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_json_projection(item) for item in node]
    return node


class ShapeModel(BaseModel):
    """A model that checks shared shape parameters across its NumPy fields."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: CoreSchema, handler: GetJsonSchemaHandler
    ):
        return handler(_json_projection(schema))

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
            value = getattr(self, error.field)
            if isinstance(value, np.ndarray):
                # FastAPI must be able to serialize the error without encoding
                # or echoing the entire failed input tensor.
                value = {"shape": value.shape, "dtype": str(value.dtype)}
            raise ValidationError.from_exception_data(
                type(self).__name__,
                [
                    {
                        "type": PydanticCustomError(
                            "shape_mismatch", "{message}", {"message": str(error)}
                        ),
                        "loc": (error.field,),
                        "input": value,
                    }
                ],
            ) from error
        return self
