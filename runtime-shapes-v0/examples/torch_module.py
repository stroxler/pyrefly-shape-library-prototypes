"""A Torch module whose widths live with the instance, not the batch."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_type

import torch
from shape_extensions import Int, IntVar

from runtime_shapes import check_init, check_method


class Projection[In: IntVar, Out: IntVar](torch.nn.Module):
    @check_init
    def __init__(self, in_features: Int[In], out_features: Int[Out]) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)

    @check_method
    def forward[Batch: IntVar](
        self, x: torch.Tensor[[Batch, In]]
    ) -> torch.Tensor[[Batch, Out]]:
        return self.linear(x)


if TYPE_CHECKING:

    def _static_smoke() -> None:
        layer = Projection(3, 2)
        assert_type(layer(torch.ones(4, 3)), torch.Tensor[[4, 2]])
