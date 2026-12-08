from __future__ import annotations

import pytest
from shape_extensions import Int, IntVar

from runtime_shapes import ShapeError, check_init, check_method

# The base runtime library does not depend on Torch.
torch = pytest.importorskip("torch")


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


def test_torch_module_has_constructor_tags_without_registering_new_state():
    layer = Projection(3, 2)
    assert layer(torch.ones(4, 3)).shape == (4, 2)
    assert layer(torch.ones(6, 3)).shape == (6, 2)
    assert set(layer.state_dict()) == {"linear.weight", "linear.bias"}
    with pytest.raises(ShapeError, match="x: dimension In was 3, got 5"):
        layer(torch.ones(4, 5))
