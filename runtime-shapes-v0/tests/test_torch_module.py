import pytest

from runtime_shapes import ShapeError


def test_torch_module_has_constructor_tags_without_registering_new_state():
    torch = pytest.importorskip("torch")
    from examples.torch_module import Projection

    layer = Projection(3, 2)
    assert layer(torch.ones(4, 3)).shape == (4, 2)
    assert layer(torch.ones(6, 3)).shape == (6, 2)
    assert set(layer.state_dict()) == {"linear.weight", "linear.bias"}
    with pytest.raises(ShapeError, match="x: dimension In was 3, got 5"):
        layer(torch.ones(4, 5))
