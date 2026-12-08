"""Concrete shape DSL builtins, with no array allocations or backend imports."""

import builtins
import math
import re
from collections.abc import Callable
from typing import NoReturn


class InvalidShape(ValueError):
    """The shape rule rejects these operands."""


class IndeterminateShape(NotImplementedError):
    """The rule declines to predict an exact shape, even at runtime."""


def Invalid(message: str) -> NoReturn:
    raise InvalidShape(message)


def _gradual() -> NoReturn:
    # Never substitute a fake extent: it could take the wrong branch in a rule.
    raise IndeterminateShape("shape rule did not compute a concrete result")


class Int(int):
    gradual = staticmethod(_gradual)


class IntTuple(tuple):
    gradual = staticmethod(_gradual)


class IntTuples(tuple):
    gradual = staticmethod(_gradual)


def is_concrete_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


is_int_value = is_concrete_int
prod = math.prod
sum = builtins.sum


def concat(left, right, /):
    return (*left, *right)


def axis_reduce(
    shape, axis, keepdims, empty_means_all, scalar_axis_ok, scalar_tuple_axis_ok, /
):
    """Apply a library's reduction conventions to a concrete shape."""
    if axis is None or (axis == () and empty_means_all):
        return (1,) * len(shape) if keepdims else ()
    axes = axis if isinstance(axis, tuple) else (axis,)
    rank = len(shape)
    if (
        not rank
        and scalar_axis_ok
        and (not isinstance(axis, tuple) or scalar_tuple_axis_ok)
    ):
        rank = 1  # A scalar may accept axis 0 or -1 without gaining an axis.
    selected = set()
    for dim in axes:
        if not is_int_value(dim) or not -rank <= dim < rank:
            return Invalid(f"axis {dim} is out of bounds for shape {shape}")
        index = dim % rank
        if index in selected:
            return Invalid(f"duplicate axis {dim}")
        selected.add(index)
    return tuple(
        1 if i in selected else size
        for i, size in enumerate(shape)
        if keepdims or i not in selected
    )


def _gufunc_broadcast(spec: str, shapes, /):
    """Evaluate fixed named core dimensions and broadcast the leading axes."""
    dim = r"[A-Za-z_][A-Za-z_0-9]*"
    group = rf"\(\s*(?:{dim}(?:\s*,\s*{dim})*\s*)?\)"
    if not re.fullmatch(rf"\s*{group}(?:\s*,\s*{group})*\s*->\s*{group}\s*", spec):
        raise NotImplementedError(f"unsupported gufunc signature: {spec!r}")
    *inputs, output = (re.findall(r"\w+", g) for g in re.findall(group, spec))
    if len(inputs) != len(shapes):
        return Invalid(f"{spec!r} expects {len(inputs)} operands, got {len(shapes)}")
    bindings = {}
    batches = []
    for core, shape in zip(inputs, shapes, strict=True):
        if len(shape) < len(core):
            return Invalid(f"shape {shape} has fewer axes than core {core}")
        offset = len(shape) - len(core)
        batches.append(shape[:offset])
        for name, size in zip(core, shape[offset:], strict=True):
            if bindings.setdefault(name, size) != size:
                return Invalid(f"inconsistent core dimension {name!r}")
    batch = []
    for i in range(1, 1 + max(map(len, batches), default=0)):
        sizes = {shape[-i] for shape in batches if len(shape) >= i} - {1}
        if len(sizes) > 1:
            return Invalid(f"cannot broadcast shapes {shapes}")
        batch.append(next(iter(sizes), 1))
    if any(name not in bindings for name in output):
        return Invalid(f"unbound output dimension in {spec!r}")
    return (*reversed(batch), *(bindings[name] for name in output))


def _unsupported(name: str) -> Callable:
    def run(*args, **kwargs):
        raise NotImplementedError(f"shape DSL builtin {name} is not implemented")

    return run


einsum = _unsupported("einsum")
einops_einsum = _unsupported("einops_einsum")
rearrange = _unsupported("rearrange")
reduce = _unsupported("reduce")
repeat = _unsupported("repeat")
