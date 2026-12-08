"""Generate one joint draw, not an independent array strategy per argument."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from inspect import Parameter
from typing import TYPE_CHECKING

import numpy as np

from ._contract import Bindings, ContractError, Pack, _extent, read_contract
from ._instances import field_specs

if TYPE_CHECKING:
    from hypothesis.strategies import SearchStrategy


_FALLBACK_DTYPE = np.dtype(np.float64)


def _inputs(fn, sizes):
    if isinstance(fn, type):
        inputs = field_specs(fn)
        signature = None
    else:
        contract = read_contract(fn)
        inputs, signature = contract.arguments, contract.signature
    if not inputs:
        raise ContractError("no shaped inputs to generate")
    names = {}
    for name, spec in inputs.items():
        if spec.target is not np.ndarray:
            raise ContractError(f"{name}: generation supports NumPy arrays only")
        if (
            signature is not None
            and signature.parameters[name].kind == Parameter.POSITIONAL_ONLY
        ):
            raise ContractError(
                f"{name}: cannot generate a positional-only argument as a keyword"
            )
        assert isinstance(spec.axes, tuple)  # Whole-shape transforms are output-only.
        for axis in spec.axes:
            if isinstance(axis, str):
                names[axis] = False
            elif isinstance(axis, Pack):
                names[axis.name] = True
    fixed = dict(sizes or {})
    for name, value in fixed.items():
        if name not in names:
            raise ContractError(f"unknown input shape parameter {name!r}")
        if names[name] != isinstance(value, tuple):
            kind = "a tuple of extents" if names[name] else "an integer extent"
            raise ContractError(f"{name} requires {kind}")
        for extent in value if isinstance(value, tuple) else (value,):
            _extent(extent)
    return inputs, names, fixed


def example_kwargs(
    fn: Callable,
    *,
    sizes: Mapping[str, int | tuple[int, ...]] | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Make reproducible NumPy inputs for a function or annotated model class."""
    inputs, names, bindings = _inputs(fn, sizes)
    rng = np.random.default_rng(seed)

    def extent() -> int:
        return int(rng.integers(1, 5))

    for name, is_pack in names.items():
        if name not in bindings:
            bindings[name] = (
                tuple(extent() for _ in range(rng.integers(0, 3)))
                if is_pack
                else extent()
            )

    result = {}
    for name, spec in inputs.items():
        shape = spec.expected(bindings, extent)
        dtype = spec.dtype if spec.dtype is not None else _FALLBACK_DTYPE
        if np.issubdtype(dtype, np.bool_):
            data = rng.integers(0, 2, size=shape)
        elif np.issubdtype(dtype, np.integer):
            data = rng.integers(0, 8, size=shape)
        elif np.issubdtype(dtype, np.inexact):
            data = rng.random(size=shape)
        else:
            raise ContractError(f"{name}: no default example generator for {dtype}")
        result[name] = data.astype(dtype)
    return result


def kwargs_strategy(
    fn: Callable,
    *,
    sizes: Mapping[str, int | tuple[int, ...]] | None = None,
    elements: Mapping[str, SearchStrategy] | None = None,
) -> SearchStrategy[dict[str, np.ndarray]]:
    """Draw jointly shaped NumPy inputs using Hypothesis's NumPy strategies."""
    from hypothesis import strategies as st
    from hypothesis.extra import numpy as hnp

    inputs, names, fixed = _inputs(fn, sizes)
    element_strategies = dict(elements or {})
    if unknown := element_strategies.keys() - inputs.keys():
        raise ContractError(f"unknown shaped arguments: {', '.join(sorted(unknown))}")

    @st.composite
    def joint(draw):
        extent = st.integers(1, 4)
        bindings: Bindings = fixed.copy()
        for name, is_pack in names.items():
            if name not in bindings:
                bindings[name] = (
                    tuple(draw(st.lists(extent, max_size=2)))
                    if is_pack
                    else draw(extent)
                )
        result = {}
        for name, spec in inputs.items():
            shape = spec.expected(bindings, lambda: draw(extent))
            dtype = spec.dtype if spec.dtype is not None else _FALLBACK_DTYPE
            strategy = element_strategies.get(name)
            if strategy is None and np.issubdtype(dtype, np.floating):
                strategy = hnp.from_dtype(dtype, min_value=0, max_value=1)
            result[name] = draw(hnp.arrays(dtype, shape, elements=strategy))
        return result

    return joint()
