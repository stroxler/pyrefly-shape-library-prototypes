"""Instance-bound shape parameters for constructors, methods, and data fields."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Callable
from functools import cache, wraps
from typing import Concatenate

from ._contract import (
    Bindings,
    ContractError,
    ValueSpec,
    _check_inputs,
    _check_return,
    _read_specs,
    _require_sync,
    _shape_names,
    _type_params,
    _validate,
    read_contract,
)

_TAGS = "_runtime_shape_tags"


def _save(instance: object, owner: type, bindings: Bindings) -> None:
    names = _shape_names(owner)
    if missing := names - bindings.keys():
        raise ContractError(
            f"{owner.__qualname__}: unbound class dimensions {sorted(missing)}"
        )
    tags = getattr(instance, _TAGS, {})
    # Store only class parameters, not constructor-local axes or array objects.
    object.__setattr__(
        instance, _TAGS, {**tags, owner: {name: bindings[name] for name in names}}
    )


def _checked_method[Owner, **Args, Result](
    fn: Callable[Concatenate[Owner, Args], Result],
    *,
    initialize: bool,
) -> Callable[Concatenate[Owner, Args], Result]:
    _require_sync(fn)
    original = inspect.unwrap(fn)
    owner_name = original.__qualname__.rpartition(".")[0]

    @cache
    def find_owner(cls: type):
        for owner in cls.__mro__:
            if (
                owner.__qualname__ == owner_name
                and owner.__module__ == original.__module__
            ):
                return owner, read_contract(original, owner)
        raise ContractError(f"{original.__qualname__}: expected an instance method")

    @wraps(fn)
    def checked(self: Owner, /, *args: Args.args, **kwargs: Args.kwargs) -> Result:
        owner, contract = find_owner(type(self))
        if initialize or not _shape_names(owner):
            bindings: Bindings = {}
        else:
            tags = getattr(self, _TAGS, {})
            if owner not in tags:
                raise ContractError(
                    f"{owner_name}: bind shape tags in the constructor first"
                )
            bindings = tags[owner].copy()
        context = original.__qualname__
        _check_inputs(contract, bindings, context, (self, *args), kwargs)
        result = fn(self, *args, **kwargs)
        _check_return(contract, bindings, context, result)
        if initialize:
            _save(self, owner, bindings)
        return result

    return checked


def check_init[Owner, **Args](
    fn: Callable[Concatenate[Owner, Args], None],
) -> Callable[Concatenate[Owner, Args], None]:
    """Check constructor inputs and persist class-level dimension bindings."""
    if fn.__name__ != "__init__":
        raise ContractError("check_init is for __init__ only")
    return _checked_method(fn, initialize=True)


def check_method[Owner, **Args, Result](
    fn: Callable[Concatenate[Owner, Args], Result],
) -> Callable[Concatenate[Owner, Args], Result]:
    """Check a method with its instance's shape tags and fresh call-local axes."""
    return _checked_method(fn, initialize=False)


@cache
def field_specs(cls: type) -> dict[str, ValueSpec]:
    # Each declaring class has its own type-parameter scope. Do not merge fields
    # from different scopes by spelling alone.
    return _read_specs(
        inspect.get_annotations(cls),
        vars(sys.modules[cls.__module__]),
        _type_params(cls),
        cls.__qualname__,
    )


def bind_shape_fields(instance: object) -> None:
    """Check this class's annotated fields together and persist dimension tags.

    Call from a dataclass's __post_init__ once all shaped fields exist.
    """
    for owner in reversed(type(instance).__mro__):
        specs = field_specs(owner)
        if not specs:
            continue
        bindings: Bindings = {}
        values = {name: getattr(instance, name) for name in specs}
        _validate(specs, values, bindings, owner.__qualname__)
        if _shape_names(owner):
            _save(instance, owner, bindings)
