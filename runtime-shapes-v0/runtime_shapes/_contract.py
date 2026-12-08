"""Read just the shape-bearing parts of a deferred Python signature."""

from __future__ import annotations

import ast
import builtins
import inspect
import operator
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import wraps
from types import ModuleType
from typing import Any, ParamSpec, TypeVar

import numpy as np


class ContractError(TypeError):
    """A shape annotation cannot be interpreted by this prototype."""


class ShapeError(ValueError):
    """An argument or return value violates a shape contract."""

    def __init__(self, message: str, *, field: str | None = None):
        super().__init__(message)
        self.field = field


Bindings = dict[str, int | tuple[int, ...]]
P = ParamSpec("P")
R = TypeVar("R")


@dataclass(frozen=True)
class Pack:
    name: str


@dataclass(frozen=True)
class Expression:
    text: str
    evaluate: Callable[[Bindings], Any]


Axis = int | str | Pack | Expression | None


def _extent(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ShapeError(f"expected a non-negative integer extent, got {value!r}")
    return value


def _bind(bindings: Bindings, name: str, value: int | tuple[int, ...]) -> None:
    expected = bindings.setdefault(name, value)
    if value != expected:
        raise ShapeError(f"dimension {name} was {expected}, got {value}")


def _lookup(bindings: Bindings, name: str):
    if name not in bindings:
        raise ContractError(
            f"unbound shape parameter {name!r}; put it in a plain axis position"
        )
    return bindings[name]


def _evaluate(expr: Expression, bindings: Bindings):
    try:
        return expr.evaluate(bindings)
    except ContractError as error:
        raise ContractError(f"{expr.text}: {error}") from error
    except NotImplementedError as error:
        raise ContractError(f"could not compute {expr.text}: {error}") from error
    except (ArithmeticError, ValueError) as error:
        raise ShapeError(f"{expr.text}: {error}") from error


@dataclass(frozen=True)
class ValueSpec:
    target: type
    axes: tuple[Axis, ...] | Expression
    dtype: np.dtype | None = None

    def capture(self, value: object, bindings: Bindings) -> tuple[int, ...]:
        if self.target is int:
            shape = (_extent(value),)
        elif not isinstance(value, self.target):
            raise ShapeError(
                f"expected {self.target.__module__}.{self.target.__name__}, got {type(value).__name__}"
            )
        elif isinstance(value, np.ndarray):
            if self.dtype is not None and self.dtype != value.dtype:
                raise ShapeError(f"expected dtype {self.dtype}, got {value.dtype}")
            shape = value.shape
        else:
            shape = tuple(_extent(n) for n in getattr(value, "shape"))
        if isinstance(self.axes, Expression):
            return shape
        pack = next(
            (i for i, axis in enumerate(self.axes) if isinstance(axis, Pack)), None
        )
        fixed = len(self.axes) - (pack is not None)
        if len(shape) < fixed or (pack is None and len(shape) != fixed):
            qualifier = "at least " if pack is not None else ""
            raise ShapeError(f"expected rank {qualifier}{fixed}, got shape {shape}")
        offset = 0
        for i, axis in enumerate(self.axes):
            if isinstance(axis, Pack):
                offset = len(shape) - len(self.axes)
                _bind(bindings, axis.name, shape[i : i + offset + 1])
            elif isinstance(axis, str):
                _bind(bindings, axis, shape[i + offset])
        return shape

    def expected[W: (int, None)](
        self, bindings: Bindings, wildcard: Callable[[], W]
    ) -> tuple[int | W, ...]:
        if isinstance(self.axes, Expression):
            result = _evaluate(self.axes, bindings)
            if not isinstance(result, tuple):
                raise ContractError(f"{self.axes.text} did not return an IntTuple")
            return tuple(_extent(n) for n in result)
        shape: list[int | W] = []
        for axis in self.axes:
            match axis:
                case Pack(name):
                    pack = bindings[name]
                    assert isinstance(pack, tuple)
                    shape.extend(pack)
                case str(name):
                    size = bindings[name]
                    assert isinstance(size, int)
                    shape.append(size)
                case Expression() as expr:
                    shape.append(_extent(_evaluate(expr, bindings)))
                case None:
                    shape.append(wildcard())
                case int(n):
                    shape.append(n)
        return tuple(shape)


@dataclass(frozen=True)
class Contract:
    signature: inspect.Signature
    arguments: dict[str, ValueSpec]
    returns: ValueSpec | None


_ARITHMETIC: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _shape_marker(value, name: str) -> bool:
    return (
        getattr(value, "__name__", None) == name
        and getattr(value, "__module__", None) == "shape_extensions"
    )


def _type_params(owner) -> tuple:
    if isinstance(owner, type):
        return vars(owner).get("__type_params__", ())
    return getattr(owner, "__type_params__", ())


def _shape_names(owner) -> set[str]:
    return {
        param.__name__
        for param in _type_params(owner)
        if any(_shape_marker(param.__bound__, name) for name in ("IntVar", "IntTuple"))
    }


def _read_specs(
    annotations: Mapping[str, object],
    globals_: dict,
    type_params: tuple,
    context: str,
) -> dict[str, ValueSpec]:
    namespace = vars(builtins) | globals_
    dimensions = set()
    packs = set()
    for param in type_params:
        bound = getattr(param, "__bound__", None)
        if _shape_marker(bound, "IntVar"):
            dimensions.add(param.__name__)
        elif _shape_marker(bound, "IntTuple"):
            packs.add(param.__name__)

    def resolve(node: ast.expr):
        match node:
            case ast.Name(id=name) if name not in dimensions and name not in packs:
                return namespace.get(name)
            case ast.Attribute(value=owner, attr=name):
                module = resolve(owner)
                if isinstance(module, ModuleType):
                    return vars(module).get(name)
        return None

    def compile_expr(node: ast.expr, *, allow_call: bool) -> Callable[[Bindings], Any]:
        def compile_child(child):
            return compile_expr(child, allow_call=allow_call)

        match node:
            case ast.Constant(value=value) if type(value) in (
                int,
                str,
                bool,
                type(None),
            ):
                return lambda env: value
            case ast.Name(id=name) if name in dimensions or name in packs:
                return lambda env: _lookup(env, name)
            case ast.BinOp(left=left, op=op, right=right) if type(op) in _ARITHMETIC:
                lhs, rhs = compile_child(left), compile_child(right)
                compute = _ARITHMETIC[type(op)]
                return lambda env: compute(lhs(env), rhs(env))
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                evaluate = compile_child(operand)
                return lambda env: -evaluate(env)
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                parts = [
                    (True, compile_child(item.value))
                    if isinstance(item, ast.Starred)
                    else (False, compile_child(item))
                    for item in elts
                ]
                return lambda env: tuple(
                    value
                    for spread, part in parts
                    for value in (part(env) if spread else (part(env),))
                )
            case ast.Call(func=callee, args=args, keywords=[]) if allow_call:
                transform = resolve(callee)
                if callable(transform) and getattr(
                    transform, "__runtime_shape_transform__", False
                ):
                    arguments = [compile_child(arg) for arg in args]
                    return lambda env: transform(*(arg(env) for arg in arguments))
        raise ContractError(f"unsupported shape expression: {ast.unparse(node)}")

    def target_of(node: ast.expr):
        resolved = resolve(node)
        torch = sys.modules.get("torch")
        if resolved is np.ndarray or (
            torch is not None
            and resolved is not None
            and resolved is vars(torch).get("Tensor")
        ):
            return resolved
        if _shape_marker(resolved, "Int"):
            return int
        return None

    def read(node: ast.expr, *, is_return: bool) -> ValueSpec | None:
        target = target_of(node.value) if isinstance(node, ast.Subscript) else None
        if target is None:
            if any(
                isinstance(part, ast.Subscript) and target_of(part.value) is not None
                for part in ast.walk(node)
            ):
                raise ContractError("shape-bearing types must be direct annotations")
            return None
        assert isinstance(node, ast.Subscript)
        shape, dtype = node.slice, None
        if target is int:
            shape = ast.List(elts=[shape])
        if isinstance(shape, ast.Tuple):
            if target is not np.ndarray or len(shape.elts) != 2:
                raise ContractError("only ndarray accepts a dtype argument")
            shape, dtype_expr = shape.elts
            marker = resolve(dtype_expr)
            if marker is not Any and marker is not np.dtype:
                if (
                    not isinstance(dtype_expr, ast.Subscript)
                    or resolve(dtype_expr.value) is not np.dtype
                ):
                    raise ContractError("expected a concrete numpy.dtype[...] or Any")
                scalar = resolve(dtype_expr.slice)
                if scalar is not Any:
                    if not isinstance(scalar, type) or not issubclass(
                        scalar, np.generic
                    ):
                        raise ContractError(
                            "expected a NumPy scalar type in dtype[...]"
                        )
                    dtype = np.dtype(scalar)
        if isinstance(shape, ast.Name) and shape.id in packs:
            return ValueSpec(target, (Pack(shape.id),), dtype)
        if isinstance(shape, ast.Call) and is_return:
            return ValueSpec(
                target,
                Expression(ast.unparse(shape), compile_expr(shape, allow_call=True)),
                dtype,
            )
        if not isinstance(shape, ast.List):
            raise ContractError(
                "expected a shape list, whole-shape parameter, or return transform"
            )
        axes = []
        for axis in shape.elts:
            if resolve(axis) is Any:
                axes.append(None)
            elif (
                isinstance(axis, ast.Constant)
                and type(axis.value) is int
                and axis.value >= 0
            ):
                axes.append(axis.value)
            elif isinstance(axis, ast.Name) and axis.id in dimensions:
                axes.append(axis.id)
            elif isinstance(axis, ast.Starred):
                pack = axis.value
                if isinstance(pack, ast.Subscript):
                    origin = resolve(pack.value)
                    if (
                        getattr(origin, "__name__", None) == "Elements"
                        and origin.__module__ == "shape_extensions"
                    ):
                        pack = pack.slice
                if not isinstance(pack, ast.Name) or pack.id not in packs:
                    raise ContractError("a splat must name an IntTuple parameter")
                axes.append(Pack(pack.id))
            else:
                axes.append(
                    Expression(ast.unparse(axis), compile_expr(axis, allow_call=False))
                )
        if sum(isinstance(axis, Pack) for axis in axes) > 1:
            raise ContractError("only one shape pack per array is supported")
        return ValueSpec(target, tuple(axes), dtype)

    specs = {}
    for name, annotation in annotations.items():
        if not isinstance(annotation, str):
            if getattr(annotation, "__origin__", None) is np.ndarray:
                raise ContractError(
                    "use 'from __future__ import annotations' for native shapes"
                )
            continue
        node = ast.parse(annotation, mode="eval").body
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node = ast.parse(node.value, mode="eval").body
        try:
            spec = read(node, is_return=name == "return")
        except ContractError as error:
            raise ContractError(f"{context}: {name}: {error}") from error
        if spec is not None:
            specs[name] = spec
    return specs


def read_contract(fn: Callable, owner: type | None = None) -> Contract:
    fn = inspect.unwrap(fn)
    signature = inspect.signature(fn)
    if owner is not None and (
        _shape_names(owner) & {p.__name__ for p in _type_params(fn)}
    ):
        raise ContractError("method parameters cannot shadow class shape parameters")
    specs = _read_specs(
        inspect.get_annotations(fn),
        fn.__globals__,
        _type_params(owner) + _type_params(fn),
        fn.__qualname__,
    )
    if not specs:
        raise ContractError(f"{fn.__qualname__}: no supported shape annotations found")
    returns = specs.pop("return", None)
    for name in specs:
        if signature.parameters[name].kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise ContractError(f"{name}: shaped *args and **kwargs are not supported")
    return Contract(signature, specs, returns)


def _verify(spec: ValueSpec, shape: tuple[int, ...], bindings: Bindings) -> None:
    expected = spec.expected(bindings, lambda: None)
    if len(shape) != len(expected) or any(
        want is not None and got != want for got, want in zip(shape, expected)
    ):
        displayed = tuple("*" if n is None else n for n in expected)
        raise ShapeError(f"expected shape {displayed}, got {shape}")


def _validate(
    specs: Mapping[str, ValueSpec],
    values: Mapping[str, object],
    bindings: Bindings,
    context: str,
) -> None:
    shapes = {}
    for name, spec in specs.items():
        try:
            shapes[name] = spec.capture(values[name], bindings)
        except ShapeError as error:
            raise ShapeError(f"{context}: {name}: {error}", field=name) from error
    # All bare dimensions are bound before any derived expression is evaluated.
    for name, shape in shapes.items():
        try:
            _verify(specs[name], shape, bindings)
        except ShapeError as error:
            raise ShapeError(f"{context}: {name}: {error}", field=name) from error
        except ContractError as error:
            raise ContractError(f"{context}: {name}: {error}") from error


def _require_sync(fn: Callable) -> None:
    if (
        inspect.iscoroutinefunction(fn)
        or inspect.isgeneratorfunction(fn)
        or inspect.isasyncgenfunction(fn)
    ):
        raise ContractError(
            "shape checks wrap synchronous, non-generator functions only"
        )


def _check_inputs(
    contract: Contract, bindings: Bindings, context: str, args, kwargs
) -> None:
    arguments = contract.signature.bind(*args, **kwargs)
    arguments.apply_defaults()
    _validate(contract.arguments, arguments.arguments, bindings, context)


def _check_return(
    contract: Contract, bindings: Bindings, context: str, result: object
) -> None:
    if contract.returns is not None:
        _validate({"return": contract.returns}, {"return": result}, bindings, context)


def check_shapes(fn: Callable[P, R]) -> Callable[P, R]:
    """Check shape-bearing inputs before a synchronous call and its result after."""
    _require_sync(fn)
    contract = read_contract(fn)

    @wraps(fn)
    def checked(*args: P.args, **kwargs: P.kwargs) -> R:
        bindings: Bindings = {}
        _check_inputs(contract, bindings, fn.__qualname__, args, kwargs)
        result = fn(*args, **kwargs)
        _check_return(contract, bindings, fn.__qualname__, result)
        return result

    return checked
