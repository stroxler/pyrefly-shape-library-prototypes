"""Read just the shape-bearing parts of a deferred Python signature."""

from __future__ import annotations

import ast
import builtins
import inspect
import operator
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from types import ModuleType
from typing import Any, ParamSpec, TypeVar

import numpy as np


class ContractError(TypeError):
    """A shape annotation cannot be interpreted by this prototype."""


class ShapeError(ValueError):
    """An argument or return value violates a shape contract."""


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
class Array:
    axes: tuple[Axis, ...] | Expression
    dtype: np.dtype | None

    def capture(self, value: object, bindings: Bindings) -> tuple[int, ...]:
        if not isinstance(value, np.ndarray):
            raise ShapeError(f"expected numpy.ndarray, got {type(value).__name__}")
        if self.dtype is not None and self.dtype != value.dtype:
            raise ShapeError(f"expected dtype {self.dtype}, got {value.dtype}")
        shape = value.shape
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
    arguments: dict[str, Array]
    returns: Array | None


_ARITHMETIC: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def read_contract(fn: Callable) -> Contract:
    fn = inspect.unwrap(fn)
    namespace = vars(builtins) | fn.__globals__
    signature = inspect.signature(fn)
    dimensions = set()
    packs = set()
    for param in getattr(fn, "__type_params__", ()):
        bound = getattr(param, "__bound__", None)
        # The overlay uses tuple for IntTuple; the published package has a class.
        if (
            getattr(bound, "__name__", None) == "IntVar"
            and bound.__module__ == "shape_extensions"
        ):
            dimensions.add(param.__name__)
        elif (
            getattr(bound, "__name__", None) == "IntTuple"
            and bound.__module__ == "shape_extensions"
        ):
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

    def array(node: ast.expr, *, is_return: bool) -> Array | None:
        if not isinstance(node, ast.Subscript) or resolve(node.value) is not np.ndarray:
            if any(
                isinstance(part, ast.Subscript) and resolve(part.value) is np.ndarray
                for part in ast.walk(node)
            ):
                raise ContractError(
                    "shaped ndarray must be a direct parameter or return annotation"
                )
            return None
        shape, dtype = node.slice, None
        if isinstance(shape, ast.Tuple):
            if len(shape.elts) != 2:
                raise ContractError("expected ndarray[shape, dtype]")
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
            return Array((Pack(shape.id),), dtype)
        if isinstance(shape, ast.Call) and is_return:
            return Array(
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
        return Array(tuple(axes), dtype)

    arguments = {}
    returns = None
    for name, annotation in inspect.get_annotations(fn).items():
        is_return = name == "return"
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
            spec = array(node, is_return=is_return)
        except ContractError as error:
            raise ContractError(f"{fn.__qualname__}: {name}: {error}") from error
        if spec is not None:
            if is_return:
                returns = spec
            else:
                if signature.parameters[name].kind in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                ):
                    raise ContractError(
                        f"{name}: shaped *args and **kwargs are not supported"
                    )
                arguments[name] = spec
    if not arguments and returns is None:
        raise ContractError(f"{fn.__qualname__}: no supported shape annotations found")
    return Contract(signature, arguments, returns)


def _verify(spec: Array, shape: tuple[int, ...], bindings: Bindings) -> None:
    expected = spec.expected(bindings, lambda: None)
    if len(shape) != len(expected) or any(
        want is not None and got != want for got, want in zip(shape, expected)
    ):
        displayed = tuple("*" if n is None else n for n in expected)
        raise ShapeError(f"expected shape {displayed}, got {shape}")


def check_shapes(fn: Callable[P, R]) -> Callable[P, R]:
    """Check annotated NumPy inputs before a synchronous call and its result after."""
    if (
        inspect.iscoroutinefunction(fn)
        or inspect.isgeneratorfunction(fn)
        or inspect.isasyncgenfunction(fn)
    ):
        raise ContractError(
            "check_shapes wraps synchronous, non-generator functions only"
        )
    contract = read_contract(fn)

    @wraps(fn)
    def checked(*args: P.args, **kwargs: P.kwargs) -> R:
        arguments = contract.signature.bind(*args, **kwargs)
        arguments.apply_defaults()
        bindings: Bindings = {}
        shapes = {}
        for name, spec in contract.arguments.items():
            try:
                shapes[name] = spec.capture(arguments.arguments[name], bindings)
            except ShapeError as error:
                raise ShapeError(f"{fn.__qualname__}: {name}: {error}") from error
        # All bare dimensions are bound before any derived expression is evaluated.
        for name, shape in shapes.items():
            try:
                _verify(contract.arguments[name], shape, bindings)
            except (ShapeError, ContractError) as error:
                raise type(error)(f"{fn.__qualname__}: {name}: {error}") from error
        result = fn(*args, **kwargs)
        if contract.returns is not None:
            try:
                shape = contract.returns.capture(result, bindings)
                _verify(contract.returns, shape, bindings)
            except (ShapeError, ContractError) as error:
                raise type(error)(f"{fn.__qualname__}: return: {error}") from error
        return result

    return checked
