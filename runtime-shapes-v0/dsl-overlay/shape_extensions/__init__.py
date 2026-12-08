"""Opt-in concrete runtime for a subset of Pyrefly's shape DSL.

This is a separate experiment, not a drop-in replacement for the published package.
"""


class IntVar:
    """Bound for a PEP 695 dimension parameter."""


class Int(int):
    """Concrete integer schema."""


class IntTuple(tuple):
    """Concrete shape schema and bound for a PEP 695 shape pack."""


class IntTuples(tuple):
    """Tuple of concrete shapes."""


class Elements:
    """Explicit spelling for a shape pack in deferred annotations."""


def shape_transform(fn):
    """Mark an ordinary Python function as callable from a shape annotation."""
    fn.__runtime_shape_transform__ = True
    return fn


def type_shape_dsl_function(fn):
    """Backward-compatible spelling for shape_transform."""
    return shape_transform(fn)


@shape_transform
def gufunc_broadcast(spec: str, shapes: IntTuples) -> IntTuple:
    from .dsl import _gufunc_broadcast

    return _gufunc_broadcast(spec, shapes)


@shape_transform
def broadcast(left: IntTuple, right: IntTuple) -> IntTuple:
    return gufunc_broadcast("(),()->()", (left, right))
