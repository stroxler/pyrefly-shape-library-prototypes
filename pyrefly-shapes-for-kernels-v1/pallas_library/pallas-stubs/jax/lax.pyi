# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable
from typing import Literal, overload

from jax.experimental.pallas import Indices, Mask, Tile
from shape_extensions import Int, IntTuple, IntVar

def axis_index(name: Literal["x", "core", "subcore"]) -> int: ...
def rem(lhs: int, rhs: int) -> int: ...
@overload
def div[Window: IntVar](lhs: Indices[Window], rhs: int) -> Indices[Window]: ...
@overload
def div(lhs: int, rhs: int) -> int: ...
@overload
def fori_loop[Shape: IntTuple](
    lower: int,
    upper: int,
    body_fun: Callable[[int, Tile[Shape]], Tile[Shape]],
    init_val: Tile[Shape],
) -> Tile[Shape]: ...
@overload
def fori_loop[First: IntTuple, Second: IntTuple](
    lower: int,
    upper: int,
    body_fun: Callable[
        [int, tuple[Tile[First], Tile[Second]]],
        tuple[Tile[First], Tile[Second]],
    ],
    init_val: tuple[Tile[First], Tile[Second]],
    *,
    unroll: Literal[True] | None = None,
) -> tuple[Tile[First], Tile[Second]]: ...
@overload
def fori_loop[First: IntTuple, Second: IntTuple, Third: IntTuple](
    lower: int,
    upper: int,
    body_fun: Callable[
        [int, tuple[Tile[First], Tile[Second], Tile[Third]]],
        tuple[Tile[First], Tile[Second], Tile[Third]],
    ],
    init_val: tuple[Tile[First], Tile[Second], Tile[Third]],
) -> tuple[Tile[First], Tile[Second], Tile[Third]]: ...
@overload
def dot_general[Rows: IntVar, Inner: IntVar, Cols: IntVar](
    lhs: Tile[[Rows, Inner]],
    rhs: Tile[[Inner, Cols]],
    dimension_numbers: tuple[
        tuple[tuple[Literal[1]], tuple[Literal[0]]], tuple[tuple[()], tuple[()]]
    ],
    *,
    preferred_element_type: object | None,
    precision: object = None,
) -> Tile[[Rows, Cols]]: ...
@overload
def dot_general[Rows: IntVar, Inner: IntVar, Cols: IntVar](
    lhs: Tile[[Rows, Inner]],
    rhs: Tile[[Cols, Inner]],
    dimension_numbers: tuple[
        tuple[tuple[Literal[1]], tuple[Literal[1]]], tuple[tuple[()], tuple[()]]
    ],
    *,
    preferred_element_type: object | None,
    precision: object = None,
) -> Tile[[Rows, Cols]]: ...
@overload
def broadcast_in_dim[Rows: IntVar](
    value: Tile[[Rows]],
    shape: tuple[Int[Rows], Literal[128]],
    broadcast_dimensions: tuple[Literal[0]],
) -> Tile[[Rows, 128]]: ...
@overload
def broadcast_in_dim[Heads: IntVar, Block: IntVar, Length: IntVar](
    value: Mask[[Block], [Length]],
    shape: tuple[Int[Heads], Int[Block]],
    broadcast_dimensions: tuple[Literal[1]],
) -> Mask[[Heads, Block], [Heads, Length]]: ...
def cond[T](
    predicate: bool, true_branch: Callable[[], T], false_branch: Callable[[], T]
) -> T: ...
