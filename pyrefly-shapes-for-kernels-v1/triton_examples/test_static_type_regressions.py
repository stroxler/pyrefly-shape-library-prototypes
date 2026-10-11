"""Keep the semantic typing counterexamples active in the example corpus."""

import subprocess
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, Literal, assert_type

import triton.language as tl
from shape_extensions import Int, IntVar


class StaticTypeRegressionsTest(unittest.TestCase):
    def test_negative_probes_still_fail(self) -> None:
        """Fail if a suppressed negative probe stops producing its expected error."""
        project = Path(__file__).resolve().parents[1]
        checker = project.parent / ".venv" / "bin" / "pyrefly"
        result = subprocess.run(
            [str(checker), "check", "-c", "pyrefly.toml", "--error", "unused-ignore"],
            cwd=project,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if TYPE_CHECKING:

    def check_rank_generic_values[Depth: IntVar, Rows: IntVar, Cols: IntVar](
        value: tl.tensor[[Depth, Rows, Cols]],
        depth: Int[Depth],
        rows: Int[Rows],
        cols: Int[Cols],
        dynamic_axis: int,
    ) -> None:
        assert_type(
            tl.zeros((depth, rows, cols), dtype=tl.float32),
            tl.tensor[[Depth, Rows, Cols]],
        )
        assert_type(
            tl.zeros([depth, rows, cols], dtype=tl.float32),
            tl.tensor[[Depth, Rows, Cols]],
        )
        assert_type(
            tl.full((depth, rows, cols), 0, dtype=tl.float32),
            tl.tensor[[Depth, Rows, Cols]],
        )
        assert_type(tl.program_id(0), tl.ProgramId[Literal[0]])
        assert_type(tl.program_id(2), tl.ProgramId[Literal[2]])
        assert_type(tl.program_id(dynamic_axis), tl.ProgramId)

        tl.max(value, 3)  # pyrefly: ignore[no-matching-overload]
        tl.sum(value, -1)  # pyrefly: ignore[no-matching-overload]
        tl.max(value, dynamic_axis)  # pyrefly: ignore[no-matching-overload]
        tl.zeros(("bad", rows), dtype=tl.float32)  # pyrefly: ignore[bad-argument-type]

    def check_division[
        Depth: IntVar,
        Rows: IntVar,
        Cols: IntVar,
        Other: IntVar,
    ](
        values: tl.tensor[[Depth, Rows, Cols]],
        divisor: tl.tensor[[Rows, 1]],
        scalar: tl.tensor[[]],
        incompatible: tl.tensor[[Rows, Other]],
    ) -> None:
        assert_type(values / divisor, tl.tensor[[Depth, Rows, Cols]])
        assert_type(values / scalar, tl.tensor[[Depth, Rows, Cols]])
        values / incompatible  # pyrefly: ignore[unsupported-operation]
