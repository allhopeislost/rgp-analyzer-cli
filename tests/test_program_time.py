"""Wave time per program in the timeline and the maximum fill column of the pass rows."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from rgp_analyzer_cli import idle, wave_timeline

_SUBMIT_START = 100
_SUBMIT_END = 110
_PIXEL, _GEOMETRY, _COMPUTE = 0, 2, 6  # wave types in the stream
_FIRST, _SECOND, _NOT_FOLLOWED = 0x1000, 0x2000, 0


def _record(start: int, end: int, program: int, wave_type: int) -> bytes:
    return wave_timeline.WAVE_RECORD.pack(start, end, program, wave_type << 16)


class ProgramTimeTests(unittest.TestCase):
    def test_wave_time_is_clipped_and_added_by_stage_and_program(self) -> None:
        text = "C\t0\t0\nC\t1000\t1000\n"  # stream time equals the GPU clock
        waves = b"".join(
            [
                _record(95, 103, _FIRST, _PIXEL),  # 3 us inside the window
                _record(104, 106, _FIRST, _PIXEL),  # 2 us
                _record(108, 120, _SECOND, _GEOMETRY),  # 2 us inside
                _record(120, 130, _SECOND, _GEOMETRY),  # outside
                _record(101, 102, _NOT_FOLLOWED, _PIXEL),  # 1 us
                _record(102, 106, _SECOND, _COMPUTE),  # 4 us
            ]
        )
        with mock.patch.object(wave_timeline, "run_walker_waves", return_value=[(text, waves)]):
            timeline = wave_timeline.build_timeline(
                Path("capture"), [(0, 1)], [0], "", Path("walker"), _SUBMIT_START, _SUBMIT_END, 1.0
            )
        self.assertEqual(
            timeline.program_us,
            {
                (None, 0): {_FIRST: 5.0, _NOT_FOLLOWED: 1.0},
                (None, 1): {_SECOND: 2.0},
                (None, 2): {_SECOND: 4.0},
            },
        )


class MaxFillColumnTests(unittest.TestCase):
    def setUp(self) -> None:
        self.result = idle.sweep([(0.0, 1.0, "A"), (1.0, 2.0, "B")], (0.0, 10.0), 100, 0)

    def test_the_value_lands_in_its_row_and_is_none_when_unknown(self) -> None:
        rows = {row["name"]: row for row in idle._passes_table(self.result, True, {"A": 0.4375})}
        self.assertEqual(rows["A"]["max_fill"], 0.4375)
        self.assertIsNone(rows["B"]["max_fill"])

    def test_untrusted_names_have_no_maximum(self) -> None:
        row = idle._passes_table(self.result, False, {"A": 0.4375})[0]
        self.assertIn("max_fill", row)
        self.assertIsNone(row["max_fill"])


if __name__ == "__main__":
    unittest.main()
