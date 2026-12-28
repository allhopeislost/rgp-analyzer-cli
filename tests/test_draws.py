"""`rgp-analyzer draws` tests on streams made here. No capture of a game is needed or used."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from rgp_analyzer_cli import draws, hot, wave_timeline
from rgp_analyzer_cli.draws import DrawsOptions
from rgp_analyzer_cli.models import CaptureSession
from tests.test_hot import BASE, make_code
from tests.test_idle import ClockStream, CompilerCase, make_report


class DrawStream(ClockStream):
    """`ClockStream` with EVENT markers and the draw size registers."""

    def marker(self, event_type: int) -> None:
        self.words(event_type << 7, 0, 0)

    def indices(self, value: int) -> None:
        self.register(0xC24C, value)

    def instances(self, value: int) -> None:
        self.register(0xC24D, value)

    def pop(self) -> None:
        self.words(0x1005)  # user event pop


class DrawsCase(CompilerCase):
    def draws_for(self, data: bytes, *, report: dict | None = None, options: DrawsOptions | None = None):
        type(self).counter += 1
        capture = Path(self.folder.name) / f"capture-{type(self).counter}"
        capture.write_bytes(data)
        session = CaptureSession(path=capture, report=report or make_report([data]))
        with mock.patch.object(hot, "read_code", return_value=make_code()):
            return draws.draws_payload(session, options or DrawsOptions(helper=self.walker))


def draw_stream() -> bytes:
    stream = DrawStream()
    stream.clock(1000)
    stream.gap(5)
    stream.label("first")
    stream.program(BASE)
    stream.marker(1)
    stream.indices(300)
    stream.instances(2)
    stream.marker(1)
    stream.indices(301)
    stream.marker(0)  # a draw without an index count write
    for value in (50, 60, 70, 80, 90, 100):
        stream.marker(1)
        stream.indices(value)
    # With the draw of pass second, 9 of 10 direct draws have a size: 90 % is allowed.
    stream.gap(5)
    stream.loop_wave(rounds=1, wait=4)
    stream.start(0, simd=(0, 0, 1))
    stream.gap(5)
    stream.end(0, simd=(0, 0, 1))
    stream.loop_wave(rounds=1, wait=4)
    stream.pop()
    stream.label("second")
    stream.program(BASE)
    stream.marker(1)
    stream.indices(400)
    stream.gap(5)
    stream.loop_wave(rounds=1, wait=2)
    stream.pop()
    stream.label("compute")
    stream.marker(6)
    stream.pop()
    stream.gap(5)
    stream.clock(2000)
    return stream.data()


def refusal_stream() -> bytes:
    stream = DrawStream()
    stream.clock(1000)
    stream.gap(5)
    stream.label("low")
    stream.program(BASE)
    stream.marker(1)
    stream.indices(100)
    for value in (10, 20, 30, 40, 50, 60, 70):
        stream.marker(1)
        stream.indices(value)
    stream.marker(0)  # 8 of 9 direct draws have a size: below 90 %
    stream.gap(5)
    stream.loop_wave(rounds=1, wait=4)
    stream.start(0, simd=(0, 0, 1))
    stream.gap(5)
    stream.end(0, simd=(0, 0, 1))
    stream.loop_wave(rounds=1, wait=4)
    stream.pop()
    stream.gap(5)
    stream.clock(2000)
    return stream.data()


class PayloadTests(DrawsCase):
    def test_draws_sizes_instances_dispatch_and_order(self) -> None:
        payload = self.draws_for(draw_stream())
        self.assertEqual(payload["chip"], hot.SUPPORTED_CHIP)
        self.assertAlmostEqual(payload["window_us"], 10.0)
        self.assertEqual(payload["capacity"], 32)
        self.assertTrue(payload["passes_trusted"])
        self.assertEqual([row["name"] for row in payload["passes"]], ["first", "second", "compute"])
        first, second, compute = payload["passes"]

        self.assertEqual(first["draws"], 9)
        self.assertEqual(first["dispatches"], 0)
        self.assertEqual(first["draws_with_size"], 8)
        self.assertEqual(first["indices_total"], 1051)
        self.assertEqual(first["indices_median"], 85.0)
        self.assertEqual(first["draws_small"], 7)  # 300 counts, 301 does not
        self.assertEqual(first["instances_total"], 18)
        self.assertIsNotNone(first["own_us"])
        self.assertGreater(first["own_us"], 0.0)
        self.assertIsNotNone(first["avg_waves"])
        self.assertAlmostEqual(first["fill"], first["avg_waves"] / 32)
        self.assertIn("max_fill", first)
        self.assertIsNone(first["max_fill"])

        self.assertEqual(second["draws"], 1)
        self.assertEqual(second["draws_with_size"], 1)
        self.assertEqual(second["indices_total"], 400)
        self.assertEqual(second["indices_median"], 400.0)
        self.assertEqual(second["draws_small"], 0)
        self.assertEqual(second["instances_total"], 2)
        self.assertIsNotNone(second["own_us"])
        self.assertGreater(first["own_us"], second["own_us"])

        self.assertEqual(compute["draws"], 0)
        self.assertEqual(compute["dispatches"], 1)
        self.assertEqual(compute["draws_with_size"], 0)
        self.assertIsNone(compute["indices_total"])
        self.assertIsNone(compute["indices_median"])
        self.assertIsNone(compute["draws_small"])
        self.assertIsNone(compute["instances_total"])
        self.assertIsNone(compute["own_us"])
        self.assertIsNone(compute["avg_waves"])
        self.assertIsNone(compute["fill"])

        text = draws.render_draws(payload)
        self.assertEqual(sum(1 for line in text.splitlines() if line.startswith("  first:")), 1)
        self.assertIn(
            "first: 9 draws, 0 dispatches, indices total 1051, median 85.0, small 7 (<=300 indices), "
            "instances 18,",
            text,
        )
        self.assertIn(
            "compute: 0 draws, 1 dispatches, indices total -, median -, small - (<=300 indices), instances -,", text
        )
        self.assertIn("fill ", text)
        self.assertIn(" of at most -", text)
        self.assertLess(text.index("  first:"), text.index("  second:"))
        self.assertLess(text.index("  second:"), text.index("  compute:"))

    def test_max_fill_lands_in_the_row_and_text(self) -> None:
        max_fill = 0.4375
        with mock.patch.object(draws.occupancy, "pass_max_fill", return_value={"first": max_fill}):
            payload = self.draws_for(draw_stream())
        by_name = {row["name"]: row for row in payload["passes"]}
        self.assertAlmostEqual(by_name["first"]["max_fill"], max_fill)
        self.assertIsNone(by_name["second"]["max_fill"])
        self.assertIsNone(by_name["compute"]["max_fill"])
        text = draws.render_draws(payload)
        self.assertIn("of at most 43.8%", text)
        self.assertIn("of at most -", text)

    def test_under_90_percent_of_direct_draws_with_a_count_withholds_sizes(self) -> None:
        payload = self.draws_for(refusal_stream())
        self.assertTrue(payload["passes_trusted"])
        row = payload["passes"][0]
        self.assertEqual(row["name"], "low")
        self.assertEqual(row["draws"], 9)
        self.assertEqual(row["draws_with_size"], 8)
        self.assertIsNone(row["indices_total"])
        self.assertIsNone(row["indices_median"])
        self.assertIsNone(row["draws_small"])
        self.assertIsNone(row["instances_total"])
        self.assertTrue(any("withheld" in note for note in payload["notes"]))
        text = draws.render_draws(payload)
        self.assertIn("indices total -, median -", text)
        self.assertIn("withheld", text)

    def test_indirect_draw_with_several_subdraws_adds_their_indices(self) -> None:
        stream = DrawStream()
        stream.clock(1000)
        stream.gap(5)
        stream.label("indirect")
        stream.program(BASE)
        stream.marker(28)
        stream.indices(100)
        stream.instances(1)
        stream.indices(200)
        stream.instances(1)
        stream.gap(5)
        stream.loop_wave(rounds=1, wait=4)
        stream.start(0, simd=(0, 0, 1))
        stream.gap(5)
        stream.end(0, simd=(0, 0, 1))
        stream.loop_wave(rounds=1, wait=4)
        stream.pop()
        stream.gap(5)
        stream.clock(2000)
        payload = self.draws_for(stream.data())
        row = payload["passes"][0]
        self.assertEqual(row["name"], "indirect")
        self.assertEqual(row["draws"], 1)
        self.assertEqual(row["draws_with_size"], 1)
        self.assertEqual(row["indices_total"], 300)
        self.assertEqual(row["indices_median"], 300.0)
        self.assertEqual(row["draws_small"], 1)
        self.assertEqual(row["instances_total"], 1)
        self.assertTrue(any("several sub-draws" in note for note in payload["notes"]))


class WalkerFlagTests(CompilerCase):
    def test_draws_flag_adds_only_register_lines(self) -> None:
        stream = DrawStream()
        stream.gap(7)
        stream.marker(1)
        stream.indices(12)
        stream.instances(2)
        stream.clock(1000)
        data = stream.data()
        type(self).counter += 1
        capture = Path(self.folder.name) / f"capture-{type(self).counter}"
        capture.write_bytes(data)
        table = make_code().table()
        plain = wave_timeline.run_walker_waves(capture, [(0, len(data))], table, self.walker)[0][0]
        with_draws = wave_timeline.run_walker_waves(
            capture, [(0, len(data))], table, self.walker, extra_arguments=["--draws"]
        )[0][0]
        self.assertFalse(any(line.startswith("N\t") for line in plain.splitlines()))
        n_lines = [line for line in with_draws.splitlines() if line.startswith("N\t")]
        self.assertEqual([line.split("\t")[2] for line in n_lines], ["c24c", "c24d"])
        self.assertEqual([line.split("\t")[3] for line in n_lines], ["c", "2"])
        self.assertEqual(
            [line for line in with_draws.splitlines() if not line.startswith("N\t")],
            plain.splitlines(),
        )


if __name__ == "__main__":
    unittest.main()
