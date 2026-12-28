"""Tests for `rgp-analyzer memory` and `rgp-analyzer summary` on made-up idle and draws payloads."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from rgp_analyzer_cli import draws, memory_table, summary
from rgp_analyzer_cli.idle import IdleError
from rgp_analyzer_cli.models import CaptureSession


def make_session() -> CaptureSession:
    return CaptureSession(path=Path("made-up.rgp"), report={})


def make_counter_entry(
    *,
    samples: int = 10,
    coverage: float = 0.8,
    too_few: bool = False,
    l0: float | None = 0.9,
    l1: float | None = 0.5,
    l2: float | None = 0.25,
    busy: float | None = 0.8,
    stalled: float | None = 0.1,
    vram_rate: float | None = 250_000_000_000.0,
) -> dict:
    if too_few:
        return {"samples": samples, "coverage": coverage, "too_few": True}
    hitrates = [
        {"name": "Instruction cache hit", "rate": 0.99},
        {"name": "Scalar cache hit", "rate": 0.98},
    ]
    for name, value in (("L0 cache hit", l0), ("L1 cache hit", l1), ("L2 cache hit", l2)):
        if value is not None:
            hitrates.append({"name": name, "rate": value})
    busy_ratios = {}
    if busy is not None:
        busy_ratios["Memory unity busy"] = {"ratio": busy}
    if stalled is not None:
        busy_ratios["Memory unit stalled"] = {"ratio": stalled}
    entry = {
        "samples": samples,
        "coverage": coverage,
        "too_few": False,
        "hitrates": hitrates,
        "busy": busy_ratios,
    }
    if vram_rate is not None:
        entry["vram_bytes_per_second"] = vram_rate
    return entry


def make_idle(
    passes: list[dict],
    counters: dict | None = None,
    *,
    trusted: bool = True,
    capacity: int = 1000,
    window_us: float = 500.0,
) -> dict:
    if counters is None:
        counters = {"available": True, "passes": {}}
    return {
        "file": "made-up.rgp",
        "window_us": window_us,
        "capacity": capacity,
        "passes_trusted": trusted,
        "passes": passes,
        "counters": counters,
    }


def pass_row(name: str, own_us: float, avg_waves: float, max_fill: float | None = None) -> dict:
    return {
        "name": name,
        "own_us": own_us,
        "avg_waves": avg_waves,
        "overlap_us": 0.0,
        "max_fill": max_fill,
    }


class MemoryFromIdleTests(unittest.TestCase):
    def memory_idle(self) -> dict:
        passes = [
            pass_row("alpha", 80.0, 600.0, 0.75),
            pass_row("beta", 200.0, 100.0, 0.5),
            pass_row("gamma", 50.0, 0.0, None),
        ]
        counters = {
            "available": True,
            "passes": {
                "alpha": make_counter_entry(),
                "beta": make_counter_entry(l1=None, l2=None, busy=0.7, stalled=None, vram_rate=None),
                "gamma": make_counter_entry(samples=2, coverage=0.4, too_few=True),
            },
        }
        return make_idle(passes, counters)

    def test_rows_sort_by_own_time_and_carry_the_counter_figures(self) -> None:
        payload = memory_table.memory_from_idle(self.memory_idle())
        self.assertEqual(payload["file"], "made-up.rgp")
        self.assertAlmostEqual(payload["window_us"], 500.0)
        self.assertEqual(payload["capacity"], 1000)
        self.assertTrue(payload["passes_trusted"])
        self.assertTrue(payload["notes"])
        self.assertEqual([row["name"] for row in payload["passes"]], ["beta", "alpha", "gamma"])

        beta, alpha, gamma = payload["passes"]
        self.assertAlmostEqual(beta["fill"], 0.1)
        self.assertAlmostEqual(beta["max_fill"], 0.5)
        self.assertAlmostEqual(beta["l0_hit"], 0.9)
        self.assertIsNone(beta["l1_hit"])
        self.assertIsNone(beta["l2_hit"])
        self.assertAlmostEqual(beta["mem_busy"], 0.7)
        self.assertIsNone(beta["mem_stalled"])
        self.assertIsNone(beta["vram_gb_per_s"])
        self.assertIsNone(beta["vram_mb_estimated"])

        self.assertAlmostEqual(alpha["fill"], 0.6)
        self.assertAlmostEqual(alpha["max_fill"], 0.75)
        self.assertAlmostEqual(alpha["coverage"], 0.8)
        self.assertEqual(alpha["samples"], 10)
        self.assertFalse(alpha["too_few"])
        self.assertAlmostEqual(alpha["l0_hit"], 0.9)
        self.assertAlmostEqual(alpha["l1_hit"], 0.5)
        self.assertAlmostEqual(alpha["l2_hit"], 0.25)
        self.assertAlmostEqual(alpha["mem_busy"], 0.8)
        self.assertAlmostEqual(alpha["mem_stalled"], 0.1)
        self.assertAlmostEqual(alpha["vram_gb_per_s"], 250.0)
        self.assertAlmostEqual(alpha["vram_mb_estimated"], 20.0)

        self.assertEqual(gamma["samples"], 2)
        self.assertAlmostEqual(gamma["coverage"], 0.4)
        self.assertTrue(gamma["too_few"])
        self.assertIsNone(gamma["max_fill"])
        for field in (
            "l0_hit",
            "l1_hit",
            "l2_hit",
            "mem_busy",
            "mem_stalled",
            "vram_gb_per_s",
            "vram_mb_estimated",
        ):
            self.assertIsNone(gamma[field], field)

    def test_missing_counters_are_refused_but_can_be_allowed_for_summary(self) -> None:
        idle_data = make_idle(
            [pass_row("alpha", 80.0, 600.0)],
            {"available": False, "note": "No SPM counters in this capture."},
        )
        with self.assertRaisesRegex(memory_table.MemoryTableError, "No SPM counters"):
            memory_table.memory_from_idle(idle_data)
        payload = memory_table.memory_from_idle(idle_data, allow_missing_counters=True)
        row = payload["passes"][0]
        self.assertAlmostEqual(row["fill"], 0.6)
        for field in (
            "samples",
            "coverage",
            "too_few",
            "l0_hit",
            "l1_hit",
            "l2_hit",
            "mem_busy",
            "mem_stalled",
            "vram_gb_per_s",
            "vram_mb_estimated",
        ):
            self.assertIsNone(row[field], field)
        self.assertIn("No SPM counters in this capture.", payload["notes"])

    def test_untrusted_pass_names_are_refused(self) -> None:
        idle_data = make_idle([pass_row("uncertain", 500.0, 0.0)], trusted=False)
        with self.assertRaisesRegex(memory_table.MemoryTableError, "uncertain"):
            memory_table.memory_from_idle(idle_data, allow_missing_counters=True)

    def test_memory_payload_passes_the_options_to_idle(self) -> None:
        session = make_session()
        with mock.patch.object(memory_table, "idle_payload", return_value=self.memory_idle()) as mocked:
            payload = memory_table.memory_payload(
                session,
                memory_table.MemoryOptions(helper=Path("helper"), build_helper=True, isa_tool="objdump"),
            )
        self.assertEqual(len(payload["passes"]), 3)
        args = mocked.call_args.args
        self.assertIs(args[0], session)
        options = args[1]
        self.assertEqual(options.helper, Path("helper"))
        self.assertTrue(options.build_helper)
        self.assertEqual(options.isa_tool, "objdump")

    def test_memory_payload_lets_idle_errors_through(self) -> None:
        with mock.patch.object(memory_table, "idle_payload", side_effect=IdleError("no submit")):
            with self.assertRaisesRegex(IdleError, "no submit"):
                memory_table.memory_payload(make_session())

    def test_text_table_has_one_row_per_pass_and_dashes_for_unknown(self) -> None:
        payload = memory_table.memory_from_idle(self.memory_idle())
        text = memory_table.render_memory(payload)
        lines = text.splitlines()
        header = next(line for line in lines if line.split()[:1] == ["pass"])
        for column in ("us", "fill%", "max%", "samples", "cover%", "L0", "L1", "L2", "busy", "stall", "GB/s", "MB"):
            self.assertIn(column, header)
        self.assertLess(header.index("fill%"), header.index("max%"))
        beta_line = next(line for line in lines if line.startswith("beta"))
        alpha_line = next(line for line in lines if line.startswith("alpha"))
        gamma_line = next(line for line in lines if line.startswith("gamma"))
        self.assertLess(lines.index(beta_line), lines.index(alpha_line))
        self.assertIn("200.0", beta_line)
        self.assertIn("10.0", beta_line)
        self.assertIn("50.0", beta_line)
        self.assertIn(" - ", beta_line)
        self.assertIn("80.0", alpha_line)
        self.assertIn("60.0", alpha_line)
        self.assertIn("75.0", alpha_line)
        self.assertIn("90.0", alpha_line)
        self.assertIn("250", alpha_line)
        self.assertIn("20.0", alpha_line)
        self.assertIn("too few samples", gamma_line)
        self.assertIn(" - ", gamma_line)
        notes = "\n".join(payload["notes"])
        self.assertIn("worst texture unit", notes)
        self.assertIn("proves nothing", notes)
        self.assertIn("Busy is high in almost every pass", notes)
        self.assertIn("max%", notes)
        self.assertIn("followed waves", notes)

    def test_run_reports_refusal_on_stderr_with_exit_one(self) -> None:
        args = argparse.Namespace(
            rgp_file=Path("made-up.rgp"),
            as_json=False,
            helper=None,
            build_helper=False,
            isa_tool=None,
        )
        error = io.StringIO()
        with mock.patch.object(memory_table, "load_capture", return_value=make_session()), mock.patch.object(
            memory_table, "idle_payload", side_effect=IdleError("no submit")
        ):
            with contextlib.redirect_stderr(error):
                code = memory_table.run(args)
        self.assertEqual(code, 1)
        self.assertEqual(error.getvalue().strip(), "rgp-analyzer memory: no submit")

    def test_run_json_output_is_valid_json(self) -> None:
        args = argparse.Namespace(
            rgp_file=Path("made-up.rgp"),
            as_json=True,
            helper=None,
            build_helper=False,
            isa_tool=None,
        )
        output = io.StringIO()
        with mock.patch.object(memory_table, "load_capture", return_value=make_session()), mock.patch.object(
            memory_table, "idle_payload", return_value=self.memory_idle()
        ):
            with contextlib.redirect_stdout(output):
                code = memory_table.run(args)
        self.assertEqual(code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(len(payload["passes"]), 3)


class ProbableLimitTests(unittest.TestCase):
    _LOW_STALL = 0.03
    _MEDIUM_STALL = 0.40
    _HIGH_STALL = 0.30
    _QUARTER_STALL = 0.25
    _JUST_BELOW_QUARTER = 0.249
    _LIVE_FILL = 0.22
    _MOST_FILL = 0.398
    _JUST_BELOW_MOST = 0.399
    _FULL_FILL = 0.96
    _LOW_FILL = 0.2
    _SEVEN_WAVE_MAX = 0.4375  # 7 of 16 waves
    _FULL_MAX = 1.0
    _SIXTY_MAX = 0.6  # two thirds of the fill below is exactly 0.4

    def test_too_little_work_below_two_thirds_of_the_maximum(self) -> None:
        self.assertEqual(
            summary.probable_limit(self._LOW_STALL, self._LIVE_FILL, self._SEVEN_WAVE_MAX),
            "too little work",
        )
        self.assertEqual(
            summary.probable_limit(None, self._JUST_BELOW_MOST, self._SIXTY_MAX),
            "too little work",
        )

    def test_registers_come_before_memory_and_at_the_two_thirds_edge(self) -> None:
        self.assertEqual(
            summary.probable_limit(self._LOW_STALL, self._MOST_FILL, self._SEVEN_WAVE_MAX),
            "registers",
        )
        self.assertEqual(
            summary.probable_limit(self._MEDIUM_STALL, self._MOST_FILL, self._SEVEN_WAVE_MAX),
            "registers",
        )
        self.assertEqual(summary.probable_limit(None, 0.4, self._SIXTY_MAX), "registers")

    def test_memory_possible_at_the_quarter_edge_and_compute_below_it(self) -> None:
        self.assertEqual(
            summary.probable_limit(self._QUARTER_STALL, self._FULL_FILL, self._FULL_MAX),
            "memory possible",
        )
        self.assertEqual(
            summary.probable_limit(self._JUST_BELOW_QUARTER, self._FULL_FILL, self._FULL_MAX),
            "compute",
        )
        self.assertEqual(
            summary.probable_limit(self._HIGH_STALL, self._LOW_FILL, None),
            "memory possible",
        )

    def test_unknown_when_stalled_and_maximum_are_missing(self) -> None:
        self.assertEqual(summary.probable_limit(None, self._LOW_FILL, None), "unknown")


class SummaryTests(unittest.TestCase):
    def summary_idle(self) -> dict:
        passes = [
            pass_row("alpha", 300.0, 900.0, 1.0),
            pass_row("beta", 200.0, 300.0, 1.0),
            pass_row("gamma", 100.0, 700.0, 1.0),
            pass_row("uncertain", 999.0, 0.0, None),
        ]
        counters = {
            "available": True,
            "passes": {
                "alpha": make_counter_entry(stalled=0.27, busy=0.9),
                "beta": make_counter_entry(stalled=0.05, busy=0.8),
                "gamma": make_counter_entry(stalled=0.05, busy=0.8),
                "uncertain": make_counter_entry(stalled=0.05, busy=0.8),
            },
        }
        return make_idle(passes, counters)

    def draws_payload(self) -> dict:
        return {
            "passes": [
                {"name": "alpha", "draws": 10, "indices_median": 1500.0},
                {"name": "beta", "draws": 20, "indices_median": None},
                {"name": "gamma", "draws": 5, "indices_median": 300.0},
            ]
        }

    def test_top_passes_limits_and_draw_columns(self) -> None:
        session = make_session()
        with mock.patch.object(summary, "idle_payload", return_value=self.summary_idle()), mock.patch.object(
            summary.draws, "draws_payload", return_value=self.draws_payload()
        ) as draw_mock:
            payload = summary.summary_payload(
                session,
                summary.SummaryOptions(
                    top=2,
                    helper=Path("helper"),
                    build_helper=True,
                    isa_tool="objdump",
                ),
            )
        self.assertEqual(payload["top"], 2)
        self.assertTrue(payload["spm_available"])
        self.assertIsNone(payload["spm_note"])
        self.assertTrue(payload["draws_available"])
        self.assertIsNone(payload["draws_note"])
        self.assertEqual([row["name"] for row in payload["passes"]], ["alpha", "beta"])
        alpha, beta = payload["passes"]
        self.assertEqual(alpha["probable_limit"], "memory possible")
        self.assertAlmostEqual(alpha["fill"], 0.9)
        self.assertAlmostEqual(alpha["max_fill"], 1.0)
        self.assertAlmostEqual(alpha["mem_stalled"], 0.27)
        self.assertEqual(alpha["draws"], 10)
        self.assertAlmostEqual(alpha["indices_median"], 1500.0)
        self.assertEqual(beta["probable_limit"], "too little work")
        self.assertAlmostEqual(beta["max_fill"], 1.0)
        self.assertEqual(beta["draws"], 20)
        self.assertIsNone(beta["indices_median"])
        self.assertIn("estimate", payload["notes"][0])
        draw_options = draw_mock.call_args.args[1]
        self.assertEqual(draw_options.helper, Path("helper"))
        self.assertTrue(draw_options.build_helper)
        self.assertEqual(draw_options.isa_tool, "objdump")

        text = summary.render_summary(payload)
        self.assertIn("probable limit (estimate)", text)
        self.assertIn("median indices", text)
        self.assertIn("draws", text)
        self.assertIn("max%", text)
        self.assertNotIn("draw figures unavailable", text)
        self.assertIn("hot", text)
        self.assertIn("does not predict", text)
        self.assertIn("worst texture unit", text)
        self.assertIn("Busy is high in almost every pass", text)
        alpha_line = next(line for line in text.splitlines() if line.startswith("alpha"))
        beta_line = next(line for line in text.splitlines() if line.startswith("beta"))
        self.assertIn("300.0", alpha_line)
        self.assertIn("90.0", alpha_line)
        self.assertIn("100.0", alpha_line)
        self.assertIn("27.0", alpha_line)
        self.assertIn("memory possible", alpha_line)
        self.assertIn("10", alpha_line)
        self.assertIn("1500.0", alpha_line)
        self.assertIn("too little work", beta_line)
        self.assertIn("20", beta_line)
        self.assertTrue(beta_line.rstrip().endswith("-"))
        self.assertLessEqual(len(text.splitlines()), 20)

    def test_without_draws_the_columns_are_left_out_and_the_reason_is_shown(self) -> None:
        with mock.patch.object(summary, "idle_payload", return_value=self.summary_idle()), mock.patch.object(
            summary.draws, "draws_payload", side_effect=draws.DrawsError("draws is not built yet")
        ):
            payload = summary.summary_payload(make_session(), summary.SummaryOptions(top=3))
        self.assertFalse(payload["draws_available"])
        self.assertEqual(payload["draws_note"], "draws is not built yet")
        for row in payload["passes"]:
            self.assertIsNone(row["draws"])
            self.assertIsNone(row["indices_median"])
        self.assertEqual([row["name"] for row in payload["passes"]], ["alpha", "beta", "gamma"])
        text = summary.render_summary(payload)
        self.assertIn("draw figures unavailable: draws is not built yet", text)
        table_header = next(line for line in text.splitlines() if "probable limit" in line)
        self.assertNotIn("draws", table_header)
        self.assertNotIn("median indices", table_header)

    def test_without_spm_idle_figures_are_still_shown(self) -> None:
        idle_data = make_idle(
            [pass_row("alpha", 300.0, 900.0, 1.0), pass_row("beta", 200.0, 300.0, 1.0)],
            {"available": False, "note": "No SPM counters in this capture."},
        )
        with mock.patch.object(summary, "idle_payload", return_value=idle_data), mock.patch.object(
            summary.draws, "draws_payload", side_effect=draws.DrawsError("draws is not built yet")
        ):
            payload = summary.summary_payload(make_session())
        self.assertFalse(payload["spm_available"])
        self.assertEqual(payload["spm_note"], "No SPM counters in this capture.")
        alpha, beta = payload["passes"]
        self.assertIsNone(alpha["mem_stalled"])
        self.assertEqual(alpha["probable_limit"], "unknown")
        self.assertEqual(beta["probable_limit"], "too little work")
        text = summary.render_summary(payload)
        self.assertIn("memory counters: No SPM counters in this capture.", text)

    def test_untrusted_names_are_refused_before_draws(self) -> None:
        idle_data = make_idle([pass_row("uncertain", 500.0, 0.0)], trusted=False)
        with mock.patch.object(summary, "idle_payload", return_value=idle_data), mock.patch.object(
            summary.draws, "draws_payload"
        ) as draw_mock:
            with self.assertRaisesRegex(memory_table.MemoryTableError, "uncertain"):
                summary.summary_payload(make_session())
        draw_mock.assert_not_called()

    def test_idle_errors_go_through(self) -> None:
        with mock.patch.object(summary, "idle_payload", side_effect=IdleError("other chip")):
            with self.assertRaisesRegex(IdleError, "other chip"):
                summary.summary_payload(make_session())

    def test_draws_are_matched_by_display_name(self) -> None:
        idle_data = make_idle(
            [pass_row("", 100.0, 800.0, 1.0)],
            {"available": True, "passes": {"": make_counter_entry(stalled=0.1, busy=0.8)}},
        )
        draws_data = {"passes": [{"name": "(outside any label)", "draws": 3, "indices_median": 12.0}]}
        with mock.patch.object(summary, "idle_payload", return_value=idle_data), mock.patch.object(
            summary.draws, "draws_payload", return_value=draws_data
        ):
            payload = summary.summary_payload(make_session())
        row = payload["passes"][0]
        self.assertEqual(row["name"], "")
        self.assertEqual(row["draws"], 3)
        self.assertAlmostEqual(row["indices_median"], 12.0)
        self.assertIn("(outside any label)", summary.render_summary(payload))

    def test_run_continues_when_draws_are_unavailable(self) -> None:
        args = argparse.Namespace(
            rgp_file=Path("made-up.rgp"),
            as_json=False,
            top=2,
            helper=None,
            build_helper=False,
            isa_tool=None,
        )
        output = io.StringIO()
        with mock.patch.object(summary, "load_capture", return_value=make_session()), mock.patch.object(
            summary, "idle_payload", return_value=self.summary_idle()
        ), mock.patch.object(summary.draws, "draws_payload", side_effect=draws.DrawsError("draws is not built yet")):
            with contextlib.redirect_stdout(output):
                code = summary.run(args)
        self.assertEqual(code, 0)
        self.assertIn("draw figures unavailable: draws is not built yet", output.getvalue())

    def test_run_reports_idle_refusal_with_exit_one(self) -> None:
        args = argparse.Namespace(
            rgp_file=Path("made-up.rgp"),
            as_json=False,
            top=6,
            helper=None,
            build_helper=False,
            isa_tool=None,
        )
        error = io.StringIO()
        with mock.patch.object(summary, "load_capture", return_value=make_session()), mock.patch.object(
            summary, "idle_payload", side_effect=IdleError("other chip")
        ):
            with contextlib.redirect_stderr(error):
                code = summary.run(args)
        self.assertEqual(code, 1)
        self.assertEqual(error.getvalue().strip(), "rgp-analyzer summary: other chip")


if __name__ == "__main__":
    unittest.main()
