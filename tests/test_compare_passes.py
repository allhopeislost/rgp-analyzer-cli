"""`rgp-analyzer compare-passes` tests on made-up payloads. No capture of a game is needed or used."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from rgp_analyzer_cli import compare_passes
from rgp_analyzer_cli.idle import IdleError
from rgp_analyzer_cli.models import CaptureSession
from rgp_analyzer_cli.passes import PassesError


def make_passes(rows: list[tuple[str, float, float]], file: str = "x.rgp", chip: str = "GFXIP_11_0") -> dict:
    return {
        "file": file,
        "chip": chip,
        "rows": [{"pass": name, "wave_cycles": cycles, "waves": waves} for name, cycles, waves in rows],
    }


def make_idle(
    pass_rows: list[tuple[str | None, float, float]],
    counters: dict[str, dict] | None = None,
    *,
    file: str = "x.rgp",
    chip: str = "GFXIP_11_0",
    capacity: int = 4320,
    trusted: bool = True,
    window_us: float = 10.0,
) -> dict:
    passes = [
        {"name": name, "own_us": own_us, "avg_waves": avg_waves}
        for name, own_us, avg_waves in pass_rows
    ]
    counter_payload: dict = {"available": False, "note": "No SPM counters in this capture."}
    if counters is not None:
        counter_payload = {"available": True, "control": {}, "passes": counters}
    return {
        "file": file,
        "chip": chip,
        "capacity": capacity,
        "window_us": window_us,
        "passes_trusted": trusted,
        "passes": passes,
        "counters": counter_payload,
    }


def session(name: str) -> CaptureSession:
    return CaptureSession(path=Path(name), report={})


@contextlib.contextmanager
def mocked(passes_by_file: dict[str, dict], idle_by_file: dict[str, dict]):
    def passes_for(session_arg: CaptureSession, options):
        return passes_by_file[session_arg.path.name]

    def idle_for(session_arg: CaptureSession, options):
        return idle_by_file[session_arg.path.name]

    with mock.patch.object(compare_passes.passes, "passes_payload", side_effect=passes_for), mock.patch.object(
        compare_passes.idle, "idle_payload", side_effect=idle_for
    ):
        yield


def pair(
    baseline_passes: list[tuple[str, float, float]],
    baseline_idle: list[tuple[str | None, float, float]],
    candidate_passes: list[tuple[str, float, float]],
    candidate_idle: list[tuple[str | None, float, float]],
    *,
    baseline_counters: dict[str, dict] | None = None,
    candidate_counters: dict[str, dict] | None = None,
) -> dict:
    passes_by_file = {
        "base.rgp": make_passes(baseline_passes, "base.rgp"),
        "cand.rgp": make_passes(candidate_passes, "cand.rgp"),
    }
    idle_by_file = {
        "base.rgp": make_idle(baseline_idle, baseline_counters, file="base.rgp"),
        "cand.rgp": make_idle(candidate_idle, candidate_counters, file="cand.rgp"),
    }
    with mocked(passes_by_file, idle_by_file):
        return compare_passes.compare_payload(session("base.rgp"), session("cand.rgp"))


class CompareValuesTests(unittest.TestCase):
    def build(self) -> dict:
        baseline_passes = [
            ("shadow map", 1000.0, 100.0),
            ("shadow map", 500.0, 50.0),
            ("opaque", 2000.0, 200.0),
            ("uncertain", 100.0, 10.0),
            ("old pass", 300.0, 30.0),
        ]
        baseline_idle = [
            ("shadow map", 100.0, 5.0),
            ("opaque", 200.0, 8.0),
            ("uncertain", 5.0, 1.0),
            ("old pass", 20.0, 2.0),
        ]
        baseline_counters = {
            "shadow map": {
                "busy": {"Memory unit stalled": {"ratio": 0.20}},
                "vram_bytes_per_second": 2e12,
            },
            "opaque": {
                "busy": {"Memory unit stalled": {"ratio": 0.30}},
            },
            "old pass": {"vram_bytes_per_second": 1e12},
        }
        candidate_passes = [
            ("shadow map", 1200.0, 120.0),
            ("shadow map", 600.0, 80.0),
            ("opaque", 2200.0, 220.0),
            ("uncertain", 120.0, 12.0),
            ("new pass", 400.0, 40.0),
        ]
        candidate_idle = [
            ("shadow map", 120.0, 6.0),
            ("opaque", 220.0, 8.8),
            ("uncertain", 6.0, 1.2),
            ("new pass", 30.0, 3.0),
        ]
        candidate_counters = {
            "shadow map": {
                "busy": {"Memory unit stalled": {"ratio": 0.25}},
                "vram_bytes_per_second": 3e12,
            },
            "opaque": {"busy": {"Memory unit stalled": {"ratio": 0.20}}},
            "new pass": {"vram_bytes_per_second": 4e12},
        }
        return pair(
            baseline_passes,
            baseline_idle,
            candidate_passes,
            candidate_idle,
            baseline_counters=baseline_counters,
            candidate_counters=candidate_counters,
        )

    def test_passes_are_summed_and_sorted_by_wave_cycle_change(self) -> None:
        payload = self.build()
        names = [row["pass"] for row in payload["passes"]]
        self.assertEqual(names, ["shadow map", "opaque", "uncertain", "new pass", "old pass"])

    def test_both_sides_deltas_and_relative_changes(self) -> None:
        row = self.build()["passes"][0]
        self.assertEqual(row["verdict"], "heavier")
        self.assertEqual(row["baseline"]["wave_cycles"], 1500.0)
        self.assertEqual(row["baseline"]["waves"], 150.0)
        self.assertEqual(row["candidate"]["wave_cycles"], 1800.0)
        self.assertEqual(row["candidate"]["waves"], 200.0)
        self.assertEqual(row["baseline"]["own_us"], 100.0)
        self.assertEqual(row["candidate"]["own_us"], 120.0)
        self.assertEqual(row["baseline"]["avg_waves"], 5.0)
        self.assertEqual(row["candidate"]["avg_waves"], 6.0)
        self.assertEqual(row["baseline"]["mem_stalled"], 0.20)
        self.assertEqual(row["candidate"]["mem_stalled"], 0.25)
        self.assertEqual(row["baseline"]["vram_mb_estimated"], 200.0)
        self.assertEqual(row["candidate"]["vram_mb_estimated"], 360.0)
        self.assertEqual(row["delta"]["own_us"], 20.0)
        self.assertEqual(row["delta"]["wave_cycles"], 300.0)
        self.assertEqual(row["delta"]["waves"], 50.0)
        self.assertEqual(row["delta"]["avg_waves"], 1.0)
        self.assertAlmostEqual(row["delta"]["mem_stalled"], 0.05)
        self.assertEqual(row["delta"]["vram_mb_estimated"], 160.0)
        self.assertAlmostEqual(row["relative"]["own_us"], 0.2)
        self.assertAlmostEqual(row["relative"]["wave_cycles"], 0.2)
        self.assertAlmostEqual(row["relative"]["mem_stalled"], 0.25)
        self.assertAlmostEqual(row["relative"]["vram_mb_estimated"], 0.8)

    def test_missing_counters_leave_no_estimated_vram(self) -> None:
        payload = self.build()
        opaque = next(row for row in payload["passes"] if row["pass"] == "opaque")
        self.assertIsNone(opaque["baseline"]["vram_mb_estimated"])
        self.assertIsNone(opaque["candidate"]["vram_mb_estimated"])
        self.assertIsNone(opaque["delta"]["vram_mb_estimated"])
        self.assertIsNone(opaque["relative"]["vram_mb_estimated"])
        self.assertEqual(opaque["verdict"], "same")

    def test_only_in_passes_are_labelled(self) -> None:
        payload = self.build()
        new = next(row for row in payload["passes"] if row["pass"] == "new pass")
        self.assertEqual(new["verdict"], "only in candidate")
        self.assertIsNone(new["baseline"])
        self.assertIsNotNone(new["candidate"])
        self.assertIsNone(new["delta"])
        self.assertIsNone(new["relative"])
        old = next(row for row in payload["passes"] if row["pass"] == "old pass")
        self.assertEqual(old["verdict"], "only in baseline")
        self.assertIsNotNone(old["baseline"])
        self.assertIsNone(old["candidate"])
        self.assertIsNone(old["delta"])
        self.assertIsNone(old["relative"])

    def test_uncertain_pass_is_shown_as_unclear(self) -> None:
        row = next(row for row in self.build()["passes"] if row["pass"] == "uncertain")
        self.assertEqual(row["verdict"], "unclear")
        self.assertIsNotNone(row["delta"])

    def test_display_name_and_outside_label_are_used(self) -> None:
        passes_by_file = {
            "base.rgp": make_passes([("(outside any label)", 100.0, 10.0)], "base.rgp"),
            "cand.rgp": make_passes([("(outside any label)", 120.0, 12.0)], "cand.rgp"),
        }
        idle_by_file = {
            "base.rgp": make_idle([("", 10.0, 1.0)], file="base.rgp"),
            "cand.rgp": make_idle([("", 12.0, 1.0)], file="cand.rgp"),
        }
        with mocked(passes_by_file, idle_by_file):
            payload = compare_passes.compare_payload(session("base.rgp"), session("cand.rgp"))
        self.assertEqual(payload["passes"][0]["pass"], "(outside any label)")


class VerdictBoundaryTests(unittest.TestCase):
    def verdict(self, own_before: float, own_after: float, cycles_before: float, cycles_after: float) -> str:
        payload = pair(
            [("P", cycles_before, 10.0)],
            [("P", own_before, 1.0)],
            [("P", cycles_after, 10.0)],
            [("P", own_after, 1.0)],
        )
        return payload["passes"][0]["verdict"]

    def test_plus_ten_percent_is_same(self) -> None:
        self.assertEqual(self.verdict(1000.0, 1100.0, 2000.0, 2200.0), "same")

    def test_plus_ten_point_one_percent_is_heavier(self) -> None:
        self.assertEqual(self.verdict(1000.0, 1101.0, 2000.0, 2202.0), "heavier")

    def test_minus_ten_percent_is_same(self) -> None:
        self.assertEqual(self.verdict(1000.0, 900.0, 2000.0, 1800.0), "same")

    def test_minus_ten_point_one_percent_is_lighter(self) -> None:
        self.assertEqual(self.verdict(1000.0, 899.0, 2000.0, 1798.0), "lighter")

    def test_one_metric_over_the_threshold_is_mixed(self) -> None:
        self.assertEqual(self.verdict(1000.0, 1101.0, 2000.0, 2200.0), "mixed")

    def test_opposite_directions_are_mixed(self) -> None:
        self.assertEqual(self.verdict(1000.0, 1200.0, 2000.0, 1800.0), "mixed")

    def test_zero_baseline_time_is_mixed(self) -> None:
        self.assertEqual(self.verdict(0.0, 10.0, 2000.0, 2000.0), "mixed")


class SameCaptureTests(unittest.TestCase):
    def test_same_capture_twice_has_zero_change_and_no_only_in(self) -> None:
        passes_out = make_passes(
            [
                ("shadow map", 1500.0, 150.0),
                ("opaque", 2000.0, 200.0),
                ("uncertain", 100.0, 10.0),
            ],
            "same.rgp",
        )
        idle_out = make_idle(
            [
                ("shadow map", 100.0, 5.0),
                ("opaque", 200.0, 8.0),
                ("uncertain", 5.0, 1.0),
            ],
            {
                "shadow map": {
                    "busy": {"Memory unit stalled": {"ratio": 0.20}},
                    "vram_bytes_per_second": 2e12,
                }
            },
            file="same.rgp",
        )
        with mocked({"same.rgp": passes_out}, {"same.rgp": idle_out}):
            payload = compare_passes.compare_payload(session("same.rgp"), session("same.rgp"))
        self.assertEqual(len(payload["passes"]), 3)
        for row in payload["passes"]:
            self.assertNotIn("only in", row["verdict"])
            if row["pass"] == "uncertain":
                self.assertEqual(row["verdict"], "unclear")
            else:
                self.assertEqual(row["verdict"], "same")
            for metric, value in row["delta"].items():
                if value is not None:
                    self.assertEqual(value, 0.0, metric)
            for metric, value in row["relative"].items():
                if value is not None:
                    self.assertEqual(value, 0.0, metric)


class RefusalTests(unittest.TestCase):
    def test_passes_error_names_the_capture(self) -> None:
        with mocked({}, {}):
            with mock.patch.object(compare_passes.passes, "passes_payload", side_effect=PassesError("no submit")):
                with self.assertRaises(compare_passes.ComparePassesError) as caught:
                    compare_passes.compare_payload(session("base.rgp"), session("cand.rgp"))
        message = str(caught.exception)
        self.assertIn("baseline", message)
        self.assertIn("base.rgp", message)
        self.assertIn("no submit", message)

    def test_idle_error_names_the_capture(self) -> None:
        passes_by_file = {
            "base.rgp": make_passes([], "base.rgp"),
            "cand.rgp": make_passes([], "cand.rgp"),
        }
        with self.assertRaises(compare_passes.ComparePassesError) as caught:
            with mocked(passes_by_file, {"base.rgp": make_idle([], file="base.rgp")}):
                with mock.patch.object(compare_passes.idle, "idle_payload", side_effect=IdleError("peak too high")):
                    compare_passes.compare_payload(session("base.rgp"), session("cand.rgp"))
        message = str(caught.exception)
        self.assertIn("baseline", message)
        self.assertIn("base.rgp", message)
        self.assertIn("peak too high", message)

    def test_untrusted_pass_names_in_candidate_are_refused(self) -> None:
        passes_by_file = {
            "base.rgp": make_passes([], "base.rgp"),
            "cand.rgp": make_passes([], "cand.rgp"),
        }
        idle_by_file = {
            "base.rgp": make_idle([], file="base.rgp"),
            "cand.rgp": make_idle([], file="cand.rgp", trusted=False),
        }
        with mocked(passes_by_file, idle_by_file):
            with self.assertRaises(compare_passes.ComparePassesError) as caught:
                compare_passes.compare_payload(session("base.rgp"), session("cand.rgp"))
        message = str(caught.exception)
        self.assertIn("candidate", message)
        self.assertIn("cand.rgp", message)
        self.assertIn("uncertain", message)

    def test_different_capacity_is_refused(self) -> None:
        passes_by_file = {
            "base.rgp": make_passes([], "base.rgp"),
            "cand.rgp": make_passes([], "cand.rgp"),
        }
        idle_by_file = {
            "base.rgp": make_idle([], file="base.rgp", capacity=4320),
            "cand.rgp": make_idle([], file="cand.rgp", capacity=2560),
        }
        with mocked(passes_by_file, idle_by_file):
            with self.assertRaises(compare_passes.ComparePassesError) as caught:
                compare_passes.compare_payload(session("base.rgp"), session("cand.rgp"))
        self.assertIn("capacities", str(caught.exception))
        self.assertIn("4320", str(caught.exception))
        self.assertIn("2560", str(caught.exception))

    def test_different_chip_is_refused(self) -> None:
        passes_by_file = {
            "base.rgp": make_passes([], "base.rgp", chip="GFXIP_11_0"),
            "cand.rgp": make_passes([], "cand.rgp", chip="GFXIP_11_5"),
        }
        idle_by_file = {
            "base.rgp": make_idle([], file="base.rgp", chip="GFXIP_11_0"),
            "cand.rgp": make_idle([], file="cand.rgp", chip="GFXIP_11_5"),
        }
        with mocked(passes_by_file, idle_by_file):
            with self.assertRaises(compare_passes.ComparePassesError) as caught:
                compare_passes.compare_payload(session("base.rgp"), session("cand.rgp"))
        self.assertIn("chip", str(caught.exception))


class RenderAndRunTests(unittest.TestCase):
    def payload(self) -> dict:
        return pair(
            [("shadow map", 1500.0, 150.0), ("opaque", 2000.0, 200.0)],
            [("shadow map", 100.0, 5.0), ("opaque", 200.0, 8.0)],
            [("shadow map", 1800.0, 200.0), ("opaque", 2200.0, 220.0)],
            [("shadow map", 120.0, 6.0), ("opaque", 220.0, 8.8)],
            baseline_counters={"shadow map": {"vram_bytes_per_second": 2e12}},
            candidate_counters={"shadow map": {"vram_bytes_per_second": 3e12}},
        )

    def test_text_shows_verdicts_changes_and_notes(self) -> None:
        text = compare_passes.render_compare_passes(self.payload())
        self.assertIn("shadow map: heavier", text)
        self.assertIn("opaque: same", text)
        self.assertIn("baseline: base.rgp", text)
        self.assertIn("candidate: cand.rgp", text)
        self.assertIn("change: own time +20.0 us (+20.0%)", text)
        self.assertIn("Passes overlap", text)
        self.assertIn("VRAM 200.00 MB (estimate)", text)

    def test_run_prints_json_and_text(self) -> None:
        calls = []

        def load(path: Path) -> CaptureSession:
            calls.append(path)
            return session(path.name)

        passes_by_file = {
            "base.rgp": make_passes([("P", 100.0, 10.0)], "base.rgp"),
            "cand.rgp": make_passes([("P", 120.0, 12.0)], "cand.rgp"),
        }
        idle_by_file = {
            "base.rgp": make_idle([("P", 10.0, 1.0)], file="base.rgp"),
            "cand.rgp": make_idle([("P", 12.0, 1.2)], file="cand.rgp"),
        }
        with mock.patch.object(compare_passes, "load_capture", side_effect=load), mocked(passes_by_file, idle_by_file):
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = compare_passes.run(
                    argparse.Namespace(baseline_rgp=Path("base.rgp"), candidate_rgp=Path("cand.rgp"), as_json=False)
                )
            self.assertEqual(code, 0)
            self.assertIn("P: heavier", stdout.getvalue())
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = compare_passes.run(
                    argparse.Namespace(baseline_rgp=Path("base.rgp"), candidate_rgp=Path("cand.rgp"), as_json=True)
                )
            self.assertEqual(code, 0)
            parsed = json.loads(stdout.getvalue())
            self.assertEqual(parsed["passes"][0]["verdict"], "heavier")
        self.assertEqual(calls, [Path("base.rgp"), Path("cand.rgp")] * 2)

    def test_run_reports_refusal_on_stderr(self) -> None:
        passes_by_file = {
            "base.rgp": make_passes([], "base.rgp"),
            "cand.rgp": make_passes([], "cand.rgp"),
        }
        idle_by_file = {
            "base.rgp": make_idle([], file="base.rgp"),
            "cand.rgp": make_idle([], file="cand.rgp", trusted=False),
        }
        with mock.patch.object(compare_passes, "load_capture", side_effect=lambda path: session(path.name)), mocked(
            passes_by_file, idle_by_file
        ):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = compare_passes.run(
                    argparse.Namespace(baseline_rgp=Path("base.rgp"), candidate_rgp=Path("cand.rgp"), as_json=False)
                )
        self.assertEqual(code, 1)
        self.assertTrue(stderr.getvalue().startswith("rgp-analyzer compare-passes: "))
        self.assertIn("candidate cand.rgp", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
