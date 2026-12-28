"""`rgp-analyzer idle` tests on streams and SPM chunks made here. No capture of a game is needed or used."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rgp_analyzer_cli import hot, idle, idle_places, pass_counters, wave_timeline
from rgp_analyzer_cli.models import CaptureSession, IdleOptions
from tests.test_hot import BASE, Stream, make_code


class ClockStream(Stream):
    """`Stream` from test_hot with a traced SIMD choice, wave SIMD/type and clock packets."""

    def __init__(self, traced: tuple[int, int, int] = (0, 0, 0)) -> None:
        self.value = 0
        self.length = 0
        array, group, simd = traced
        self.put(0x11 | simd << 13 | group << 15 | array << 19, 64)

    def clock(self, value: int) -> None:
        self.put(0x01 | 1 << 9 | (value & ((1 << 36) - 1)) << 12, 48)

    def start(
        self,
        slot: int = 0,
        threads: int = 64,
        simd: tuple[int, int, int] = (0, 0, 0),
        wave_type: int = 0,
    ) -> None:
        array, group, simd_index = simd
        self.put(
            0x0C
            | array << 7
            | simd_index << 8
            | group << 10
            | slot << 13
            | wave_type << 18
            | threads << 25,
            32,
        )

    def end(self, slot: int = 0, simd: tuple[int, int, int] = (0, 0, 0)) -> None:
        array, group, simd_index = simd
        self.put(0x15 | array << 8 | simd_index << 9 | group << 11 | slot << 15, 20)

    def event(self, code: int = 0x61, event_type: int = 0) -> None:
        self.put(code | event_type << 18, 24 if code == 0x61 else 32)


def make_report(
    data_list: list[bytes],
    *,
    submit: tuple[int, int] | None = (1000, 2000),
    active_ses: list[int] | None = None,
    cu_masks: dict[int, list[int]] | None = None,
    simd_per_cu: int = 2,
    wavefronts_per_simd: int = 16,
    descs: list[dict] | None = None,
    chip: str = "GFXIP_11_0",
    derived: dict | None = None,
) -> dict:
    if active_ses is None:
        active_ses = [1]
    if cu_masks is None:
        cu_masks = {se: [0x1, 0] for se in active_ses}
    cu_mask = [[0, 0] for _ in range(32)]
    for se, mask in cu_masks.items():
        cu_mask[se] = mask
    active_cus = sum(bin(value).count("1") for se in active_ses for value in cu_mask[se])
    chunks = []
    offset = 0
    for data in data_list:
        chunks.append({"payload_offset": offset, "size": len(data)})
        offset += len(data)
    if descs is None:
        descs = [{"shader_engine_index": se} for se in active_ses]
    queue_events = []
    if submit is not None:
        queue_events.append(
            {
                "event_name": "CMDBUF_SUBMIT",
                "gpu_timestamp_0": submit[0],
                "gpu_timestamp_1": submit[1],
                "gpu_duration": submit[1] - submit[0],
            }
        )
    return {
        "asic_info": {
            "gfxip_name": chip,
            "active_shader_engines": active_ses,
            "cu_mask": cu_mask,
            "active_compute_unit_count": active_cus,
            "simd_per_compute_unit": simd_per_cu,
            "wavefronts_per_simd": wavefronts_per_simd,
            "gpu_timestamp_frequency_hz": 100_000_000,
        },
        "sqtt_data_chunks": chunks,
        "sqtt_descs": descs,
        "queue_event_chunks": [{"queue_events": queue_events}] if queue_events else [],
        "spm": {"raw_chunks": [], "derived_chunks": [derived] if derived else []},
    }


def clocked_stream(*, simd_count: int = 2, wave_seconds: float = 1.0, wave_type: int = 0) -> bytes:
    """A stream whose clock runs 1000..2000 ticks over the 10 us window, with waves on `simd_count` SIMDs."""
    stream = ClockStream()
    stream.clock(1000)
    for simd_index in range(simd_count):
        stream.start(slot=0, simd=(0, 0, simd_index), wave_type=wave_type)
    stream.gap(100)
    stream.clock(2000)
    for simd_index in range(simd_count):
        stream.end(slot=0, simd=(0, 0, simd_index))
    return stream.data()


class ClockTests(unittest.TestCase):
    def test_one_tick_per_twenty_cycles_and_a_fifth_without_waves(self) -> None:
        clock = wave_timeline.Clock([(0, 0), (5000, 250)], submit_start=0)
        first_start = clock.us_at(0, 100)
        first_end = clock.us_at(2000, 100)
        second_start = clock.us_at(3000, 100)
        second_end = clock.us_at(5000, 100)
        self.assertAlmostEqual(first_end - first_start, 1.0)
        self.assertAlmostEqual(second_start, 1.5)
        self.assertAlmostEqual(second_end, 2.5)
        result = idle.sweep(
            [(first_start, first_end, "P"), (second_start, second_end, "P")],
            (0.0, 2.5),
            1000,
            5,
        )
        self.assertAlmostEqual(result.no_wave_us, 0.5)
        self.assertAlmostEqual(result.no_wave_us / 2.5, 0.2)
        touching = idle.sweep(
            [(0.0, 1.5, "P"), (1.5, 2.5, "P")],
            (0.0, 2.5),
            1000,
            5,
        )
        self.assertAlmostEqual(touching.no_wave_us, 0.0)

    def test_clock_wraps_at_36_bits(self) -> None:
        points = [(0, (1 << 36) - 50), (100, 30)]
        aligned = wave_timeline.align_clock_points(points, submit_start=10)
        self.assertEqual([tick for _, tick in aligned], [-50, 30])
        clock = wave_timeline.Clock(points, submit_start=10)
        self.assertAlmostEqual(clock.ticks_at(0), -50)
        self.assertAlmostEqual(clock.ticks_at(50), -10)
        self.assertAlmostEqual(clock.ticks_at(100), 30)
        self.assertLessEqual(clock.first, 10)
        self.assertGreaterEqual(clock.last, 20)

    def test_a_small_clock_fall_is_refused(self) -> None:
        with self.assertRaisesRegex(idle.IdleError, "not monotonic"):
            wave_timeline.Clock([(0, 100), (10, 90)], submit_start=0)


class SweepTests(unittest.TestCase):
    def test_low_boundary_128_is_low_and_129_is_not(self) -> None:
        low = idle.sweep([(0.0, 10.0, "P")] * 128, (0.0, 10.0), 2560, 5)
        high = idle.sweep([(0.0, 10.0, "P")] * 129, (0.0, 10.0), 2560, 5)
        self.assertAlmostEqual(low.low_us, 10.0)
        self.assertAlmostEqual(high.low_us, 0.0)
        self.assertEqual(low.peak_waves, 128)
        self.assertEqual(high.peak_waves, 129)

    def test_two_engines_with_different_stream_time_fill_a_gap(self) -> None:
        first = wave_timeline.Clock([(0, 0), (2000, 200)], submit_start=0)
        second = wave_timeline.Clock([(10000, 0), (12000, 200)], submit_start=0)
        spans = [
            (first.us_at(0, 100), first.us_at(500, 100), "A"),
            (first.us_at(1500, 100), first.us_at(2000, 100), "A"),
            (second.us_at(10500, 100), second.us_at(11500, 100), "B"),
        ]
        result = idle.sweep(spans, (0.0, 2.0), 100, 5)
        self.assertAlmostEqual(result.no_wave_us, 0.0)
        self.assertAlmostEqual(result.mean_waves, 1.0)

    def test_a_pass_is_clipped_at_the_window_edges(self) -> None:
        result = idle.sweep(
            [(-10.0, 100.0, "A"), (250.0, 400.0, "B")],
            (0.0, 300.0),
            1000,
            0,
        )
        self.assertAlmostEqual(result.passes["A"]["own_us"], 100.0)
        self.assertAlmostEqual(result.passes["B"]["own_us"], 50.0)
        self.assertAlmostEqual(result.wave_time_us, 150.0)
        self.assertAlmostEqual(result.no_wave_us, 150.0)
        self.assertAlmostEqual(result.mean_waves, 0.5)

    def test_overlap_is_zero_with_one_pass_and_positive_with_two(self) -> None:
        same = idle.sweep(
            [(0.0, 10.0, "A"), (5.0, 15.0, "A")],
            (0.0, 20.0),
            1000,
            0,
        )
        self.assertAlmostEqual(same.overlap_us, 0.0)
        self.assertAlmostEqual(same.passes["A"]["overlap_us"], 0.0)
        two = idle.sweep(
            [(0.0, 10.0, "A"), (5.0, 15.0, "B")],
            (0.0, 20.0),
            1000,
            0,
        )
        self.assertAlmostEqual(two.overlap_us, 5.0)
        self.assertAlmostEqual(two.passes["A"]["overlap_us"], 5.0)
        self.assertAlmostEqual(two.passes["B"]["overlap_us"], 5.0)


class PassAssignmentTests(unittest.TestCase):
    def test_latest_draw_at_or_before_the_start_names_the_wave(self) -> None:
        draws = [
            (0.0, "A", 0, (100,), None),
            (10.0, "B", 0, (100,), None),
        ]
        waves = [
            (0.0, 5.0, 100, 0),
            (5.0, 8.0, 100, 0),
            (10.0, 12.0, 100, 0),
            (12.0, 15.0, 100, 0),
        ]
        spans, _ = wave_timeline.assign_passes(waves, draws)
        self.assertEqual([span[2] for span in spans], ["A", "A", "B", "B"])

    def test_neighbours_that_agree_name_the_middle_wave(self) -> None:
        draws = [
            (0.0, "A", 0, (100,), None),
            (30.0, "A", 0, (100,), None),
        ]
        waves = [
            (0.0, 5.0, 100, 0),
            (10.0, 15.0, 0, 0),
            (30.0, 35.0, 100, 0),
        ]
        spans, _ = wave_timeline.assign_passes(waves, draws)
        self.assertEqual([span[2] for span in spans], ["A", "A", "A"])

    def test_neighbours_that_differ_leave_the_middle_wave_uncertain(self) -> None:
        draws = [
            (0.0, "A", 0, (100,), None),
            (30.0, "B", 0, (200,), None),
        ]
        waves = [
            (0.0, 5.0, 100, 0),
            (10.0, 15.0, 0, 0),
            (30.0, 35.0, 200, 0),
        ]
        spans, _ = wave_timeline.assign_passes(waves, draws)
        self.assertEqual([span[2] for span in spans], ["A", None, "B"])

    def test_leave_one_out_counts_agree_and_disagree(self) -> None:
        draws = [
            (0.0, "A", 0, (100,), None),
            (15.0, "B", 0, (200,), None),
        ]
        agreeing = [
            (0.0, 5.0, 100, 0),
            (10.0, 12.0, 100, 0),
            (20.0, 25.0, 100, 0),
        ]
        _, check = wave_timeline.assign_passes(agreeing, draws)
        self.assertEqual(check, {"total": 1, "ok": 1})
        disagreeing = [
            (0.0, 5.0, 100, 0),
            (10.0, 12.0, 200, 0),
            (20.0, 25.0, 100, 0),
        ]
        _, check = wave_timeline.assign_passes(disagreeing, draws)
        self.assertEqual(check, {"total": 1, "ok": 0})


class TrustTests(unittest.TestCase):
    def test_names_are_trusted_at_the_99_and_5_percent_edges(self) -> None:
        self.assertTrue(idle._names_trusted(0.99, 0.05))
        self.assertFalse(idle._names_trusted(0.9899, 0.0))
        self.assertFalse(idle._names_trusted(1.0, 0.0501))
        self.assertTrue(idle._names_trusted(1.0, 0.0))

    def test_untrusted_names_are_masked_and_overlap_is_dropped(self) -> None:
        result = idle.sweep([(0.0, 1.0, "A")], (0.0, 10.0), 100, 0)
        timeline = wave_timeline.TimelineData(
            window_us=10.0,
            spans=[],
            events=[],
            draws=[],
            barriers=[],
            engines=[],
            leave_one_out={},
        )
        places, total, _ = idle._build_places(result, timeline, False, 10, [])
        self.assertEqual(total, 1)
        self.assertEqual(places[0]["pass_before"], "uncertain")
        self.assertEqual(places[0]["pass_after"], "none")
        self.assertEqual(idle._passes_table(result, False)[0]["name"], "uncertain")
        self.assertIsNone(idle._passes_table(result, False)[0]["overlap_us"])

    def test_without_end_share_is_allowed_at_0_1_percent_and_refused_above(self) -> None:
        def timeline(waves: int, without_end: int, ends_without_start: int = 0):
            return wave_timeline.TimelineData(
                window_us=10.0,
                spans=[],
                events=[],
                draws=[],
                barriers=[],
                engines=[
                    {
                        "index": 0,
                        "shader_engine": 1,
                        "simd_count": 2,
                        "wave_starts": waves,
                        "without_end": without_end,
                        "ends_without_start": ends_without_start,
                        "first_clock": 0,
                        "last_clock": 10,
                        "clock_points": 2,
                    }
                ],
                leave_one_out={},
            )

        idle._validate_timeline(timeline(1000, 1), 0, 10, {1: 2})
        idle._validate_timeline(timeline(1000, 0, 1), 0, 10, {1: 2})
        with self.assertRaisesRegex(idle.IdleError, "have no end"):
            idle._validate_timeline(timeline(1000, 2), 0, 10, {1: 2})


class EventTests(unittest.TestCase):
    def test_events_in_a_gap_with_and_without(self) -> None:
        with_events = idle._event_summary([1.0, 2.0, 9.0], [[0.0, 10.0]])
        self.assertEqual(with_events["events"], 3)
        self.assertAlmostEqual(with_events["longest_silence_us"], 7.0)
        self.assertEqual(
            set(with_events),
            {"no_shader_work_us", "events", "events_per_us_per_engine", "longest_silence_us"},
        )
        busy = idle._event_summary([0.1, 0.2, 0.3], [[0.0, 1.0]])
        self.assertAlmostEqual(busy["events_per_us_per_engine"], 3.0)
        self.assertAlmostEqual(busy["longest_silence_us"], 0.7)
        without = idle._event_summary([], [[0.0, 10.0]])
        self.assertEqual(without["events"], 0)
        self.assertAlmostEqual(without["longest_silence_us"], 10.0)
        self.assertAlmostEqual(without["events_per_us_per_engine"], 0.0)
        one_each = idle._event_summary([0.5], [[0.0, 1.0]])
        self.assertAlmostEqual(one_each["events_per_us_per_engine"], 1.0)
        two_engines_at_limit = idle._event_summary([0.2, 0.7], [[0.0, 1.0]], engine_count=2)
        self.assertAlmostEqual(two_engines_at_limit["events_per_us_per_engine"], 1.0)
        two_engines_above = idle._event_summary([0.1, 0.2, 0.7, 0.8], [[0.0, 1.0]], engine_count=2)
        self.assertAlmostEqual(two_engines_above["events_per_us_per_engine"], 2.0)

    def test_barrier_without_flags_but_with_layout_transitions_still_says_unknown(self) -> None:
        entries = idle._barrier_entries([("end", 1.0, (), 3)], 0.0, 2.0)
        self.assertTrue(entries[0]["wait_type_unknown"])
        self.assertIn("barrier recorded, wait type not known", idle._barrier_text(entries[0]))
        self.assertIn("layout transitions 3", idle._barrier_text(entries[0]))

    def test_a_start_and_end_marker_count_as_one_barrier(self) -> None:
        entries = idle._barrier_entries(
            [("start", 1.0, 7, False), ("end", 2.0, ("ps_partial_flush", "flush_cb"), 0)],
            0.0,
            3.0,
        )
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["reason"], 7)
        self.assertEqual(entries[0]["flags"], ["ps_partial_flush", "flush_cb"])


class PlaceDetailTests(unittest.TestCase):
    def test_longest_wave_takes_the_largest_overlap_and_its_full_duration(self) -> None:
        places = [{"begin_us": 1.0, "duration_us": 8.0}]
        spans = [(0.0, 10.0, "P"), (1.0, 2.0, "Q")]
        waves = idle_places.longest_waves(places, spans, ["pixel", "geometry"])
        self.assertEqual(
            waves,
            [{"pass": "P", "stage": "pixel", "overlap_us": 8.0, "duration_us": 10.0}],
        )
        away = [{"begin_us": 20.0, "duration_us": 1.0}]
        self.assertEqual(idle_places.longest_waves(away, spans, ["pixel", "geometry"]), [None])

    def test_wait_window_covers_one_microsecond_before_the_begin(self) -> None:
        waits = [
            (8.9, 7, 9.0),
            (9.0, 7, 2.0),
            (10.0, 45, 3.0),
            (13.5, 7, 4.0),
            (14.0, 7, 8.0),
        ]
        rows = idle_places.waits_in_place(waits, 10.0, 14.0)
        self.assertEqual(
            rows,
            [
                {"wait": "compute (CS_PARTIAL_FLUSH)", "count": 2, "front_end_quiet_us": 4.0},
                {"wait": "colour (FLUSH_AND_INV_CB_DATA_TS)", "count": 1, "front_end_quiet_us": 3.0},
            ],
        )
        self.assertEqual(idle_places.waits_in_place(waits, 20.0, 21.0), [])

    def test_places_carry_longest_wave_and_waits_and_render_them(self) -> None:
        spans = [(0.0, 10.0, "P")]
        result = idle.sweep(spans, (0.0, 10.0), 100, 5)
        timeline = wave_timeline.TimelineData(
            window_us=10.0,
            spans=spans,
            events=[],
            draws=[],
            barriers=[],
            engines=[],
            leave_one_out={},
            span_stages=["compute"],
            waits=[(4.0, 7, 2.5)],
        )
        places, total, _ = idle._build_places(result, timeline, True, 10, [])
        self.assertEqual(total, 1)
        place = places[0]
        self.assertEqual(
            place["longest_wave"],
            {"pass": "P", "stage": "compute", "overlap_us": 10.0, "duration_us": 10.0},
        )
        self.assertEqual(
            place["waits"],
            [{"wait": "compute (CS_PARTIAL_FLUSH)", "count": 1, "front_end_quiet_us": 2.5}],
        )
        self.assertEqual(
            idle._longest_wave_text(place["longest_wave"]),
            "longest wave: P compute, 10.0 us here of 10.0 us",
        )
        self.assertEqual(
            idle._waits_text(place["waits"]),
            "waits written here: compute (CS_PARTIAL_FLUSH) x1, front end then quiet 2.5 us",
        )
        self.assertEqual(idle._longest_wave_text(None), "longest wave: none")
        self.assertEqual(
            idle._waits_text([]),
            "no wait written here: the capture does not show the cause",
        )
        untrusted, _, _ = idle._build_places(result, timeline, False, 10, [])
        self.assertEqual(untrusted[0]["longest_wave"]["pass"], "uncertain")
        self.assertEqual(untrusted[0]["longest_wave"]["stage"], "compute")

    def test_wait_lines_come_from_the_marker_stream_with_four_following_gaps(self) -> None:
        text = (
            "C\t0\t0\nC\t16\t16\nF\t1\t7\nM\tmarker\t2\t3\t2\nM\tmarker\t3\t7\t3\n"
            "F\t4\t53\nF\t8\t53\nF\t15\t53\n"
        )
        with mock.patch.object(wave_timeline, "run_walker_waves", return_value=[(text, b"")]):
            timeline = wave_timeline.build_timeline(
                Path("capture"), [(0, 1)], [0], "", Path("walker"), 0, 16, 1.0
            )
        self.assertEqual(timeline.waits, [(1.0, 7, 4.0)])
        self.assertGreater(len(timeline.barriers), 0)

    def test_wait_lines_come_only_from_the_marker_stream(self) -> None:
        first = "C\t0\t0\nC\t10\t10\nF\t1\t7\n"
        second = (
            "C\t0\t0\nC\t10\t10\nF\t2\t45\nM\tmarker\t2\t3\t3\nM\tmarker\t3\t7\t4\nF\t5\t53\n"
        )
        with mock.patch.object(wave_timeline, "run_walker_waves", return_value=[(first, b""), (second, b"")]):
            timeline = wave_timeline.build_timeline(
                Path("capture"), [(0, 1), (1, 2)], [0, 0], "", Path("walker"), 0, 10, 1.0
            )
        self.assertEqual(timeline.waits, [(2.0, 45, 1.0)])

    def test_timeline_spans_carry_their_stage(self) -> None:
        text = "C\t0\t0\nC\t10\t10\n"
        waves = b"".join(
            wave_timeline.WAVE_RECORD.pack(start, end, 0x100, wave_type << 16)
            for start, end, wave_type in ((0, 2, 0), (2, 4, 2), (4, 6, 6))
        )
        with mock.patch.object(wave_timeline, "run_walker_waves", return_value=[(text, waves)]):
            timeline = wave_timeline.build_timeline(
                Path("capture"), [(0, 1)], [0], "", Path("walker"), 0, 10, 1.0
            )
        self.assertEqual([span[:2] for span in timeline.spans], [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)])
        self.assertEqual(timeline.span_stages, ["pixel", "geometry", "compute"])


class CompilerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not shutil.which("g++"):
            raise unittest.SkipTest("needs a C++ compiler")
        cls.folder = tempfile.TemporaryDirectory(prefix="rgp-analyzer-test-idle-")
        cls.addClassCleanup(cls.folder.cleanup)
        cls.walker = Path(cls.folder.name) / "sqtt-hot"
        source = hot.repo_root() / "native" / "sqtt_hot" / "main.cpp"
        subprocess.run(["g++", "-std=c++17", "-O1", str(source), "-o", str(cls.walker)], check=True)
        cls.counter = 0

    def run_streams(self, *streams: bytes) -> tuple[list[tuple[str, bytes]], Path]:
        type(self).counter += 1
        capture = Path(self.folder.name) / f"capture-{type(self).counter}"
        capture.write_bytes(b"".join(streams))
        places, offset = [], 0
        for data in streams:
            places.append((offset, len(data)))
            offset += len(data)
        table = make_code().table()
        return wave_timeline.run_walker_waves(capture, places, table, self.walker), capture

    def idle_for(self, data_list: list[bytes], *, report: dict | None = None, options: IdleOptions | None = None):
        type(self).counter += 1
        capture = Path(self.folder.name) / f"capture-{type(self).counter}"
        capture.write_bytes(b"".join(data_list))
        if report is None:
            report = make_report(data_list)
        session = CaptureSession(path=capture, report=report)
        with mock.patch.object(hot, "read_code", return_value=make_code()):
            return idle.idle_payload(session, options or IdleOptions(helper=self.walker))


class WalkerWaveTests(CompilerCase):
    def test_waves_file_records_clock_points_events_and_orphans(self) -> None:
        stream = ClockStream()
        stream.clock(1000)
        stream.start(0, simd=(0, 0, 0), wave_type=0, threads=64)
        stream.gap(20)
        stream.event(0x61)
        stream.event(0xE1)
        stream.gap(80)
        stream.clock(2000)
        stream.end(0, simd=(0, 0, 0))
        stream.end(1, simd=(0, 0, 0))
        outputs, _ = self.run_streams(stream.data())
        text, data = outputs[0]
        clock_points, _writes, events, orphans = wave_timeline.parse_stream_text(text)
        self.assertEqual(clock_points, [(0, 1000), (100, 2000)])
        self.assertEqual(events, [20])
        self.assertEqual(orphans, 1)
        records = list(wave_timeline.parse_wave_records(data))
        self.assertEqual(len(records), 1)
        start, end, program, simd, wave_type, threads = records[0]
        self.assertEqual((start, end, program, simd, wave_type, threads), (0, 100, 0, 0, 0, 64))

    def test_only_hardware_events_are_counted(self) -> None:
        stream = ClockStream()
        stream.clock(1000)
        stream.gap(10)
        stream.event(0xE1, event_type=0)
        stream.gap(10)
        stream.event(0x61, event_type=51)
        stream.gap(10)
        stream.event(0x61, event_type=40)
        stream.gap(70)
        stream.clock(2000)
        outputs, _ = self.run_streams(stream.data())
        _clock_points, _writes, events, _orphans = wave_timeline.parse_stream_text(outputs[0][0])
        self.assertEqual(events, [30])

    def test_event_register_writes_become_wait_lines(self) -> None:
        stream = ClockStream()
        stream.clock(1000)
        stream.gap(10)
        stream.register(0xFF, 0x07)
        stream.gap(90)
        stream.clock(2000)
        outputs, _ = self.run_streams(stream.data())
        text, _ = outputs[0]
        self.assertIn("F\t10\t7", text)
        front_times, waits = wave_timeline.parse_wait_lines(text)
        self.assertEqual(front_times, [10])
        self.assertEqual(waits, [(0, 7)])

    def test_wave_record_carries_simd_type_threads(self) -> None:
        stream = ClockStream()
        stream.start(2, simd=(0, 0, 1), wave_type=6, threads=32)
        stream.gap(30)
        stream.end(2, simd=(0, 0, 1))
        outputs, _ = self.run_streams(stream.data())
        text, data = outputs[0]
        records = list(wave_timeline.parse_wave_records(data))
        self.assertEqual(records, [(0, 30, 0, 1, 6, 32)])

    def test_clock_packet_does_not_move_stream_time(self) -> None:
        plain = ClockStream()
        plain.start(0)
        plain.gap(50)
        plain.gap(50)
        plain.end(0)
        with_clock = ClockStream()
        with_clock.start(0)
        with_clock.gap(50)
        with_clock.clock(999)
        with_clock.gap(50)
        with_clock.end(0)
        outputs, _ = self.run_streams(plain.data(), with_clock.data())
        plain_records = list(wave_timeline.parse_wave_records(outputs[0][1]))
        clock_records = list(wave_timeline.parse_wave_records(outputs[1][1]))
        self.assertEqual(plain_records[0][:2], (0, 100))
        self.assertEqual(clock_records[0][:2], (0, 100))
        clock_points, _, _, _ = wave_timeline.parse_stream_text(outputs[1][0])
        self.assertEqual(clock_points, [(50, 999)])

    def test_markers_with_waves_get_their_stream_time(self) -> None:
        stream = ClockStream()
        stream.gap(15)
        stream.program(BASE)
        outputs, _ = self.run_streams(stream.data())
        text, _ = outputs[0]
        program_lines = [line for line in text.splitlines() if line.startswith("M\tprogram\t")]
        self.assertEqual(len(program_lines), 1)
        self.assertEqual(len(program_lines[0].split("\t")), 5)
        clock_points, writes, _, _ = wave_timeline.parse_stream_text(text)
        self.assertEqual(clock_points, [])
        self.assertIn(("program", 0, BASE, 15), writes)


class CounterTests(unittest.TestCase):
    @staticmethod
    def derived(*, l0_requests: list[float] | None = None, l0_hits: list[float] | None = None) -> dict:
        length = 14
        requests = l0_requests if l0_requests is not None else [0.0] * length
        hits = l0_hits if l0_hits is not None else [0.0] * length
        l0 = {
            "name": "L0 cache hit",
            "values": [0.0] * length,
            "components": [
                {"name": "Requests", "values": requests},
                {"name": "Hits", "values": hits},
                {"name": "Misses", "values": [0.0] * length},
            ],
        }
        return {
            "status": "ok",
            "timestamps": {
                "samples": [index * 1000 for index in range(length)],
                "median_delta_ticks": 1000,
                "timestamp_frequency_hz": 100_000_000,
            },
            "counters": [l0],
        }

    def test_hitrate_is_sum_of_hits_over_sum_of_requests(self) -> None:
        requests = [0.0] * 14
        hits = [0.0] * 14
        requests[2], hits[2] = 40.0, 30.0
        requests[3], hits[3] = 60.0, 0.0
        derived = self.derived(l0_requests=requests, l0_hits=hits)
        spans = [(0.0, 80.0, "P")]
        result = pass_counters.analyze_counters(
            derived,
            spans,
            window_us=130.0,
            submit_start=0,
            ticks_per_us=100.0,
            capacity=10,
            pass_own_us={"P": 80.0},
        )
        entry = result["passes"]["P"]
        self.assertEqual(entry["samples"], 6)
        self.assertFalse(entry["too_few"])
        self.assertAlmostEqual(entry["coverage"], 60.0 / 80.0)
        l0 = entry["hitrates"][0]
        self.assertEqual(l0["hits"], 30.0)
        self.assertEqual(l0["requests"], 100.0)
        self.assertAlmostEqual(l0["rate"], 0.30)
        self.assertNotAlmostEqual(l0["rate"], 0.375)

    def test_sample_with_two_passes_does_not_count(self) -> None:
        derived = self.derived()
        spans = []
        for index in range(8):
            start = index * 10.0
            spans.append((start, start + 10.0, "P"))
            spans.append((start, start + 10.0, "Q"))
        result = pass_counters.analyze_counters(
            derived,
            spans,
            window_us=130.0,
            submit_start=0,
            ticks_per_us=100.0,
            capacity=10,
            pass_own_us={"P": 80.0, "Q": 80.0},
        )
        self.assertTrue(result["passes"]["P"]["too_few"])
        self.assertEqual(result["passes"]["P"]["samples"], 0)
        self.assertTrue(result["passes"]["Q"]["too_few"])
        self.assertEqual(result["passes"]["Q"]["samples"], 0)

    def test_isolated_zero_wave_samples_pass_the_control(self) -> None:
        result = pass_counters.analyze_counters(
            self.derived(),
            [(0.0, 20.0, "P"), (30.0, 50.0, "P"), (60.0, 80.0, "P"), (90.0, 130.0, "P")],
            window_us=130.0,
            submit_start=0,
            ticks_per_us=100.0,
            capacity=10,
            pass_own_us={},
        )
        self.assertEqual(result["control"]["zero_wave_samples"], 3)

    def test_busy_line_is_explained(self) -> None:
        lines = idle._counter_lines(
            {
                "available": True,
                "control": {"zero_l0_requests": 0, "zero_wave_samples": 0, "share": 1.0},
                "passes": {},
            }
        )
        self.assertIn("Busy is high in almost every pass and tells them apart poorly.", lines)

    def test_failed_zero_wave_control_is_refused(self) -> None:
        requests = [0.0] * 14
        requests[10] = 5.0
        derived = self.derived(l0_requests=requests)
        with self.assertRaisesRegex(idle.IdleError, "SPM control failed"):
            pass_counters.analyze_counters(
                derived,
                [(0.0, 80.0, "P")],
                window_us=130.0,
                submit_start=0,
                ticks_per_us=100.0,
                capacity=10,
                pass_own_us={"P": 80.0},
            )


class RefusalTests(CompilerCase):
    def test_other_chip_is_refused(self) -> None:
        report = make_report([b"x"], chip="GFXIP_12")
        session = CaptureSession(path=Path("x"), report=report)
        with self.assertRaisesRegex(idle.IdleError, "GFXIP_12"):
            idle.idle_payload(session, IdleOptions(helper=self.walker))

    def test_no_submit_timestamp_is_refused(self) -> None:
        with self.assertRaisesRegex(idle.IdleError, "CMDBUF_SUBMIT"):
            self.idle_for([b"x"], report=make_report([b"x"], submit=None))

    def test_stream_that_does_not_cover_the_window_is_refused(self) -> None:
        stream = ClockStream()
        stream.clock(1010)
        stream.gap(10)
        stream.clock(1990)
        with self.assertRaisesRegex(idle.IdleError, "does not cover the window"):
            self.idle_for([stream.data()])

    def test_fewer_followed_engines_than_active_is_refused(self) -> None:
        report = make_report([b"x"], active_ses=[1, 2], descs=[{"shader_engine_index": 1}])
        with self.assertRaisesRegex(idle.IdleError, "active shader engines"):
            self.idle_for([b"x"], report=report)

    def test_engine_with_too_few_simds_is_refused(self) -> None:
        stream = ClockStream()
        stream.clock(1000)
        stream.start(0, simd=(0, 0, 0))
        stream.gap(100)
        stream.clock(2000)
        stream.end(0, simd=(0, 0, 0))
        with self.assertRaisesRegex(idle.IdleError, "SIMDs"):
            self.idle_for([stream.data()])

    def test_wave_without_end_is_refused(self) -> None:
        stream = ClockStream()
        stream.clock(1000)
        stream.start(0, simd=(0, 0, 0))
        stream.start(0, simd=(0, 0, 1))
        stream.gap(100)
        stream.clock(2000)
        stream.end(0, simd=(0, 0, 1))
        with self.assertRaisesRegex(idle.IdleError, "have no end"):
            self.idle_for([stream.data()])

    def test_end_without_start_is_refused(self) -> None:
        stream = ClockStream()
        stream.clock(1000)
        stream.start(0, simd=(0, 0, 0))
        stream.start(0, simd=(0, 0, 1))
        stream.gap(100)
        stream.clock(2000)
        stream.end(0, simd=(0, 0, 0))
        stream.end(0, simd=(0, 0, 1))
        stream.end(5, simd=(0, 0, 0))
        with self.assertRaisesRegex(idle.IdleError, "ends have no start"):
            self.idle_for([stream.data()])

    def test_peak_above_capacity_is_refused(self) -> None:
        stream = ClockStream()
        stream.clock(1000)
        stream.start(0, simd=(0, 0, 0))
        stream.start(1, simd=(0, 0, 0))
        stream.start(0, simd=(0, 0, 1))
        stream.gap(100)
        stream.clock(2000)
        stream.end(0, simd=(0, 0, 0))
        stream.end(1, simd=(0, 0, 0))
        stream.end(0, simd=(0, 0, 1))
        report = make_report([stream.data()], wavefronts_per_simd=1)
        with self.assertRaisesRegex(idle.IdleError, "capacity"):
            self.idle_for([stream.data()], report=report)

    def test_small_capture_gives_the_expected_sections(self) -> None:
        report = make_report([clocked_stream()])
        payload = self.idle_for([clocked_stream()], report=report)
        self.assertAlmostEqual(payload["window_us"], 10.0)
        self.assertEqual(payload["capacity"], 32)
        self.assertAlmostEqual(payload["totals"]["no_shader_work_us"], 0.0)
        self.assertAlmostEqual(payload["totals"]["mean_waves"], 2.0)
        self.assertFalse(payload["passes_trusted"])
        self.assertIsNone(payload["totals"]["overlap_us"])
        self.assertEqual(payload["passes"][0]["name"], "uncertain")
        self.assertFalse(payload["counters"]["available"])
        text = idle.render_idle(payload)
        self.assertIn("No SPM counters", text)
        self.assertIn("overlap not shown: pass names are uncertain", text)
        self.assertIn("pass names uncertain", text)
        self.assertIn("A wait line shows what the front end had to wait for", text)

    def places_stream(self) -> bytes:
        stream = ClockStream()
        stream.clock(1000)
        stream.gap(10)
        stream.label("zone")
        stream.gap(10)
        stream.program(BASE)
        stream.draw()
        stream.gap(10)
        stream.words(0x03, 7)  # barrier start, reason 7
        stream.gap(10)
        stream.words(0x04 | 1 << 29, 1 << 6)  # barrier end: ps_partial_flush, flush_cb
        stream.gap(10)
        stream.loop_wave(rounds=1, wait=4)  # 50..60, placed, pass zone
        stream.start(0, simd=(0, 0, 1))  # 60..70, not followed
        stream.gap(10)
        stream.end(0, simd=(0, 0, 1))
        stream.loop_wave(rounds=1, wait=4)  # 70..80, placed, pass zone
        stream.gap(5)
        stream.event(0x61)  # 85, in the gap after the waves
        stream.gap(35)
        stream.clock(2200)
        return stream.data()

    def test_places_names_barriers_events_pairs_and_top(self) -> None:
        data = self.places_stream()
        report = make_report([data], wavefronts_per_simd=1)
        payload = self.idle_for([data], report=report)
        self.assertTrue(payload["passes_trusted"])
        self.assertEqual(payload["places_total"], 2)
        self.assertEqual(len(payload["places"]), 2)
        first, second = payload["places"]
        self.assertEqual(first["pass_before"], "none")
        self.assertEqual(first["pass_after"], "zone")
        self.assertEqual(second["pass_before"], "zone")
        self.assertEqual(second["pass_after"], "none")
        self.assertEqual(first["last_draw_label"], None)
        self.assertEqual(second["last_draw_label"], "zone")
        self.assertEqual(len(first["barriers"]), 1)
        self.assertEqual(first["barriers"][0]["reason"], 7)
        self.assertEqual(first["barriers"][0]["flags"], ["ps_partial_flush", "flush_cb"])
        self.assertEqual(first["events"]["events"], 0)
        self.assertNotIn("work", first["events"])
        self.assertIsNone(first["longest_wave"])
        self.assertEqual(first["waits"], [])
        self.assertEqual(second["events"]["events"], 1)
        self.assertNotIn("work", second["events"])
        self.assertAlmostEqual(second["events"]["events_per_us_per_engine"], 0.5)
        self.assertAlmostEqual(second["events"]["longest_silence_us"], 1.5)
        pairs = {(pair["before"], pair["after"]): pair for pair in payload["pairs"]}
        self.assertEqual(set(pairs), {("none", "zone"), ("zone", "none")})
        self.assertEqual(pairs[("none", "zone")]["count"], 1)
        self.assertAlmostEqual(pairs[("none", "zone")]["duration_us"], first["duration_us"])
        self.assertAlmostEqual(pairs[("none", "zone")]["no_shader_work_us"], first["no_shader_work_us"])
        self.assertEqual(payload["passes"][0]["name"], "zone")
        self.assertAlmostEqual(payload["passes"][0]["own_us"], 3.0)
        self.assertAlmostEqual(payload["passes"][0]["avg_waves"], 1.0)
        self.assertAlmostEqual(payload["totals"]["overlap_us"], 0.0)
        text = idle.render_idle(payload)
        self.assertIn("pass names trusted", text)
        self.assertIn("at least 0.0 us", text)
        self.assertIn("pass before: none; after: zone", text)
        self.assertIn("pass before: zone; after: none", text)
        self.assertIn("last draw label before: zone", text)
        self.assertIn("barriers inside: 1", text)
        self.assertIn("start reason 7", text)
        self.assertIn("ps_partial_flush, flush_cb", text)
        self.assertIn("longest wave: none", text)
        self.assertIn("no wait written here: the capture does not show the cause", text)
        self.assertIn(
            "     events in the no-shader-work part: 1 (0.50/us per engine), longest silence 1.50 us",
            text.splitlines(),
        )
        self.assertIn("zone -> none: 1 places,", text)
        self.assertIn("none -> zone: 1 places,", text)
        self.assertIn("zone: 3.0 us, average 1 waves, overlap at least 0.0 us", text)
        short = self.idle_for([data], report=report, options=IdleOptions(helper=self.walker, top=1))
        self.assertEqual(len(short["places"]), 1)
        self.assertIn("longest 1 of 2", idle.render_idle(short))

    def test_places_with_many_events_and_without_draw_no_work_conclusion(self) -> None:
        stream = ClockStream()
        stream.clock(1000)
        stream.gap(10)
        stream.label("zone")
        stream.gap(10)
        stream.program(BASE)
        stream.draw()
        stream.gap(10)
        stream.words(0x03, 7)  # barrier start, reason 7
        stream.gap(10)
        stream.words(0x04 | 1 << 29, 1 << 6)  # barrier end: ps_partial_flush, flush_cb
        stream.gap(10)
        stream.loop_wave(rounds=1, wait=4)  # 50..60, placed, pass zone
        stream.start(0, simd=(0, 0, 1))  # 60..70, not followed
        stream.gap(10)
        stream.end(0, simd=(0, 0, 1))
        stream.loop_wave(rounds=1, wait=4)  # 70..80, placed, pass zone
        stream.gap(5)
        for _ in range(20):
            stream.event(0x61)  # 85, all in the gap after the waves
        stream.gap(35)
        stream.clock(2200)
        data = stream.data()
        report = make_report([data], wavefronts_per_simd=1)
        payload = self.idle_for([data], report=report)
        self.assertEqual(payload["places_total"], 2)
        without, many = payload["places"]
        self.assertEqual(without["events"]["events"], 0)
        self.assertEqual(many["events"]["events"], 20)
        self.assertGreater(many["events"]["events_per_us_per_engine"], 1.0)
        for place in (without, many):
            self.assertNotIn("work", place["events"])
        text = idle.render_idle(payload)
        serialized = json.dumps(payload)
        for banned in ("fixed-function", "nothing seen", "no work seen", "really idle"):
            self.assertNotIn(banned, text.lower())
            self.assertNotIn(banned, serialized.lower())
        self.assertIn("whether raster or depth work ran there is not visible in the capture", text)
        self.assertIn("events in the no-shader-work part: 20 ", text)
        self.assertIn("longest silence 1.50 us\n", text)

    def test_low_three_also_shows_the_five_percent_total(self) -> None:
        stream = ClockStream()
        stream.clock(1000)
        for simd_index in (0, 1):
            for slot in (0, 1):
                stream.start(slot=slot, simd=(0, 0, simd_index), wave_type=0, threads=64)
        stream.gap(100)
        stream.clock(2000)
        for simd_index in (0, 1):
            for slot in (0, 1):
                stream.end(slot=slot, simd=(0, 0, simd_index))
        data = stream.data()
        report = make_report([data], wavefronts_per_simd=50)
        three = self.idle_for([data], report=report, options=IdleOptions(helper=self.walker, low=3))
        self.assertAlmostEqual(three["totals"]["low_us"], 0.0)
        self.assertAlmostEqual(three["totals"]["low5_us"], 10.0)
        self.assertAlmostEqual(three["totals"]["low5_share"], 1.0)
        header = idle.render_idle(three).splitlines()[0]
        self.assertIn("0.0 us (0.0%) at most 3% of the slots", header)
        self.assertIn("10.0 us (100.0%) at most 5% of the slots", header)
        five = self.idle_for([data], report=report)
        self.assertNotIn("low5_us", five["totals"])
        self.assertEqual(idle.render_idle(five).splitlines()[0].count("at most 5% of the slots"), 1)
        self.assertEqual(five["places_total"], 1)
        wave = five["places"][0]["longest_wave"]
        self.assertEqual(wave["stage"], "pixel")
        self.assertAlmostEqual(wave["overlap_us"], 10.0)
        self.assertAlmostEqual(wave["duration_us"], 10.0)
        self.assertEqual(five["places"][0]["waits"], [])

    def test_pairs_add_up_duration_and_no_shader_work_and_sort_by_duration(self) -> None:
        spans = [
            (0.0, 1.0, "A"),
            (4.0, 5.0, "B"),
            (5.0, 6.0, "A"),
            (9.0, 10.0, "B"),
        ]
        result = idle.sweep(spans, (0.0, 12.0), 100, 0)
        timeline = wave_timeline.TimelineData(
            window_us=12.0,
            spans=spans,
            events=[],
            draws=[],
            barriers=[],
            engines=[],
            leave_one_out={},
        )
        places, total, pairs = idle._build_places(result, timeline, True, 10, [])
        self.assertEqual(total, 3)
        self.assertEqual(len(places), 3)
        self.assertEqual(pairs[0]["before"], "A")
        self.assertEqual(pairs[0]["after"], "B")
        self.assertEqual(pairs[0]["count"], 2)
        self.assertAlmostEqual(pairs[0]["duration_us"], 6.0)
        self.assertAlmostEqual(pairs[0]["no_shader_work_us"], 6.0)
        self.assertEqual(pairs[1]["before"], "B")
        self.assertEqual(pairs[1]["after"], "none")
        self.assertEqual(pairs[1]["count"], 1)
        self.assertAlmostEqual(pairs[1]["duration_us"], 2.0)
        self.assertAlmostEqual(pairs[1]["no_shader_work_us"], 2.0)


if __name__ == "__main__":
    unittest.main()
