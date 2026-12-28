"""Wave timeline of a gfx1100 RADV capture: stream clocks, waves and the pass of every wave.

The walker in ``native/sqtt_hot`` writes one fixed record per wave when it is given ``--waves FILE``. This module
reads those records and the walker's clock, event, wait and marker lines, turns stream time into the GPU timestamp
clock through the clock points the stream carries, and gives every wave the pass name of the draw or dispatch that
last used its shader (or, for a wave on an untraced SIMD, the pass its neighbours agree on).
"""

from __future__ import annotations

import bisect
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hot import HotError, _WALK_SECONDS, _run, _threads
from .idle_places import QUIET_GAPS, WAIT_TYPES
from .pass_markers import marker_events

#: One record: start stream time, end stream time (-1: never ended), program address (0: not followed or not
#: placed), and simd | type << 16 | threads << 24.
WAVE_RECORD = struct.Struct("<qqQQ")
WAVE_RECORD_SIZE = WAVE_RECORD.size
_CLOCK_MOD = 1 << 36
_CLOCK_HALF = 1 << 35


class IdleError(RuntimeError):
    """The capture cannot be answered from; the text says why."""


@dataclass(frozen=True)
class ClockPoint:
    stream_time: int
    clock: int


def align_clock_points(points: list[tuple[int, int]], submit_start: int) -> list[tuple[int, int]]:
    """Unwrap the low 36 bits of the GPU clock and put them in the submit's 2^36-tick period.

    The stream can cross a wrap of the 36-bit clock. A small fall of the clock without a wrap, or clock points out of
    stream order, are not monotonic and refused.
    """
    if len(points) < 2:
        raise IdleError("the stream does not cover the window: fewer than two clock points")
    unwrapped: list[tuple[int, int]] = []
    offset = 0
    previous_raw: int | None = None
    previous_time: int | None = None
    for stream_time, raw in points:
        if previous_time is not None and stream_time < previous_time:
            raise IdleError("clock points are not in stream order")
        if previous_raw is not None and raw < previous_raw:
            if previous_raw - raw > _CLOCK_HALF:
                offset += _CLOCK_MOD
            else:
                raise IdleError("clock is not monotonic")
        value = raw + offset
        if unwrapped and value < unwrapped[-1][1]:
            raise IdleError("clock is not monotonic")
        unwrapped.append((stream_time, value))
        previous_raw = raw
        previous_time = stream_time
    first = unwrapped[0][1]
    shift = ((submit_start - first + _CLOCK_HALF) // _CLOCK_MOD) * _CLOCK_MOD
    return [(stream_time, value + shift) for stream_time, value in unwrapped]


class Clock:
    """Stream time (shader clock cycles) to the GPU timestamp clock, linear between clock points."""

    def __init__(self, points: list[tuple[int, int]], submit_start: int) -> None:
        aligned = align_clock_points(points, submit_start)
        self._times = [item[0] for item in aligned]
        self._ticks = [item[1] for item in aligned]
        self.submit_start = submit_start
        self.first = self._ticks[0]
        self.last = self._ticks[-1]

    def ticks_at(self, stream_time: float) -> float:
        times = self._times
        ticks = self._ticks
        index = bisect.bisect_right(times, stream_time)
        index = min(max(index, 1), len(times) - 1)
        left_time = times[index - 1]
        right_time = times[index]
        left_tick = ticks[index - 1]
        right_tick = ticks[index]
        if right_time == left_time:
            return float(right_tick)
        fraction = (stream_time - left_time) / (right_time - left_time)
        return left_tick + fraction * (right_tick - left_tick)

    def us_at(self, stream_time: float, ticks_per_us: float) -> float:
        return (self.ticks_at(stream_time) - self.submit_start) / ticks_per_us


def parse_stream_text(text: str) -> tuple[
    list[tuple[int, int]], list[tuple[Any, ...]], list[int], int
]:
    """Clock points, marker writes, event stream times and ends without start from walker text output."""
    clock_points: list[tuple[int, int]] = []
    writes: list[tuple[Any, ...]] = []
    events: list[int] = []
    orphan_ends = 0
    for line in text.splitlines():
        fields = line.split("\t")
        if not fields:
            continue
        kind = fields[0]
        if kind == "C" and len(fields) >= 3:
            clock_points.append((int(fields[1]), int(fields[2], 0)))
        elif kind == "V" and len(fields) >= 2:
            events.append(int(fields[1]))
        elif kind == "E":
            orphan_ends += 1
        elif kind == "M" and len(fields) >= 4:
            source = fields[1]
            if source == "marker":
                number = int(fields[2])
                value = int(fields[3], 16)
                time = int(fields[4]) if len(fields) >= 5 else 0
                writes.append(("marker", number, value, time))
            elif source == "program":
                number = int(fields[2])
                value = int(fields[3], 16)
                time = int(fields[4]) if len(fields) >= 5 else 0
                writes.append(("program", number, value, time))
    return clock_points, writes, events, orphan_ends


def parse_wait_lines(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Front-end write stream times in order and the wait writes among them from walker text output.

    The front-end writes are the F lines (event register 0xff), M marker and M program lines. The second list holds
    ``(index into the front-end write times, event type)`` for F lines of the wait types.
    """
    front_times: list[int] = []
    waits: list[tuple[int, int]] = []
    for line in text.splitlines():
        fields = line.split("\t")
        if not fields:
            continue
        kind = fields[0]
        if kind == "F" and len(fields) >= 3:
            front_times.append(int(fields[1]))
            wait_type = int(fields[2])
            if wait_type in WAIT_TYPES:
                waits.append((len(front_times) - 1, wait_type))
        elif kind == "M" and len(fields) >= 5 and fields[1] in ("marker", "program"):
            front_times.append(int(fields[4]))
    return front_times, waits


def wait_records(
    front_times: list[int],
    raw_waits: list[tuple[int, int]],
    clock: "Clock",
    ticks_per_us: float,
) -> list[tuple[float, int, float]]:
    """Wait lines as ``(time_us, event type, front_end_quiet_us)``.

    The quiet figure is the longest gap between consecutive front-end writes from the wait write over the next four
    front-end writes that follow it.
    """
    front_us = [clock.us_at(time, ticks_per_us) for time in front_times]
    records: list[tuple[float, int, float]] = []
    count = len(front_us)
    for index, wait_type in raw_waits:
        last = min(index + QUIET_GAPS, count - 1)
        gaps = [front_us[position] - front_us[position - 1] for position in range(index + 1, last + 1)]
        records.append((front_us[index], wait_type, max(gaps, default=0.0)))
    return records


def parse_wave_records(data: bytes):
    if len(data) % WAVE_RECORD_SIZE:
        raise IdleError("the waves file is truncated")
    for start, end, program, meta in WAVE_RECORD.iter_unpack(data):
        simd = meta & 0xFFFF
        wave_type = (meta >> 16) & 0xFF
        threads = (meta >> 24) & 0xFF
        yield start, end, program, simd, wave_type, threads


def _stage_of_type(wave_type: int) -> int:
    """0 pixel, 1 geometry, 2 compute: the same order as the walker and hot."""
    if wave_type == 2:
        return 1
    if wave_type == 6:
        return 2
    return 0


_STAGE_NAMES = ("pixel", "geometry", "compute")


def assign_passes(
    waves: list[tuple[float, float, int, int]],
    draws: list[tuple[float, str, int, tuple[int, ...], str | None]],
) -> tuple[list[tuple[float, float, str | None]], dict[str, int]]:
    """Give every wave a pass name or None when it is not certain.

    ``waves`` holds ``(start, end, program, type)``; ``draws`` holds
    ``(time, name, event, programs, driver_command)``. A followed wave gets the name of the last draw or dispatch
    with its shader on or before its start. A wave that was not followed gets the name of its previous and next
    followed wave of the same kind on the same engine when those two agree, else None. The leave-one-out check
    hides each followed wave and asks whether its neighbours agree on its name.
    """
    draw_times: dict[int, list[float]] = {}
    draw_names: dict[int, list[str]] = {}
    for time, name, _event, programs, _command in draws:
        for program in programs:
            draw_times.setdefault(program, []).append(time)
            draw_names.setdefault(program, []).append(name)
    followed_names: list[str | None] = [None] * len(waves)
    followed_by_stage: dict[int, list[tuple[float, int, str | None]]] = {}
    followed = [False] * len(waves)
    for index, (start, _end, program, wave_type) in enumerate(waves):
        if not program:
            continue
        followed[index] = True
        times = draw_times.get(program)
        name: str | None = None
        if times:
            place = bisect.bisect_right(times, start) - 1
            if place >= 0:
                name = draw_names[program][place]
        followed_names[index] = name
        stage = _stage_of_type(wave_type)
        followed_by_stage.setdefault(stage, []).append((start, index, name))

    stage_lists: dict[int, tuple[list[float], list[str | None]]] = {}
    check_total = 0
    check_ok = 0
    for stage, items in followed_by_stage.items():
        items.sort(key=lambda item: item[0])
        starts = [item[0] for item in items]
        names = [item[2] for item in items]
        stage_lists[stage] = (starts, names)
        for middle in range(1, len(names) - 1):
            if names[middle - 1] == names[middle + 1]:
                check_total += 1
                if names[middle] == names[middle - 1]:
                    check_ok += 1

    spans: list[tuple[float, float, str | None]] = []
    missing = object()
    for index, (start, end, program, wave_type) in enumerate(waves):
        if followed[index]:
            name = followed_names[index]
        else:
            name = None
            stage = _stage_of_type(wave_type)
            entry = stage_lists.get(stage)
            if entry is not None:
                starts, names = entry
                place = bisect.bisect_left(starts, start)
                previous = names[place - 1] if place > 0 else missing
                following = names[place] if place < len(names) else missing
                if previous is not missing and following is not missing and previous == following:
                    name = previous
        spans.append((start, end, name))
    return spans, {"total": check_total, "ok": check_ok}


def run_walker_waves(
    capture: Path,
    streams: list[tuple[int, int]],
    table: str,
    walker: Path,
    extra_arguments: list[str] | None = None,
) -> list[tuple[str, bytes]]:
    """Run the walker with --markers --waves on every stream; return its text and wave records per stream."""
    try:
        with tempfile.TemporaryDirectory(prefix="rgp-analyzer-idle-") as folder:
            table_path = Path(folder) / "table"
            table_path.write_text(table)

            def run(index: int) -> tuple[str, bytes]:
                offset, size = streams[index]
                waves_path = Path(folder) / f"waves-{index}.bin"
                command = [
                    str(walker),
                    str(table_path),
                    str(capture),
                    str(offset),
                    str(size),
                    "--markers",
                    "--waves",
                    str(waves_path),
                    *(extra_arguments or []),
                ]
                result = _run(command, _WALK_SECONDS)
                if result.returncode:
                    raise IdleError(f"the walker failed on stream {index}: {result.stderr.strip()}")
                return result.stdout, waves_path.read_bytes()

            with ThreadPoolExecutor(_threads()) as pool:
                return list(pool.map(run, range(len(streams))))
    except HotError as error:
        raise IdleError(str(error)) from error


@dataclass
class TimelineData:
    """All engines of one capture, in microseconds from the start of the submit window."""

    window_us: float
    spans: list[tuple[float, float, str | None]]
    events: list[float]
    draws: list[tuple[float, str, int, tuple[int, ...], str | None]]
    barriers: list[tuple[str, float, Any, ...]]
    engines: list[dict[str, Any]]
    leave_one_out: dict[str, int] = field(default_factory=dict)
    #: Wave time in the window by (pass name, stage) and program address; address 0 holds the waves not followed.
    program_us: dict[tuple[str | None, int], dict[int, float]] = field(default_factory=dict)
    #: ``pixel``, ``geometry`` or ``compute`` of each span, parallel to ``spans``.
    span_stages: list[str] = field(default_factory=list)
    #: Wait lines of the marker stream: (time us, event type, longest front-end gap after it in us).
    waits: list[tuple[float, int, float]] = field(default_factory=list)


def build_timeline(
    capture: Path,
    streams: list[tuple[int, int]],
    se_by_stream: list[int | None],
    table: str,
    walker: Path,
    submit_start: int,
    submit_end: int,
    ticks_per_us: float,
) -> TimelineData:
    """Read every engine stream, convert its times and assign passes to its waves."""
    outputs = run_walker_waves(capture, streams, table, walker)
    window_us = (submit_end - submit_start) / ticks_per_us
    all_spans: list[tuple[float, float, str | None]] = []
    all_stages: list[str] = []
    all_events: list[float] = []
    program_us: dict[tuple[str | None, int], dict[int, float]] = {}
    report_draws: list[tuple[float, str, int, tuple[int, ...], str | None]] = []
    report_barriers: list[tuple[str, float, Any, ...]] = []
    report_waits: list[tuple[float, int, float]] = []
    have_report_markers = False
    engines: list[dict[str, Any]] = []
    total_check = 0
    total_ok = 0

    for index, (text, data) in enumerate(outputs):
        clock_points, raw_writes, raw_events, orphan_ends = parse_stream_text(text)
        front_times, raw_waits = parse_wait_lines(text)
        clock = Clock(clock_points, submit_start)
        writes = [
            (source, number, value, clock.us_at(time, ticks_per_us))
            for source, number, value, time in raw_writes
        ]
        draws: list[tuple[float, str, int, tuple[int, ...], str | None]] = []
        barriers: list[tuple[str, float, Any, ...]] = []
        for record in marker_events(writes):
            if record[0] == "draw":
                draws.append((record[1], record[2], record[3], record[4], record[5]))
            elif record[0] == "barrier_start":
                barriers.append(("start", record[1], record[2], record[3]))
            elif record[0] == "barrier_end":
                barriers.append(("end", record[1], record[2], record[3]))
        if not have_report_markers and (draws or barriers):
            report_draws = draws
            report_barriers = barriers
            report_waits = wait_records(front_times, raw_waits, clock, ticks_per_us)
            have_report_markers = True

        events = [
            clock.us_at(time, ticks_per_us)
            for time in raw_events
        ]
        all_events.extend(time for time in events if 0.0 <= time <= window_us)

        waves: list[tuple[float, float, int, int]] = []
        simd_ids: set[int] = set()
        starts = 0
        without_end = 0
        for start_cycles, end_cycles, program, simd, wave_type, _threads in parse_wave_records(data):
            starts += 1
            simd_ids.add(simd)
            if end_cycles < 0:
                without_end += 1
                continue
            start_us = clock.us_at(start_cycles, ticks_per_us)
            end_us = clock.us_at(end_cycles, ticks_per_us)
            if end_us < start_us:
                end_us = start_us
            waves.append((start_us, end_us, program, wave_type))

        spans, check = assign_passes(waves, draws)
        total_check += check["total"]
        total_ok += check["ok"]
        for (start_us, end_us, name), (_start, _end, program, wave_type) in zip(spans, waves):
            if end_us > 0.0 and start_us < window_us and end_us > start_us:
                left, right = max(start_us, 0.0), min(end_us, window_us)
                all_spans.append((left, right, name))
                all_stages.append(_STAGE_NAMES[_stage_of_type(wave_type)])
                programs = program_us.setdefault((name, _stage_of_type(wave_type)), {})
                programs[program] = programs.get(program, 0.0) + right - left

        engines.append(
            {
                "index": index,
                "shader_engine": se_by_stream[index] if index < len(se_by_stream) else None,
                "simd_count": len(simd_ids),
                "wave_starts": starts,
                "without_end": without_end,
                "ends_without_start": orphan_ends,
                "first_clock": clock.first,
                "last_clock": clock.last,
                "clock_points": len(clock_points),
            }
        )
        del waves, spans, writes, raw_writes

    return TimelineData(
        window_us=window_us,
        spans=all_spans,
        events=all_events,
        draws=report_draws,
        barriers=report_barriers,
        engines=engines,
        leave_one_out={"total": total_check, "ok": total_ok},
        program_us=program_us,
        span_stages=all_stages,
        waits=report_waits,
    )
