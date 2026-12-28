"""``rgp-analyzer draws``: draws per pass: how many, how large, how full the card is."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import hot, idle, occupancy, spm, wave_timeline
from .idle import _display_pass
from .models import CaptureSession
from .pass_markers import EVENT, MarkerReader, _DISPATCHES, _DRAWS, marker_events
from .services import load_capture
from .wave_timeline import IdleError, parse_stream_text, run_walker_waves

__all__ = ["DrawsError", "DrawsOptions", "draws_payload", "render_draws"]

_NUM_INDICES = 0xC24C
_NUM_INSTANCES = 0xC24D
_SMALL_INDICES = 300
_TRUSTED_DIRECT_PERCENT = 90
_DIRECT_DRAWS = frozenset({0, 1})  # Draw and DrawIndexed
_SWEEP_LOW_PERCENT = 5

DRAWS_NOTES = (
    "Index counts are indices, not triangles.",
    "Fill is the time-weighted average waves of the pass over its own time divided by capacity; waves of other "
    "passes running at the same time do not count.",
    "The maximum fill comes from the register limit per SIMD of the followed waves; other limits are not counted.",
    "The stream holds no time per draw.",
)


class DrawsError(RuntimeError):
    """The capture cannot be answered from; the text says why."""


@dataclass(frozen=True)
class DrawsOptions:
    helper: Path | None = None
    build_helper: bool = False
    isa_tool: str | None = None


@dataclass
class _PassDraws:
    draws: int = 0
    dispatches: int = 0
    draws_with_size: int = 0
    indices_total: int = 0
    sizes: list[int] = field(default_factory=list)
    draws_small: int = 0
    instances_total: int = 0
    instances_known: bool = False


def _parse_n_lines(text: str) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    """The walker's N lines and the line positions where its EVENT markers complete."""
    n_lines: list[tuple[int, int, int, int]] = []
    boundaries: list[int] = []
    reader = MarkerReader()
    for index, line in enumerate(text.splitlines()):
        fields = line.split("\t")
        if not fields:
            continue
        if fields[0] == "N" and len(fields) >= 4:
            n_lines.append((index, int(fields[1]), int(fields[2], 16), int(fields[3], 16)))
        elif fields[0] == "M" and len(fields) >= 4 and fields[1] == "marker":
            words = reader.feed(int(fields[2]), int(fields[3], 16))
            if words is not None and (words[0] & 0xF) == EVENT:
                boundaries.append(index)
    return n_lines, boundaries


def _windows(
    n_lines: list[tuple[int, int, int, int]], boundaries: list[int]
) -> tuple[list[tuple[int, int, int, int]], list[list[tuple[int, int, int, int]]]]:
    """The N lines before the first EVENT marker and those between each EVENT marker and the next."""
    prefix: list[tuple[int, int, int, int]] = []
    windows: list[list[tuple[int, int, int, int]]] = [[] for _ in boundaries]
    cursor = 0
    if boundaries:
        while cursor < len(n_lines) and n_lines[cursor][0] < boundaries[0]:
            prefix.append(n_lines[cursor])
            cursor += 1
    for position, start in enumerate(boundaries):
        end = boundaries[position + 1] if position + 1 < len(boundaries) else None
        while cursor < len(n_lines) and (end is None or n_lines[cursor][0] < end):
            windows[position].append(n_lines[cursor])
            cursor += 1
    return prefix, windows


def _first_draw_stream(outputs: list[tuple[str, bytes]]) -> tuple[str | None, list[tuple[Any, ...]]]:
    """The text and draw events of the first stream that carries draw markers."""
    for text, _waves in outputs:
        _clock_points, raw_writes, _raw_events, _orphan_ends = parse_stream_text(text)
        events = [record for record in marker_events(raw_writes) if record[0] == "draw"]
        if events:
            return text, events
    return None, []


def _collect_draws(
    text: str,
    events: list[tuple[Any, ...]],
) -> tuple[dict[str, _PassDraws], int, int, bool]:
    """Count draws and dispatches per pass and add up their index and instance counts."""
    n_lines, boundaries = _parse_n_lines(text)
    if len(boundaries) != len(events):
        raise DrawsError("the walker's marker lines do not match its events")
    prefix, windows = _windows(n_lines, boundaries)
    last_instances: int | None = None
    for _index, _time, register, value in prefix:
        if register == _NUM_INSTANCES:
            last_instances = value
    passes: dict[str, _PassDraws] = defaultdict(_PassDraws)
    direct_total = 0
    direct_sized = 0
    several = False
    for event, window in zip(events, windows):
        indices: list[int] = []
        for _index, _time, register, value in window:
            if register == _NUM_INDICES:
                indices.append(value)
            elif register == _NUM_INSTANCES:
                last_instances = value
        event_type = event[3]
        if event_type in _DRAWS:
            entry = passes[event[2]]
            entry.draws += 1
            direct = event_type in _DIRECT_DRAWS
            if direct:
                direct_total += 1
            if indices:
                # A draw that issues several sub-draws (indirect count) has one index count for each; their sum
                # is the size of the draw.
                size = sum(indices)
                entry.draws_with_size += 1
                entry.indices_total += size
                entry.sizes.append(size)
                if size <= _SMALL_INDICES:
                    entry.draws_small += 1
                if len(indices) > 1:
                    several = True
                if direct:
                    direct_sized += 1
            if last_instances is not None:
                entry.instances_total += last_instances
                entry.instances_known = True
        elif event_type in _DISPATCHES:
            passes[event[2]].dispatches += 1
    return passes, direct_total, direct_sized, several


def _rows(
    passes: dict[str, _PassDraws],
    sweep_result: idle.SweepResult,
    capacity: int,
    trusted: bool,
    sizes_trusted: bool,
    max_fill: dict[str | None, float] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    max_fill = max_fill or {}
    for raw_name, entry in passes.items():
        indices_total: int | None = None
        indices_median: float | None = None
        small_draws: int | None = None
        if sizes_trusted and entry.draws_with_size:
            indices_total = entry.indices_total
            indices_median = float(statistics.median(entry.sizes))
            small_draws = entry.draws_small
        own_us: float | None = None
        avg_waves: float | None = None
        fill: float | None = None
        highest: float | None = None
        if trusted:
            stats = sweep_result.passes.get(raw_name)
            if stats is not None:
                own_us = float(stats["own_us"])
                avg_waves = float(stats["avg_waves"])
                fill = avg_waves / capacity if capacity > 0 else None
            highest = max_fill.get(raw_name)
        rows.append(
            {
                "name": _display_pass(raw_name),
                "draws": entry.draws,
                "dispatches": entry.dispatches,
                "draws_with_size": entry.draws_with_size,
                "indices_total": indices_total,
                "indices_median": indices_median,
                "draws_small": small_draws,
                "instances_total": entry.instances_total if entry.instances_known else None,
                "own_us": own_us,
                "avg_waves": avg_waves,
                "fill": fill,
                "max_fill": highest,
            }
        )
    rows.sort(key=lambda row: (row["own_us"] is None, -(row["own_us"] or 0.0), row["name"]))
    return rows


def draws_payload(session: CaptureSession, options: DrawsOptions) -> dict[str, Any]:
    report = session.report
    try:
        streams, se_by_stream, asic = idle._check_capture(report)
        window = spm.primary_submit_window(report)
        if window is None:
            raise DrawsError("the capture has no CMDBUF_SUBMIT timestamp for the window")
        submit_start, submit_end = window
        ticks_per_us = float(asic["timestamp_frequency_hz"]) / 1_000_000.0
        capacity, expected_by_se, _active_cus = idle._capacity_and_expected(asic)
        if capacity <= 0:
            raise DrawsError("the active CU mask gives no capacity")
    except IdleError as error:
        raise DrawsError(str(error)) from error

    try:
        code = hot.read_code(report, options.isa_tool)
        walker = hot.walker_path(options.helper, options.build_helper)
    except hot.HotError as error:
        raise DrawsError(str(error)) from error

    try:
        timeline = wave_timeline.build_timeline(
            session.path,
            streams,
            se_by_stream,
            code.table(),
            walker,
            submit_start,
            submit_end,
            ticks_per_us,
        )
        idle._validate_timeline(timeline, submit_start, submit_end, expected_by_se)
    except IdleError as error:
        raise DrawsError(str(error)) from error

    sweep_result = idle.sweep(timeline.spans, (0.0, timeline.window_us), capacity, _SWEEP_LOW_PERCENT)
    if sweep_result.peak_waves > capacity:
        raise DrawsError(f"peak of {sweep_result.peak_waves} waves is above the capacity of {capacity} slots")

    check = timeline.leave_one_out
    leave_one_out_share = (check["ok"] / check["total"]) if check["total"] else 1.0
    uncertain_share = (
        sweep_result.uncertain_wave_time_us / sweep_result.wave_time_us if sweep_result.wave_time_us > 0 else 0.0
    )
    trusted = idle._names_trusted(leave_one_out_share, uncertain_share)

    try:
        outputs = run_walker_waves(session.path, streams, code.table(), walker, extra_arguments=["--draws"])
    except IdleError as error:
        raise DrawsError(str(error)) from error

    chosen_text, chosen_events = _first_draw_stream(outputs)
    if chosen_text is None:
        passes: dict[str, _PassDraws] = defaultdict(_PassDraws)
        direct_total = direct_sized = 0
        several = False
    else:
        passes, direct_total, direct_sized, several = _collect_draws(chosen_text, chosen_events)

    sizes_trusted = direct_total == 0 or direct_sized * 100 >= direct_total * _TRUSTED_DIRECT_PERCENT
    notes = list(DRAWS_NOTES)
    if not sizes_trusted:
        notes.append(
            f"Fewer than {_TRUSTED_DIRECT_PERCENT}% of direct draws have a recorded index count "
            f"({direct_sized} of {direct_total}); index figures are withheld."
        )
    if several:
        notes.append("A draw that issues several sub-draws adds up the index counts of all of them.")
    if not trusted:
        notes.append("Pass names are uncertain; time and fill are not shown.")

    return {
        "file": str(session.path),
        "chip": hot.SUPPORTED_CHIP,
        "window_us": timeline.window_us,
        "capacity": capacity,
        "passes_trusted": trusted,
        "passes": _rows(
            passes,
            sweep_result,
            capacity,
            trusted,
            sizes_trusted,
            occupancy.pass_max_fill(report, code.entries, timeline.program_us),
        ),
        "notes": notes,
    }


def _fmt(value: int | float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def _fmt_fill(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def render_draws(payload: dict[str, Any]) -> str:
    status = "passes trusted" if payload["passes_trusted"] else "pass names uncertain"
    lines = [
        f"{Path(payload['file']).name}: {payload['window_us']:.2f} us submit window, "
        f"{payload['capacity']} wave slots, {status}",
        *(f"- {note}" for note in payload["notes"]),
        "",
        "passes (sorted by own time):",
    ]
    if not payload["passes"]:
        lines.append("  none")
    for row in payload["passes"]:
        lines.append(
            f"  {row['name']}: {row['draws']} draws, {row['dispatches']} dispatches, "
            f"indices total {_fmt(row['indices_total'], 'd')}, median {_fmt(row['indices_median'], '.1f')}, "
            f"small {_fmt(row['draws_small'], 'd')} (<={_SMALL_INDICES} indices), "
            f"instances {_fmt(row['instances_total'], 'd')}, "
            f"own {_fmt(row['own_us'], '.1f')} us, avg waves {_fmt(row['avg_waves'], '.1f')}, "
            f"fill {_fmt_fill(row['fill'])} of at most {_fmt_fill(row['max_fill'])}"
        )
    return "\n".join(lines)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("draws", help="draws per pass: how many, how large, how full the card is")
    parser.add_argument("rgp_file", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--helper", type=Path, default=None, help="another build of native/sqtt_hot")
    parser.add_argument("--build-helper", action="store_true", help="build native/sqtt_hot again first")
    parser.add_argument("--isa-tool", default=None, help="another llvm-objdump")


def run(args: argparse.Namespace) -> int:
    try:
        session = load_capture(args.rgp_file)
        payload = draws_payload(
            session,
            DrawsOptions(helper=args.helper, build_helper=args.build_helper, isa_tool=args.isa_tool),
        )
    except DrawsError as error:
        print(f"rgp-analyzer draws: {error}", file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    print(render_draws(payload))
    return 0
