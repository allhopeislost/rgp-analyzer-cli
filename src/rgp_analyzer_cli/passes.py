"""``rgp-analyzer passes``: every pass and shader that ran, early exits and estimated layers.

The list has one row per pass and shader, sorted by share of the wave cycles. The walker groups the waves of each
shader by the outcome of every conditional branch at its first visit; the short side of a branch is an early exit
when it is taken by at least 1 % of the waves, its average remaining instructions are at most one third of the other
side, and the difference is at least 10 % of the other side's average wave length. The outcome must also skip code
that carried at least 10 % of the shader's packets: reachable over the static code from the other outcome but not
from this one. A wave belongs to its first early exit in execution order, so the exits and "ran on" exclude each
other and add up to 100 %; exits left under 1 % of the waves after that are grouped as other exits.

For pixel passes the threads of all pixel waves with a certain pass name are divided by the target size from the
window or viewport scissor registers in the stream. A pass with more than one target size shows its sizes and no
ratio. The reference point is the median threads per pixel of passes with exactly one pixel draw over the whole
target; without a valid reference the layer count is withheld and only the ratio to the largest full-screen pass is
shown.
"""

from __future__ import annotations

import bisect
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping

from . import hot, spm, wave_timeline
from .idle import _display_pass
from .models import CaptureSession, PassesOptions
from .pass_markers import MarkerReader, marker_events
from .wave_timeline import (
    Clock,
    IdleError,
    _stage_of_type,
    assign_passes,
    parse_stream_text,
    parse_wave_records,
    run_walker_waves,
)

__all__ = [
    "PassesError",
    "passes_payload",
    "render_passes",
    "parse_path_lines",
    "select_early_exits",
    "skipped_instructions",
    "target_size",
]

_EARLY_MIN_WAVE_SHARE = Fraction(1, 100)
_EARLY_MAX_REST_DIVISOR = 3
_EARLY_DIFF_WAVE_SHARE = Fraction(1, 10)
_EARLY_SKIPPED_PACKET_SHARE = Fraction(1, 10)
_REFERENCE_TOLERANCE = 0.10
_BEGIN_RENDER_PASS = 31
_MARKER_GENERAL_API = 6
_COORD_MASK = 0x3FFF
_WINDOW_SCISSOR_BR = 0xA082
_VIEWPORT_SCISSOR_TL = 0xA094
_VIEWPORT_SCISSOR_BR = 0xA095

PASSES_NOTES = (
    "Wave cycles are added up over waves that run side by side; they are not milliseconds.",
    "Early exits show the short outcome of a conditional jump; whether skipped work is unnecessary can only "
    "be told from the source code.",
    "Layer counts are estimates; threads include helper pixels, small triangles raise it. Pixels rejected "
    "early by the depth test do not count.",
    "MSAA and sample shading cannot be seen in the stream.",
)


class PassesError(RuntimeError):
    """The capture cannot be answered from; the text says why."""


def _decode_xy(value: int) -> tuple[int, int]:
    return value & _COORD_MASK, (value >> 16) & _COORD_MASK


def target_size(state: dict[int, int]) -> tuple[int, int] | None:
    """Target width and height from the last scissor registers, or None when the stream has none."""
    if _VIEWPORT_SCISSOR_TL in state and _VIEWPORT_SCISSOR_BR in state:
        left, top = _decode_xy(state[_VIEWPORT_SCISSOR_TL])
        right, bottom = _decode_xy(state[_VIEWPORT_SCISSOR_BR])
        width, height = right - left, bottom - top
        if width > 0 and height > 0:
            return width, height
    if _WINDOW_SCISSOR_BR in state:
        width, height = _decode_xy(state[_WINDOW_SCISSOR_BR])
        if width > 0 and height > 0:
            return width, height
    return None


def _parse_target_lines(text: str, clock: Clock, ticks_per_us: float) -> list[tuple[float, int, int]]:
    targets: list[tuple[float, int, int]] = []
    for line in text.splitlines():
        fields = line.split("\t")
        if fields and fields[0] == "T" and len(fields) >= 4:
            time = clock.us_at(int(fields[1]), ticks_per_us)
            targets.append((time, int(fields[2], 16), int(fields[3], 16)))
    return targets


def parse_path_lines(text: str) -> tuple[
    list[tuple[int, tuple[tuple[int, bool], ...], int, int, int]],
    list[tuple[int, int, bool, int, int, int, int, int]],
]:
    """Rows of ``G`` (group) and ``J`` (jump outcome) lines from the walker."""
    groups: list[tuple[int, tuple[tuple[int, bool], ...], int, int, int]] = []
    jumps: list[tuple[int, int, bool, int, int, int, int, int]] = []
    for line in text.splitlines():
        fields = line.split("\t")
        if not fields:
            continue
        if fields[0] == "G" and len(fields) >= 5:
            signature: list[tuple[int, bool]] = []
            if len(fields) >= 6 and fields[5]:
                for item in fields[5].split(","):
                    address, outcome = item.split(":")
                    signature.append((int(address, 16), outcome == "1"))
            groups.append(
                (
                    int(fields[1], 16),
                    tuple(signature),
                    int(fields[2]),
                    int(fields[3]),
                    int(fields[4]),
                )
            )
        elif fields[0] == "J" and len(fields) >= 9:
            jumps.append(
                (
                    int(fields[1], 16),
                    int(fields[2], 16),
                    fields[3] == "1",
                    int(fields[4]),
                    int(fields[5]),
                    int(fields[6]),
                    int(fields[7]),
                    int(fields[8]),
                )
            )
    return groups, jumps


def parse_instruction_hits(text: str) -> dict[tuple[int, int], int]:
    """Hits per ``(program, instruction address)`` from the walker's ``I`` lines, added over all streams."""
    hits: dict[tuple[int, int], int] = {}
    for line in text.splitlines():
        fields = line.split("\t")
        if fields and fields[0] == "I" and len(fields) >= 4:
            key = (int(fields[1], 16), int(fields[2], 16))
            hits[key] = hits.get(key, 0) + int(fields[3])
    return hits


def skipped_instructions(code: hot.Code, program: int, branch: int, taken: bool) -> set[int]:
    """Addresses skipped by one outcome of a conditional branch, from the static control flow.

    The reached set of each outcome follows next and jump edges, loops included. What the other outcome reaches and
    this one does not is skipped. A jump to a register leaves the control flow unknown, so that branch has no
    skipped set and is never an exit.
    """
    entry = code.entries.get(program)
    if entry is not None and entry in code.order:
        universe = set(code.order[entry])
    else:
        universe = set(code.instructions)
    instruction = code.instructions.get(branch)
    if (
        instruction is None
        or branch not in universe
        or not instruction.text.startswith("s_cbranch")
        or not instruction.jump
        or instruction.jump not in universe
    ):
        return set()
    next_address = branch + instruction.size
    if taken:
        starts = [instruction.jump]
        other_starts = [next_address]
    else:
        starts = [next_address]
        other_starts = [instruction.jump]

    def reachable(start_addresses: list[int]) -> set[int] | None:
        seen: set[int] = set()
        stack = [address for address in start_addresses if address in universe]
        while stack:
            address = stack.pop()
            if address in seen or address not in universe:
                continue
            item = code.instructions.get(address)
            if item is None:
                continue
            if item.kind == "j":
                return None
            seen.add(address)
            if item.kind == "X":
                continue
            if item.kind == "b":
                if item.text.startswith("s_cbranch"):
                    stack.append(item.address + item.size)
                    stack.append(item.jump)
                elif item.jump:
                    stack.append(item.jump)
                continue
            stack.append(item.address + item.size)
        return seen

    own = reachable(starts)
    other = reachable(other_starts)
    if own is None or other is None:
        return set()
    return other - own


def _render_pass_begins(writes: list[tuple[Any, ...]]) -> list[float]:
    """Times of render pass begin markers (general API marker 31, begin phase)."""
    reader = MarkerReader()
    begins: list[float] = []
    for item in writes:
        if len(item) == 4:
            source, number, value, time = item
        else:
            source, number, value = item
            time = 0
        if source != "marker":
            continue
        words = reader.feed(number, value)
        if words is None:
            continue
        if (words[0] & 0xF) != _MARKER_GENERAL_API:
            continue
        api_type = (words[0] >> 7) & 0xFFFFF
        phase = (words[0] >> 27) & 0x1
        if api_type == _BEGIN_RENDER_PASS and phase == 0:
            begins.append(time)
    return sorted(begins)


@dataclass
class _PassFacts:
    sizes: dict[str, set[tuple[int, int]]]
    pixel_draws: dict[str, int]
    render_passes: dict[str, set[int]]


def _collect_pass_facts(
    draws: list[tuple[float, str, int, tuple[int, ...], str | None]],
    targets: list[tuple[float, int, int]],
    begins: list[float],
    code: hot.Code,
) -> _PassFacts:
    pixel_programs = {address for address, (_, stage) in code.entries.items() if stage == 0}
    state: dict[int, int] = {}
    ordered_targets = sorted(targets, key=lambda item: item[0])
    facts = _PassFacts(defaultdict(set), Counter(), defaultdict(set))
    place = 0
    for time, name, _event, programs, _command in sorted(draws, key=lambda item: item[0]):
        while place < len(ordered_targets) and ordered_targets[place][0] <= time + 1e-9:
            _t, register, value = ordered_targets[place]
            state[register] = value
            place += 1
        has_pixel = any(program in pixel_programs for program in programs)
        if not has_pixel:
            continue
        facts.pixel_draws[name] += 1
        size = target_size(state)
        if size is not None:
            facts.sizes[name].add(size)
        render_pass = bisect.bisect_right(begins, time) - 1
        if render_pass >= 0:
            facts.render_passes[name].add(render_pass)
    return facts


def select_early_exits(
    program: int,
    groups: dict[tuple[tuple[int, bool], ...], list[int]],
    jumps: dict[tuple[int, int, bool], list[int]],
    code: hot.Code,
    hits: Mapping[tuple[int, int], int],
) -> dict[str, Any] | None:
    """Choose early exits of one shader and attribute its wave groups to their first selected exit.

    ``groups`` maps a first-visit outcome signature to ``[waves, cycles, packets]``; ``jumps`` maps
    ``(program, branch address, taken)`` to ``[waves, cycles, packets, rest_packets, rest_cycles]``.
    ``hits`` maps ``(program, instruction address)`` to packets there in the stream.
    """
    total_waves = sum(item[0] for item in groups.values())
    total_cycles = sum(item[1] for item in groups.values())
    total_packets = sum(item[2] for item in groups.values())
    if not total_waves:
        return None
    branches = sorted({branch for (owner, branch, _taken) in jumps if owner == program})
    chosen: dict[tuple[int, bool], dict[str, Any]] = {}
    for branch in branches:
        for taken in (True, False):
            own = jumps.get((program, branch, taken))
            other = jumps.get((program, branch, not taken))
            if own is None or other is None or own[0] == 0 or other[0] == 0:
                continue
            own_waves, _own_cycles, _own_packets, own_rest, _own_rest_cycles = own
            other_waves, _other_cycles, other_packets, other_rest, _other_rest_cycles = other
            if own_waves < total_waves * _EARLY_MIN_WAVE_SHARE:
                continue
            if _EARLY_MAX_REST_DIVISOR * own_rest * other_waves > other_rest * own_waves:
                continue
            # average rest of the short side vs the other side, where the difference must be at least
            # 10 % of the other side's average wave length in packets (instructions).
            if other_rest * own_waves - own_rest * other_waves < _EARLY_DIFF_WAVE_SHARE * other_packets * own_waves:
                continue
            skipped = skipped_instructions(code, program, branch, taken)
            skipped_packets = sum(hits.get((program, address), 0) for address in skipped)
            if skipped_packets < total_packets * _EARLY_SKIPPED_PACKET_SHARE:
                continue
            chosen[(branch, taken)] = {
                "own_waves": own_waves,
                "own_rest": own_rest,
                "other_waves": other_waves,
                "other_packets": other_packets,
                "other_rest": other_rest,
            }
    attributed: dict[tuple[int, bool], list[int]] = {key: [0, 0, 0] for key in chosen}
    ran_on = [0, 0, 0]
    for signature, payload in groups.items():
        target = ran_on
        for item in signature:
            if item in chosen:
                target = attributed[item]
                break
        target[0] += payload[0]
        target[1] += payload[1]
        target[2] += payload[2]
    exits: list[dict[str, Any]] = []
    other_exits = [0, 0, 0]
    for (branch, taken) in sorted(chosen):
        stats = chosen[(branch, taken)]
        waves, cycles, packets = attributed[(branch, taken)]
        if waves < total_waves * _EARLY_MIN_WAVE_SHARE:
            other_exits[0] += waves
            other_exits[1] += cycles
            other_exits[2] += packets
            continue
        exits.append(
            {
                "branch": branch,
                "taken": taken,
                "waves": waves,
                "cycles": cycles,
                "packets": packets,
                "share_waves": waves / total_waves,
                "share_cycles": cycles / total_cycles if total_cycles else 0.0,
                "average_instructions": packets / waves if waves else 0.0,
                "other_side_average_instructions": (
                    stats["other_packets"] / stats["other_waves"] if stats["other_waves"] else 0.0
                ),
                "average_remaining_instructions": (
                    stats["own_rest"] / stats["own_waves"] if stats["own_waves"] else 0.0
                ),
            }
        )
    return {
        "total_waves": total_waves,
        "total_cycles": total_cycles,
        "total_packets": total_packets,
        "exits": exits,
        "other_exits": {
            "waves": other_exits[0],
            "cycles": other_exits[1],
            "packets": other_exits[2],
            "share_waves": other_exits[0] / total_waves,
            "share_cycles": other_exits[1] / total_cycles if total_cycles else 0.0,
            "average_instructions": other_exits[2] / other_exits[0] if other_exits[0] else 0.0,
        },
        "ran_on": {
            "waves": ran_on[0],
            "cycles": ran_on[1],
            "packets": ran_on[2],
            "share_waves": ran_on[0] / total_waves,
            "share_cycles": ran_on[1] / total_cycles if total_cycles else 0.0,
            "average_instructions": ran_on[2] / ran_on[0] if ran_on[0] else 0.0,
        },
    }


def _check_capture(report: dict[str, Any]) -> list[tuple[int, int]]:
    chip = (report.get("asic_info") or {}).get("gfxip_name", "unknown")
    if chip != hot.SUPPORTED_CHIP:
        raise PassesError(f"the capture is of a {chip} chip; only {hot.SUPPORTED_CHIP} (gfx1100 and its family) is known")
    streams = [
        (chunk["payload_offset"], chunk["size"])
        for chunk in report.get("sqtt_data_chunks", [])
        if chunk.get("size", 0) > 0
    ]
    if not streams:
        raise PassesError("the capture holds no thread trace")
    return streams


def _layer_payloads(
    facts: _PassFacts,
    pixel_threads: Counter[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Per pass layer information and the reference point of the capture."""
    pass_names = set(pixel_threads) | set(facts.sizes)
    single_sizes: dict[str, tuple[int, int] | None] = {}
    for name in pass_names:
        sizes = facts.sizes.get(name, set())
        single_sizes[name] = next(iter(sizes)) if len(sizes) == 1 else None
    candidate_info: list[tuple[str, int, int, float]] = []
    for name in sorted(pass_names):
        size = single_sizes[name]
        threads = pixel_threads.get(name, 0)
        if facts.pixel_draws.get(name, 0) == 1 and size is not None and threads > 0:
            width, height = size
            pixels = width * height
            if pixels > 0:
                candidate_info.append((name, pixels, threads, threads / pixels))
    median = statistics.median(item[3] for item in candidate_info) if candidate_info else None
    reference: dict[str, Any] = {
        "passes": [
            {"pass": _display_pass(name), "threads_per_pixel": density}
            for name, _pixels, _threads, density in candidate_info
        ],
        "median": median,
        "valid": median is not None and abs(median - 1.0) <= _REFERENCE_TOLERANCE,
        "expected": "1.00 to 1.05",
    }
    full_screen_density: float | None = None
    full_screen_pass: str | None = None
    best_key: tuple[int, int] | None = None
    for name, pixels, threads, density in candidate_info:
        key = (pixels, threads)
        if best_key is None or key > best_key:
            best_key = key
            full_screen_pass = name
            full_screen_density = density
    reference["largest_full_screen_pass"] = _display_pass(full_screen_pass) if full_screen_pass is not None else None
    layers: dict[str, dict[str, Any]] = {}
    for name in pass_names:
        threads = pixel_threads.get(name, 0)
        sizes = sorted(facts.sizes.get(name, set()))
        entry: dict[str, Any] = {
            "threads": threads,
            "sizes": [[width, height] for width, height in sizes],
            "pixel_draws": facts.pixel_draws.get(name, 0),
            "render_passes": len(facts.render_passes.get(name, set())),
        }
        if len(sizes) == 1:
            width, height = sizes[0]
            pixels = width * height
            density = threads / pixels if pixels > 0 else 0.0
            if reference["valid"]:
                entry["pixels"] = pixels
                entry["threads_per_pixel"] = density
                entry["layers"] = density
            else:
                entry["layers"] = None
                if full_screen_density:
                    entry["ratio_to_largest_fullscreen"] = density / full_screen_density
        elif len(sizes) > 1:
            entry["layers"] = None
            entry["note"] = "more than one target size; no single ratio"
        else:
            entry["layers"] = None
            entry["note"] = "no target size in the stream"
        if entry["render_passes"] > 1 and entry["layers"] is not None:
            entry["layers_per_rendering"] = entry["layers"] / entry["render_passes"]
        layers[name] = entry
    return layers, reference


def _branch_text(code: hot.Code, address: int) -> str:
    instruction = code.instructions.get(address)
    return instruction.text if instruction is not None else ""


@dataclass
class _Accumulator:
    groups: dict[int, dict[tuple[tuple[int, bool], ...], list[int]]] = field(
        default_factory=lambda: defaultdict(dict)
    )
    jumps: dict[tuple[int, int, bool], list[int]] = field(default_factory=dict)
    instruction_hits: Counter[tuple[int, int]] = field(default_factory=Counter)
    row_waves: Counter[tuple[str | None, int]] = field(default_factory=Counter)
    row_cycles: Counter[tuple[str | None, int]] = field(default_factory=Counter)
    pixel_threads: Counter[str] = field(default_factory=Counter)
    uncertain_pixel_cycles: int = 0
    total_pixel_cycles: int = 0
    pass_facts: _PassFacts | None = None


def _add_path_lines(
    acc: _Accumulator,
    text: str,
) -> None:
    stream_groups, stream_jumps = parse_path_lines(text)
    for program, signature, waves, cycles, packets in stream_groups:
        bucket = acc.groups[program].setdefault(signature, [0, 0, 0])
        bucket[0] += waves
        bucket[1] += cycles
        bucket[2] += packets
    for program, branch, taken, waves, cycles, packets, rest_packets, rest_cycles in stream_jumps:
        key = (program, branch, taken)
        bucket = acc.jumps.setdefault(key, [0, 0, 0, 0, 0])
        bucket[0] += waves
        bucket[1] += cycles
        bucket[2] += packets
        bucket[3] += rest_packets
        bucket[4] += rest_cycles
    for key, count in parse_instruction_hits(text).items():
        acc.instruction_hits[key] += count


def _add_waves(
    acc: _Accumulator,
    wave_data: bytes,
    draws: list[tuple[float, str, int, tuple[int, ...], str | None]],
    clock: Clock,
    ticks_per_us: float,
) -> None:
    waves_for_assign: list[tuple[float, float, int, int]] = []
    threads_for_wave: list[int] = []
    cycles_for_wave: list[int] = []
    for start_cycles, end_cycles, program, _simd, wave_type, threads in parse_wave_records(wave_data):
        if end_cycles < 0:
            continue
        start_us = clock.us_at(start_cycles, ticks_per_us)
        end_us = clock.us_at(end_cycles, ticks_per_us)
        if end_us < start_us:
            end_us = start_us
        waves_for_assign.append((start_us, end_us, program, wave_type))
        threads_for_wave.append(threads)
        cycles_for_wave.append(max(0, end_cycles - start_cycles))
    spans, _check = assign_passes(waves_for_assign, draws)
    for (start_us, end_us, program, wave_type), span, threads, cycles in zip(
        waves_for_assign, spans, threads_for_wave, cycles_for_wave
    ):
        name = span[2]
        if _stage_of_type(wave_type) == 0:
            acc.total_pixel_cycles += cycles
            if name is None:
                acc.uncertain_pixel_cycles += cycles
            else:
                acc.pixel_threads[name] += threads
        if program:
            key = (name, program)
            acc.row_waves[key] += 1
            acc.row_cycles[key] += cycles


def _accumulate_stream(
    acc: _Accumulator,
    text: str,
    wave_data: bytes,
    code: hot.Code,
    submit_start: int,
    ticks_per_us: float,
) -> None:
    clock_points, raw_writes, _raw_events, _orphans = parse_stream_text(text)
    try:
        clock = Clock(clock_points, submit_start)
    except IdleError as error:
        raise PassesError(str(error)) from error
    writes = [
        (source, number, value, clock.us_at(time, ticks_per_us))
        for source, number, value, time in raw_writes
    ]
    draws: list[tuple[float, str, int, tuple[int, ...], str | None]] = []
    for record in marker_events(writes):
        if record[0] == "draw":
            draws.append((record[1], record[2], record[3], record[4], record[5]))
    targets = _parse_target_lines(text, clock, ticks_per_us)
    begins = _render_pass_begins(writes)
    if acc.pass_facts is None and draws:
        acc.pass_facts = _collect_pass_facts(draws, targets, begins, code)
    _add_path_lines(acc, text)
    _add_waves(acc, wave_data, draws, clock, ticks_per_us)


def _collect_early_exits(
    code: hot.Code,
    groups: dict[int, dict[tuple[tuple[int, bool], ...], list[int]]],
    jumps: dict[tuple[int, int, bool], list[int]],
    hits: Mapping[tuple[int, int], int],
) -> dict[int, dict[str, Any]]:
    early_by_program: dict[int, dict[str, Any]] = {}
    for program, program_groups in groups.items():
        early = select_early_exits(program, program_groups, jumps, code, hits)
        if early is None:
            continue
        for exit_item in early["exits"]:
            branch = exit_item["branch"]
            exit_item["jump"] = {"address": f"{branch:x}", "text": _branch_text(code, branch)}
            exit_item["wording"] = "leaves early" if exit_item["taken"] else "takes the short path"
            del exit_item["branch"]
        early["note"] = "Whether the skipped work is unnecessary can only be told from the source code."
        early_by_program[program] = early
    return early_by_program


def _build_rows(
    acc: _Accumulator,
    layers_by_pass: dict[str, dict[str, Any]],
    early_by_program: dict[int, dict[str, Any]],
    code: hot.Code,
) -> list[dict[str, Any]]:
    total_cycles = sum(acc.row_cycles.values())
    rows: list[dict[str, Any]] = []
    for (name, program), waves in acc.row_waves.items():
        cycles = acc.row_cycles[(name, program)]
        entry = code.entries.get(program)
        stage_index = entry[1] if entry is not None else None
        stage_name = hot.STAGES[stage_index] if stage_index is not None else "unknown"
        rows.append(
            {
                "pass": _display_pass(name),
                "shader": {
                    "entry": f"{program:x}",
                    "code_object": entry[0] if entry is not None else None,
                    "stage": stage_name,
                },
                "waves": waves,
                "wave_cycles": cycles,
                "share": cycles / total_cycles if total_cycles else 0.0,
                "early_exits": early_by_program.get(program),
                "layers": layers_by_pass.get(name) if stage_index == 0 else None,
            }
        )
    rows.sort(key=lambda row: (-row["wave_cycles"], row["pass"], row["shader"]["entry"]))
    return rows


def _check_trust(outputs: list[tuple[str, bytes]]) -> None:
    totals = hot.Totals()
    for text, _waves in outputs:
        totals.add(text)
    try:
        hot.check_trust(totals)
    except hot.HotError as error:
        raise PassesError(str(error)) from error


def passes_payload(session: CaptureSession, options: PassesOptions) -> dict[str, Any]:
    report = session.report
    streams = _check_capture(report)
    window = spm.primary_submit_window(report)
    if window is None:
        raise PassesError("the capture has no CMDBUF_SUBMIT timestamp for the window")
    submit_start, submit_end = window
    asic = report.get("asic_info") or {}
    ticks_per_us = float(asic.get("gpu_timestamp_frequency_hz") or 100_000_000) / 1_000_000.0
    try:
        code = hot.read_code(report, options.isa_tool)
        walker = hot.walker_path(options.helper, options.build_helper)
    except hot.HotError as error:
        raise PassesError(str(error)) from error
    try:
        outputs = run_walker_waves(
            session.path,
            streams,
            code.table(),
            walker,
            extra_arguments=["--paths"],
        )
    except IdleError as error:
        raise PassesError(str(error)) from error
    _check_trust(outputs)
    acc = _Accumulator()
    for text, wave_data in outputs:
        _accumulate_stream(acc, text, wave_data, code, submit_start, ticks_per_us)
    if acc.pass_facts is None:
        acc.pass_facts = _PassFacts(defaultdict(set), Counter(), defaultdict(set))
    layers_by_pass, reference = _layer_payloads(acc.pass_facts, acc.pixel_threads)
    early_by_program = _collect_early_exits(code, acc.groups, acc.jumps, acc.instruction_hits)
    rows = _build_rows(acc, layers_by_pass, early_by_program, code)
    uncertain_share = acc.uncertain_pixel_cycles / acc.total_pixel_cycles if acc.total_pixel_cycles else 0.0
    return {
        "file": str(session.path),
        "chip": hot.SUPPORTED_CHIP,
        "window_us": (submit_end - submit_start) / ticks_per_us,
        "rows": rows,
        "passes_and_shaders": len(rows),
        "layers_reference": reference,
        "uncertain_pixel_wave_share": uncertain_share,
        "notes": list(PASSES_NOTES),
    }


# ---- text ------------------------------------------------------------------------------------------------------


def _render_early(early: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    other = early["other_exits"]
    if early["exits"] or other["waves"]:
        lines.append("  early exits of this shader:")
        for item in early["exits"]:
            jump = item["jump"]
            taken = "taken" if item["taken"] else "not taken"
            lines.append(
                f"    {item['share_waves']:.1%} of waves, {item['share_cycles']:.1%} of cycles: "
                f"jump {jump['address']} {jump['text']} {taken} ({item['wording']}); "
                f"{item['average_instructions']:.0f} instructions a wave against "
                f"{item['other_side_average_instructions']:.0f} on the other side"
            )
        if other["waves"]:
            lines.append(
                f"    other exits (each under 1%): {other['share_waves']:.1%} of waves, "
                f"{other['share_cycles']:.1%} of cycles"
            )
        ran_on = early["ran_on"]
        lines.append(
            f"    ran on: {ran_on['share_waves']:.1%} of waves, {ran_on['share_cycles']:.1%} of cycles; "
            f"{ran_on['average_instructions']:.0f} instructions a wave"
        )
    else:
        lines.append("  early exits: none found (all waves ran on)")
    lines.append(f"    note: {early['note']}")
    return lines


def _render_layers(layers: dict[str, Any] | None) -> list[str]:
    if not layers:
        return []
    sizes = layers.get("sizes") or []
    lines: list[str] = []
    if layers.get("layers") is not None:
        width, height = sizes[0]
        lines.append(
            f"  layers: {layers['layers']:.2f} (estimate; threads include helper pixels, small triangles raise it; "
            f"{layers['threads']} threads over {width}x{height} = {layers['threads_per_pixel']:.2f} threads a pixel, "
            "pixels rejected early by the depth test do not count; MSAA and sample shading are not visible)"
        )
    elif len(sizes) > 1:
        sizes_text = ", ".join(f"{width}x{height}" for width, height in sizes)
        lines.append(
            f"  target sizes: {sizes_text}; more than one size, so no single ratio or layer count "
            f"({layers['threads']} threads)"
        )
    elif len(sizes) == 1:
        width, height = sizes[0]
        ratio = layers.get("ratio_to_largest_fullscreen")
        if ratio is not None:
            lines.append(
                f"  target size: {width}x{height}; no valid layer reference, so only the ratio "
                f"{ratio:.2f} to the largest full-screen pass ({layers['threads']} threads, estimate)"
            )
        else:
            lines.append(f"  target size: {width}x{height}; no layer reference or full-screen pass to compare with")
    else:
        lines.append("  target size: none found in the stream")
    if layers.get("render_passes", 0) > 1:
        lines.append(
            f"  renderings in this pass: {layers['render_passes']} (all targets count together)"
        )
        if layers.get("layers_per_rendering") is not None:
            lines.append(
                f"  layers per rendering: about {layers['layers_per_rendering']:.2f} per rendering, "
                "if each has its own target"
            )
    return lines


def render_passes(payload: dict[str, Any]) -> str:
    reference = payload["layers_reference"]
    lines = [
        f"{Path(payload['file']).name}: {payload['passes_and_shaders']} pass and shader rows, "
        f"{payload['window_us']:.2f} us submit window",
        *(f"- {note}" for note in payload["notes"]),
    ]
    if reference["valid"]:
        lines.append(
            f"layers reference: median {reference['median']:.2f} threads per pixel from "
            f"{len(reference['passes'])} passes with one pixel draw over the whole target "
            f"(expected {reference['expected']})"
        )
    else:
        median = "unavailable" if reference["median"] is None else f"{reference['median']:.2f}"
        lines.append(
            f"layers reference: {median} (expected {reference['expected']}); outside 10 % of 1 or unavailable, "
            "so no layer counts, only ratios to the largest full-screen pass"
        )
    lines.append(f"uncertain pixel wave time: {payload['uncertain_pixel_wave_share']:.1%}")
    lines.append("")
    for row in payload["rows"]:
        shader = row["shader"]
        lines.append(
            f"{row['share']:5.1%} of wave cycles  {row['pass']} / object {shader['code_object']} {shader['stage']} "
            f"({shader['entry']}): {row['waves']} waves, {row['wave_cycles']} cycles"
        )
        if row["early_exits"]:
            lines += _render_early(row["early_exits"])
        lines += _render_layers(row["layers"])
    if not payload["rows"]:
        lines.append("no shader ran in the traced streams")
    return "\n".join(lines)
