"""``rgp-analyzer idle``: where the shaders of a gfx1100 RADV capture have no work, and what runs then.

The window is the longest CMDBUF_SUBMIT. Every wave of every traced shader engine is put on one timeline through
the clock points of its stream. A contiguous stretch with at most ``--low`` percent of the slots filled (including
stretches with no waves at all) is a place. The report names what passes ran just before and after it, what ran
inside it, the last draw label before it, barriers and front-end events inside it, the wave with the largest overlap
with it and the wait lines written from 1 us before it until its end. Pass names, the longest wave's pass and the
overlap figure are withheld as uncertain when the leave-one-out check or the share of waves with no certain pass is
not good enough. The header and totals give the time at most ``--low`` percent full, and when ``--low`` is under 5
also the total up to 5 percent.
"""

from __future__ import annotations

import bisect
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import hot, idle_places, occupancy, pass_counters, spm, wave_timeline
from .models import CaptureSession, IdleOptions
from .wave_timeline import IdleError

__all__ = ["IdleError", "SweepResult", "sweep", "idle_payload", "render_idle", "_names_trusted"]

_LEAVE_ONE_OUT = 0.99
_UNCERTAIN_SHARE = 0.05
_WITHOUT_END_LIMIT = 0.001
_FIXED_WORK_EVENTS_PER_US = 1.0

IDLE_NOTES = (
    "The capture makes this submit longer than an ordinary frame; these figures are not a baseline.",
    "Moments with no shader work can be stretched by the capture overhead.",
    "This shows where shader work is absent; it does not predict what a change is worth. Measure with the change made.",
    '"No shader work" can still be raster setup, depth work, a copy or a clear.',
    "A wait line shows what the front end had to wait for, not that it is the cause of the idle stretch.",
)


@dataclass
class SweepResult:
    window_us: float
    capacity: int
    low_percent: float
    no_wave_us: float = 0.0
    low_us: float = 0.0
    mean_waves: float = 0.0
    overlap_us: float = 0.0
    wave_wall_us: float = 0.0
    wave_time_us: float = 0.0
    uncertain_wave_time_us: float = 0.0
    peak_waves: int = 0
    pieces: list[dict[str, Any]] = field(default_factory=list)
    passes: dict[str, dict[str, float]] = field(default_factory=dict)
    names: list[str | None] = field(default_factory=list)
    uncertain_id: int = -1


def _build_wave_events(
    spans: list[tuple[float, float, str | None]],
    window_start: float,
    window_end: float,
) -> tuple[list[str | None], int, list[tuple[float, int]], list[float], float, float]:
    name_to_id: dict[str | None, int] = {}
    names: list[str | None] = []
    events: list[tuple[float, int]] = []
    pass_wave_us: list[float] = []
    uncertain_wave_us = 0.0
    wave_time_us = 0.0
    for start, end, name in spans:
        left = max(start, window_start)
        right = min(end, window_end)
        if right <= left:
            continue
        pid = name_to_id.get(name)
        if pid is None:
            pid = len(names)
            name_to_id[name] = pid
            names.append(name)
            pass_wave_us.append(0.0)
        duration = right - left
        pass_wave_us[pid] += duration
        wave_time_us += duration
        if name is None:
            uncertain_wave_us += duration
        code = pid + 1
        events.append((left, code))
        events.append((right, -code))
    events.sort()
    return names, name_to_id.get(None, -1), events, pass_wave_us, uncertain_wave_us, wave_time_us


class _SweepState:
    """The running wave counts, low stretches and pass time while the sorted wave events go by."""

    def __init__(
        self,
        names: list[str | None],
        uncertain_id: int,
        window_start: float,
        window_end: float,
        low_limit: float,
    ) -> None:
        self.names = names
        self.uncertain_id = uncertain_id
        self.window_end = window_end
        self.low_limit = low_limit
        self.active = [0] * len(names)
        self.active_ids: set[int] = set()
        self.own_start: list[float | None] = [None] * len(names)
        self.own_us = [0.0] * len(names)
        self.solo_us = [0.0] * len(names)
        self.active_total = 0
        self.peak = 0
        self.no_wave_us = 0.0
        self.low_us = 0.0
        self.overlap_us = 0.0
        self.wave_wall_us = 0.0
        self.pieces: list[dict[str, Any]] = []
        self.in_low = True
        self.previous_time = window_start
        self.current = self._open_piece(window_start, [0] * len(names))

    @staticmethod
    def _open_piece(start: float, before: list[int]) -> dict[str, Any]:
        return {
            "start": start,
            "end": None,
            "before": before,
            "after": None,
            "passes": Counter(),
            "uncertain_wave_us": 0.0,
            "zero_us": 0.0,
            "zero_intervals": [],
        }

    def integrate(self, begin: float, end: float) -> None:
        dt = end - begin
        if dt <= 0:
            return
        if self.active_total == 0:
            self.no_wave_us += dt
        if self.in_low:
            self._integrate_low(begin, end, dt)
        elif self.active_total > 0:
            self.wave_wall_us += dt
        distinct = len(self.active_ids)
        if distinct >= 2:
            self.overlap_us += dt
        elif distinct == 1:
            only = next(iter(self.active_ids))
            self.solo_us[only] += dt

    def _integrate_low(self, begin: float, end: float, dt: float) -> None:
        self.low_us += dt
        if self.active_total > 0:
            self.wave_wall_us += dt
        piece = self.current
        if piece is None:
            return
        for pid in self.active_ids:
            piece["passes"][self.names[pid]] += self.active[pid] * dt
        if self.uncertain_id >= 0 and self.active[self.uncertain_id] > 0:
            piece["uncertain_wave_us"] += self.active[self.uncertain_id] * dt
        if self.active_total == 0:
            piece["zero_us"] += dt
            intervals = piece["zero_intervals"]
            if intervals and intervals[-1][1] == begin:
                intervals[-1][1] = end
            else:
                intervals.append([begin, end])

    def apply(self, code: int, time: float) -> None:
        if code > 0:
            pid = code - 1
            if pid == self.uncertain_id:
                self.active[pid] += 1
                self.active_total += 1
                return
            if self.active[pid] == 0:
                self.active_ids.add(pid)
                self.own_start[pid] = time
            self.active[pid] += 1
            self.active_total += 1
            return
        pid = -code - 1
        if pid == self.uncertain_id:
            self.active[pid] -= 1
            self.active_total -= 1
            return
        self.active[pid] -= 1
        self.active_total -= 1
        if self.active[pid] == 0:
            self.active_ids.discard(pid)
            start = self.own_start[pid]
            if start is not None:
                self.own_us[pid] += time - start
            self.own_start[pid] = None

    def run(self, events: list[tuple[float, int]]) -> None:
        index = 0
        count = len(events)
        while index < count:
            time = events[index][0]
            if time > self.window_end:
                break
            if time > self.previous_time:
                self.integrate(self.previous_time, time)
                self.previous_time = time
            end_index = index
            net = 0
            while end_index < count and events[end_index][0] == time:
                net += 1 if events[end_index][1] > 0 else -1
                end_index += 1
            before_snapshot = None
            if not self.in_low and (self.active_total + net) * 100 <= self.low_limit:
                before_snapshot = self.active.copy()
            for place in range(index, end_index):
                self.apply(events[place][1], time)
            if self.active_total > self.peak:
                self.peak = self.active_total
            self._update_low(time, before_snapshot)
            index = end_index
        if self.previous_time < self.window_end:
            self.integrate(self.previous_time, self.window_end)
        if self.in_low and self.current is not None and self.current["start"] < self.window_end:
            self.current["end"] = self.window_end
            self.current["after"] = None
            self.pieces.append(self.current)

    def _update_low(self, time: float, before_snapshot: list[int] | None) -> None:
        low_now = self.active_total * 100 <= self.low_limit
        if low_now and not self.in_low:
            if time < self.window_end:
                before = before_snapshot if before_snapshot is not None else self.active.copy()
                self.current = self._open_piece(time, before)
            self.in_low = True
        elif not low_now and self.in_low:
            if self.current is not None and self.current["start"] < time:
                self.current["end"] = time
                self.current["after"] = self.active.copy()
                self.pieces.append(self.current)
            self.in_low = False
            self.current = None


def _make_pass_rows(
    names: list[str | None],
    own_us: list[float],
    solo_us: list[float],
    pass_wave_us: list[float],
) -> dict[str, dict[str, float]]:
    passes: dict[str, dict[str, float]] = {}
    for pid, name in enumerate(names):
        if name is None:
            continue
        own = own_us[pid]
        wave = pass_wave_us[pid]
        passes[name] = {
            "own_us": own,
            "wave_us": wave,
            "avg_waves": (wave / own) if own > 0 else 0.0,
            "solo_us": solo_us[pid],
            "overlap_us": max(0.0, own - solo_us[pid]),
        }
    return passes


def sweep(
    spans: list[tuple[float, float, str | None]],
    window: tuple[float, float],
    capacity: int,
    low_percent: float,
) -> SweepResult:
    """Put wave spans, each ``(start, end, pass name or None)``, on the window and find the low stretches."""
    window_start, window_end = window
    window_us = window_end - window_start
    names, uncertain_id, events, pass_wave_us, uncertain_wave_us, wave_time_us = _build_wave_events(
        spans, window_start, window_end
    )
    state = _SweepState(names, uncertain_id, window_start, window_end, capacity * low_percent)
    state.run(events)
    return SweepResult(
        window_us=window_us,
        capacity=capacity,
        low_percent=low_percent,
        no_wave_us=state.no_wave_us,
        low_us=state.low_us,
        mean_waves=(wave_time_us / window_us) if window_us > 0 else 0.0,
        overlap_us=state.overlap_us,
        wave_wall_us=state.wave_wall_us,
        wave_time_us=wave_time_us,
        uncertain_wave_time_us=uncertain_wave_us,
        peak_waves=state.peak,
        pieces=state.pieces,
        passes=_make_pass_rows(names, state.own_us, state.solo_us, pass_wave_us),
        names=names,
        uncertain_id=uncertain_id,
    )


# ---- checks ----------------------------------------------------------------------------------------------------


def _display_pass(name: str | None) -> str:
    if name is None:
        return "uncertain"
    if name == "":
        return "(outside any label)"
    return name


def _names_trusted(leave_one_out_share: float, uncertain_share: float) -> bool:
    return leave_one_out_share >= _LEAVE_ONE_OUT and uncertain_share <= _UNCERTAIN_SHARE


def _majority(counts: list[int], names: list[str | None], uncertain_id: int) -> tuple[str | None, int]:
    total = sum(counts)
    if total == 0:
        return None, 0
    best_pid = None
    best_count = 0
    for pid, name in enumerate(names):
        if pid == uncertain_id or name is None:
            continue
        if counts[pid] > best_count:
            best_count = counts[pid]
            best_pid = pid
    if best_pid is not None and best_count * 2 > total:
        return names[best_pid], total
    return None, total


def _last_draw_before(draw_times: list[float], draw_labels: list[str], begin: float) -> str | None:
    place = bisect.bisect_left(draw_times, begin) - 1
    return draw_labels[place] if place >= 0 else None


def _event_summary(
    events: list[float], intervals: list[list[float]], engine_count: int = 1
) -> dict[str, Any]:
    total_zero = 0.0
    count = 0
    longest = 0.0
    for start, end in intervals:
        if end <= start:
            continue
        total_zero += end - start
        left = bisect.bisect_right(events, start)
        right = bisect.bisect_left(events, end)
        inside = events[left:right]
        count += len(inside)
        if not inside:
            longest = max(longest, end - start)
        else:
            longest = max(longest, inside[0] - start)
            for first, second in zip(inside, inside[1:]):
                longest = max(longest, second - first)
            longest = max(longest, end - inside[-1])
    rate = (count / total_zero / max(1, engine_count)) if total_zero > 0 else 0.0
    if total_zero <= 0.0:
        work = ""
    elif rate > _FIXED_WORK_EVENTS_PER_US:
        work = "fixed-function work seen (raster, depth)"
    else:
        work = "nothing seen"
    return {
        "no_shader_work_us": total_zero,
        "events": count,
        "events_per_us_per_engine": rate,
        "longest_silence_us": longest,
        "work": work,
    }


def _barrier_entries(
    barriers: list[tuple[str, float, Any, ...]],
    begin: float,
    end: float,
) -> list[dict[str, Any]]:
    """One entry per barrier: a start marker and the end marker that follows it are one barrier."""
    entries: list[dict[str, Any]] = []
    open_entry: dict[str, Any] | None = None
    for kind, time, *rest in barriers:
        if not (begin <= time < end):
            continue
        if kind == "start":
            reason, internal = rest[0], rest[1]
            open_entry = {
                "time_us": time,
                "kind": "start",
                "reason": reason,
                "internal": bool(internal),
            }
            entries.append(open_entry)
        else:
            flags, layout = rest[0], rest[1]
            if open_entry is not None:
                open_entry["end_time_us"] = time
                open_entry["flags"] = list(flags)
                open_entry["layout_transitions"] = layout
                open_entry["wait_type_unknown"] = not flags
                open_entry = None
            else:
                entries.append(
                    {
                        "time_us": time,
                        "kind": "end",
                        "flags": list(flags),
                        "layout_transitions": layout,
                        "wait_type_unknown": not flags,
                    }
                )
    return entries


# ---- payload ---------------------------------------------------------------------------------------------------


def _check_capture(report: dict[str, Any]) -> tuple[list[tuple[int, int]], list[int | None], dict[str, Any]]:
    asic = report.get("asic_info") or {}
    chip = asic.get("gfxip_name", "unknown")
    if chip != hot.SUPPORTED_CHIP:
        raise IdleError(f"the capture is of a {chip} chip; only {hot.SUPPORTED_CHIP} (gfx1100 and its family) is known")
    descs = report.get("sqtt_descs") or []
    streams: list[tuple[int, int]] = []
    se_by_stream: list[int | None] = []
    for index, chunk in enumerate(report.get("sqtt_data_chunks", [])):
        if chunk.get("size", 0) <= 0:
            continue
        streams.append((chunk["payload_offset"], chunk["size"]))
        desc = descs[index] if index < len(descs) else {}
        se_by_stream.append(desc.get("shader_engine_index"))
    if not streams:
        raise IdleError("the capture holds no thread trace")
    cu_mask = asic.get("cu_mask") or []
    active_ses = asic.get("active_shader_engines")
    if active_ses is None:
        active_ses = [se for se, mask in enumerate(cu_mask) if any(mask)]
    active_set = set(active_ses)
    traced_active = {se for se in se_by_stream if se in active_set}
    if len(traced_active) < len(active_set):
        raise IdleError(
            f"the trace covers {len(traced_active)} of {len(active_set)} active shader engines (cu_mask)"
        )
    return streams, se_by_stream, {
        "active_ses": active_ses,
        "active_set": active_set,
        "cu_mask": cu_mask,
        "simd_per_cu": int(asic.get("simd_per_compute_unit") or 0),
        "wavefronts_per_simd": int(asic.get("wavefronts_per_simd") or 0),
        "active_cu_count": asic.get("active_compute_unit_count"),
        "timestamp_frequency_hz": asic.get("gpu_timestamp_frequency_hz") or 100_000_000,
    }


def _capacity_and_expected(asic: dict[str, Any]) -> tuple[int, dict[int, int], int]:
    cu_mask = asic["cu_mask"]
    simd_per_cu = asic["simd_per_cu"]
    wavefronts = asic["wavefronts_per_simd"]
    active_cus = asic["active_cu_count"]
    if active_cus is None:
        active_cus = sum(bin(value).count("1") for se in asic["active_ses"] for value in cu_mask[se])
    expected_by_se: dict[int, int] = {}
    for se in asic["active_ses"]:
        cus = sum(bin(value).count("1") for value in cu_mask[se]) if se < len(cu_mask) else 0
        expected_by_se[se] = cus * simd_per_cu
    capacity = int(active_cus) * simd_per_cu * wavefronts
    return capacity, expected_by_se, int(active_cus)


def _validate_timeline(
    timeline: wave_timeline.TimelineData,
    submit_start: int,
    submit_end: int,
    expected_by_se: dict[int, int],
) -> None:
    total_starts = 0
    bad_ends = 0
    for engine in timeline.engines:
        if engine["first_clock"] > submit_start or engine["last_clock"] < submit_end:
            raise IdleError(
                f"stream {engine['index']} does not cover the window: its clock points run from "
                f"{engine['first_clock']} to {engine['last_clock']}, the submit from {submit_start} to {submit_end}"
            )
        se = engine["shader_engine"]
        expected = expected_by_se.get(se)
        if expected is not None and engine["simd_count"] < expected:
            raise IdleError(
                f"shader engine {se} has waves on {engine['simd_count']} SIMDs, fewer than {expected} "
                f"(active CUs x 2)"
            )
        total_starts += engine["wave_starts"]
        bad_ends += engine["without_end"] + engine["ends_without_start"]
    if total_starts == 0:
        if bad_ends:
            raise IdleError("waves without end or ends without start above 0.1% (no waves started)")
        return
    share = bad_ends / total_starts
    if share > _WITHOUT_END_LIMIT:
        raise IdleError(
            f"{bad_ends} of {total_starts} waves have no end or ends have no start ({share:.2%}); "
            f"at most {_WITHOUT_END_LIMIT:.1%} is allowed"
        )


def _build_places(
    sweep_result: SweepResult,
    timeline: wave_timeline.TimelineData,
    trusted: bool,
    top: int,
    events: list[float],
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    engine_count = max(1, len(timeline.engines))
    names = sweep_result.names
    uncertain_id = sweep_result.uncertain_id
    app_draws = [
        (time, label)
        for time, label, _event, _programs, command in timeline.draws
        if command is None
    ]
    app_draws.sort(key=lambda item: item[0])
    draw_times = [item[0] for item in app_draws]
    draw_labels = [item[1] for item in app_draws]

    all_places: list[dict[str, Any]] = []
    for piece in sweep_result.pieces:
        begin = float(piece["start"])
        end = float(piece["end"])
        before_name, before_total = _majority(piece["before"], names, uncertain_id)
        after_counts = piece["after"] if piece["after"] is not None else [0] * len(names)
        after_name, after_total = _majority(after_counts, names, uncertain_id)
        if not trusted:
            before_display = "none" if before_total == 0 else "uncertain"
            after_display = "none" if after_total == 0 else "uncertain"
        else:
            before_display = "none" if before_total == 0 else _display_pass(before_name)
            after_display = "none" if after_total == 0 else _display_pass(after_name)
        inside = sorted(piece["passes"].items(), key=lambda item: (-item[1], item[0]))
        if trusted:
            passes_inside = [_display_pass(name) for name, _ in inside]
            if piece["uncertain_wave_us"] > 0:
                passes_inside.append("uncertain")
        else:
            passes_inside = ["uncertain"] if (inside or piece["uncertain_wave_us"] > 0) else []
        events_info = _event_summary(events, piece["zero_intervals"], engine_count)
        barriers = _barrier_entries(timeline.barriers, begin, end)
        last_label = _last_draw_before(draw_times, draw_labels, begin)
        if last_label is not None:
            last_label = _display_pass(last_label)
        all_places.append(
            {
                "begin_us": begin,
                "duration_us": end - begin,
                "no_shader_work_us": events_info["no_shader_work_us"],
                "pass_before": before_display,
                "pass_after": after_display,
                "passes_inside": passes_inside,
                "last_draw_label": last_label,
                "barriers": barriers,
                "events": events_info,
            }
        )
    pair_totals: dict[tuple[str, str], dict[str, Any]] = {}
    for place in all_places:
        key = (place["pass_before"], place["pass_after"])
        entry = pair_totals.setdefault(
            key,
            {
                "before": key[0],
                "after": key[1],
                "count": 0,
                "duration_us": 0.0,
                "no_shader_work_us": 0.0,
            },
        )
        entry["count"] += 1
        entry["duration_us"] += place["duration_us"]
        entry["no_shader_work_us"] += place["no_shader_work_us"]
    pairs = sorted(pair_totals.values(), key=lambda item: (-item["duration_us"], item["before"], item["after"]))
    ordered = sorted(all_places, key=lambda place: (-place["duration_us"], place["begin_us"]))
    selected = ordered[:top]
    longest = idle_places.longest_waves(selected, timeline.spans, timeline.span_stages)
    for place, wave in zip(selected, longest):
        if wave is None:
            place["longest_wave"] = None
        else:
            name = wave["pass"]
            if not trusted or name is None:
                shown = "uncertain"
            else:
                shown = _display_pass(name)
            place["longest_wave"] = {
                "pass": shown,
                "stage": wave["stage"],
                "overlap_us": wave["overlap_us"],
                "duration_us": wave["duration_us"],
            }
        place["waits"] = idle_places.waits_in_place(
            timeline.waits, place["begin_us"], place["begin_us"] + place["duration_us"]
        )
    return selected, len(all_places), pairs


def _passes_table(
    sweep_result: SweepResult, trusted: bool, max_fill: dict[str | None, float] | None = None
) -> list[dict[str, Any]]:
    max_fill = max_fill or {}
    if not trusted:
        own = sweep_result.wave_wall_us
        return [
            {
                "name": "uncertain",
                "own_us": own,
                "avg_waves": (sweep_result.wave_time_us / own) if own > 0 else 0.0,
                "overlap_us": None,
                "max_fill": None,
            }
        ]
    rows = []
    for name, stats in sweep_result.passes.items():
        rows.append(
            {
                "name": name,
                "own_us": stats["own_us"],
                "avg_waves": stats["avg_waves"],
                "overlap_us": stats["overlap_us"],
                "max_fill": max_fill.get(name),
            }
        )
    rows.sort(key=lambda row: (-row["own_us"], row["name"]))
    return rows


def idle_payload(session: CaptureSession, options: IdleOptions) -> dict[str, Any]:
    report = session.report
    streams, se_by_stream, asic = _check_capture(report)
    window = spm.primary_submit_window(report)
    if window is None:
        raise IdleError("the capture has no CMDBUF_SUBMIT timestamp for the window")
    submit_start, submit_end = window
    ticks_per_us = float(asic["timestamp_frequency_hz"]) / 1_000_000.0
    capacity, expected_by_se, active_cus = _capacity_and_expected(asic)
    if capacity <= 0:
        raise IdleError("the active CU mask gives no capacity")

    try:
        code = hot.read_code(report, options.isa_tool)
        walker = hot.walker_path(options.helper, options.build_helper)
    except hot.HotError as error:
        raise IdleError(str(error)) from error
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
    _validate_timeline(timeline, submit_start, submit_end, expected_by_se)
    result = sweep(timeline.spans, (0.0, timeline.window_us), capacity, options.low)
    if result.peak_waves > capacity:
        raise IdleError(f"peak of {result.peak_waves} waves is above the capacity of {capacity} slots")
    five_percent = (
        sweep(timeline.spans, (0.0, timeline.window_us), capacity, 5.0)
        if options.low < 5
        else None
    )

    check = timeline.leave_one_out
    leave_one_out_share = (check["ok"] / check["total"]) if check["total"] else 1.0
    uncertain_share = result.uncertain_wave_time_us / result.wave_time_us if result.wave_time_us > 0 else 0.0
    trusted = _names_trusted(leave_one_out_share, uncertain_share)
    events = sorted(timeline.events)
    places, places_total, pairs = _build_places(result, timeline, trusted, options.top, events)

    derived_chunks = (report.get("spm") or {}).get("derived_chunks") or []
    if derived_chunks:
        counters = pass_counters.analyze_counters(
            derived_chunks[0],
            timeline.spans,
            window_us=timeline.window_us,
            submit_start=submit_start,
            ticks_per_us=ticks_per_us,
            capacity=capacity,
            pass_own_us={name: stats["own_us"] for name, stats in result.passes.items()},
        )
        if counters.get("available") and not trusted:
            counters = {**counters, "passes": {}}
            counters["note"] = "pass names are uncertain; SPM figures per pass are not shown"
    else:
        counters = {"available": False, "note": "No SPM counters in this capture."}

    overlap_us = result.overlap_us if trusted else None
    totals: dict[str, Any] = {
        "no_shader_work_us": result.no_wave_us,
        "no_shader_work_share": result.no_wave_us / timeline.window_us if timeline.window_us else 0.0,
        "low_us": result.low_us,
        "low_share": result.low_us / timeline.window_us if timeline.window_us else 0.0,
        "mean_waves": result.mean_waves,
        "overlap_us": overlap_us,
        "overlap_share": (overlap_us / timeline.window_us) if overlap_us is not None and timeline.window_us else None,
        "wave_time_us": result.wave_time_us,
        "uncertain_wave_time_us": result.uncertain_wave_time_us,
        "uncertain_share": uncertain_share,
        "peak_waves": result.peak_waves,
    }
    if five_percent is not None:
        totals["low5_us"] = five_percent.low_us
        totals["low5_share"] = five_percent.low_us / timeline.window_us if timeline.window_us else 0.0
    return {
        "file": str(session.path),
        "chip": hot.SUPPORTED_CHIP,
        "window_us": timeline.window_us,
        "capacity": capacity,
        "active_cus": active_cus,
        "low_percent": options.low,
        "top": options.top,
        "totals": totals,
        "leave_one_out": {
            "same_neighbours": check["total"],
            "correct": check["ok"],
            "share": leave_one_out_share,
        },
        "passes_trusted": trusted,
        "places_total": places_total,
        "places": places,
        "pairs": pairs,
        "passes": _passes_table(
            result, trusted, occupancy.pass_max_fill(report, code.entries, timeline.program_us)
        ),
        "counters": counters,
        "notes": list(IDLE_NOTES),
    }


# ---- text ------------------------------------------------------------------------------------------------------


def _barrier_text(entry: dict[str, Any]) -> str:
    parts: list[str] = []
    if entry["kind"] == "start":
        internal = " internal" if entry.get("internal") else ""
        parts.append(f"start reason {entry['reason']}{internal}")
    if "flags" in entry:
        flags = entry.get("flags") or []
        layout = entry.get("layout_transitions") or 0
        if entry.get("wait_type_unknown"):
            parts.append("barrier recorded, wait type not known")
        elif flags:
            parts.append("flags " + ", ".join(flags))
        else:
            parts.append("end marker")
        if layout:
            parts.append(f"layout transitions {layout}")
    return "; ".join(parts)


def _longest_wave_text(wave: dict[str, Any] | None) -> str:
    if wave is None:
        return "longest wave: none"
    return (
        f"longest wave: {wave['pass']} {wave['stage']}, "
        f"{wave['overlap_us']:.1f} us here of {wave['duration_us']:.1f} us"
    )


def _waits_text(waits: list[dict[str, Any]]) -> str:
    if not waits:
        return "no wait written here: the capture does not show the cause"
    parts = [
        f"{row['wait']} x{row['count']}, front end then quiet {row['front_end_quiet_us']:.1f} us"
        for row in waits
    ]
    return "waits written here: " + "; ".join(parts)


def _counter_lines(counters: dict[str, Any]) -> list[str]:
    if not counters.get("available"):
        return [counters.get("note", "SPM counters are unavailable.")]
    control = counters["control"]
    lines = [
        f"SPM counters: control {control['zero_l0_requests']}/{control['zero_wave_samples']} samples without "
        f"waves have zero L0 requests ({control['share']:.1%})",
    ]
    for name, entry in counters.get("passes", {}).items():
        label = _display_pass(name)
        coverage = entry["coverage"] * 100.0
        line = f"  {label}: {entry['samples']} samples, {coverage:.1f}% of its time"
        if entry.get("too_few"):
            lines.append(line + " - too few samples")
            continue
        lines.append(line)
        if entry.get("hitrates"):
            rates = ", ".join(
                f"{item['name']} {item['rate']:.1%}"
                if item["rate"] is not None
                else f"{item['name']} no requests"
                for item in entry["hitrates"]
            )
            lines.append(f"    hit rates (sum hits / sum requests): {rates}")
        busy = entry.get("busy") or {}
        if busy:
            parts = []
            for counter_name, ratio in busy.items():
                value = f"{ratio['ratio']:.1%}" if ratio["ratio"] is not None else "no cycles"
                parts.append(f"{counter_name} {value}")
            lines.append("    " + ", ".join(parts) + " (sum over Gpu Busy Cycles)")
        if entry.get("vram_bytes_per_second") is not None:
            rate = entry["vram_bytes_per_second"]
            lines.append(f"    local video memory {rate / 1e6:.1f} MB/s over the sample length")
    if counters.get("note") and counters.get("available"):
        lines.append(counters["note"])
    lines.append("Busy is high in almost every pass and tells them apart poorly.")
    return lines


def render_idle(payload: dict[str, Any]) -> str:
    totals = payload["totals"]
    window = payload["window_us"]
    low_percent = payload["low_percent"]
    check = payload["leave_one_out"]
    header = (
        f"{Path(payload['file']).name}: {totals['no_shader_work_us']:.1f} us without shader work "
        f"({totals['no_shader_work_share']:.1%} of the {window:.2f} us submit window), "
        f"{totals['low_us']:.1f} us ({totals['low_share']:.1%}) at most {low_percent}% of the slots"
    )
    if "low5_us" in totals:
        header += f", {totals['low5_us']:.1f} us ({totals['low5_share']:.1%}) at most 5% of the slots"
    lines = [
        header,
        *(f"- {note}" for note in payload["notes"]),
        "",
        f"window {window:.2f} us, {payload['capacity']} slots ({payload['active_cus']} active CUs x 2 SIMDs x "
        f"{payload['capacity'] // max(1, payload['active_cus'] * 2)} wave slots)",
        f"  no shader work: {totals['no_shader_work_us']:.1f} us ({totals['no_shader_work_share']:.1%})",
        f"  at most {low_percent}% of the slots: {totals['low_us']:.1f} us ({totals['low_share']:.1%})",
    ]
    if "low5_us" in totals:
        lines.append(f"  at most 5% of the slots: {totals['low5_us']:.1f} us ({totals['low5_share']:.1%})")
    lines.append(
        f"  average waves: {totals['mean_waves']:.0f} of {payload['capacity']} slots; peak {totals['peak_waves']}"
    )
    if totals["overlap_us"] is not None:
        lines.append(
            f"  waves of 2 or more certain passes at once: at least {totals['overlap_us']:.1f} us "
            f"({totals['overlap_share']:.1%})"
        )
    else:
        lines.append("  overlap not shown: pass names are uncertain")
    lines.append(
        f"  wave time without a certain pass: {totals['uncertain_share']:.1%} of {totals['wave_time_us']:.1f} us"
    )
    lines.append(
        f"  leave-one-out: {check['correct']} of {check['same_neighbours']} agree when both neighbours have the "
        f"same pass ({check['share']:.1%}); pass names {'trusted' if payload['passes_trusted'] else 'uncertain'}"
    )

    lines += [
        "",
        f"places with at most {low_percent}% of the slots filled (longest {len(payload['places'])} of "
        f"{payload['places_total']}):",
    ]
    if not payload["places"]:
        lines.append("  none")
    for number, place in enumerate(payload["places"], 1):
        events = place["events"]
        lines += [
            f"  {number}. {place['begin_us']:.2f} us for {place['duration_us']:.2f} us "
            f"(no shader work {place['no_shader_work_us']:.2f} us)",
            f"     pass before: {place['pass_before']}; after: {place['pass_after']}",
            f"     passes inside: {', '.join(place['passes_inside']) if place['passes_inside'] else 'none'}",
            f"     last draw label before: {place['last_draw_label'] if place['last_draw_label'] is not None else 'none'}",
            f"     barriers inside: {len(place['barriers']) if place['barriers'] else 'none'}"
            + (
                " (" + "; ".join(_barrier_text(item) for item in place["barriers"]) + ")"
                if place["barriers"]
                else ""
            ),
        ]
        lines.append("     " + _longest_wave_text(place.get("longest_wave")))
        lines.append("     " + _waits_text(place.get("waits") or []))
        if events["no_shader_work_us"] > 0:
            lines.append(
                f"     events in the no-shader-work part: {events['events']} "
                f"({events['events_per_us_per_engine']:.2f}/us per engine), "
                f"longest silence {events['longest_silence_us']:.2f} us - {events['work']}"
            )
        else:
            lines.append("     events in the no-shader-work part: no part without waves")

    lines += ["", "pairs (pass before -> pass after, sorted by total duration):"]
    if not payload["pairs"]:
        lines.append("  none")
    for pair in payload["pairs"]:
        lines.append(
            f"  {pair['before']} -> {pair['after']}: {pair['count']} places, {pair['duration_us']:.2f} us total, "
            f"{pair['no_shader_work_us']:.2f} us without shader work"
        )

    lines += ["", "per pass (sorted by time):"]
    if not payload["passes"]:
        lines.append("  none")
    for row in payload["passes"]:
        overlap = f", overlap at least {row['overlap_us']:.1f} us" if row["overlap_us"] is not None else ""
        lines.append(
            f"  {_display_pass(row['name'])}: {row['own_us']:.1f} us, average {row['avg_waves']:.0f} waves{overlap}"
        )

    lines += ["", *_counter_lines(payload["counters"])]
    return "\n".join(lines)
