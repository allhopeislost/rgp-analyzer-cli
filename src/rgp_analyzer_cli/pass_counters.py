"""SPM counters per pass, for captures that carry a DERIVED_SPM_DB chunk.

A sample is put by a pass only when that pass has at least 90 % of the wave time in the sample and in both
neighbouring samples, the sample's fill is at least 5 %, and its length is at most 1.5 times the median. Ratios
are sums over the samples of a pass, never averages of percentages. Before any figure is used, samples whose
interval is entirely without waves are checked against the L0 request counter.
"""

from __future__ import annotations

import bisect
from array import array
from typing import Any

from .wave_timeline import IdleError

_CACHE_COUNTERS = (
    "Instruction cache hit",
    "Scalar cache hit",
    "L0 cache hit",
    "L1 cache hit",
    "L2 cache hit",
)
_RATIO_COUNTERS = {
    "Memory unity busy": "Gpu Busy Cycles",
    "Memory unit stalled": "Gpu Busy Cycles",
}
_VRAM_COUNTER = "Local video memory bytes"
_MIN_SAMPLES = 5
_PASS_SHARE = 0.90
_MIN_FILL = 0.05
_MAX_LENGTH_FACTOR = 1.5
_MIN_ZERO_SAMPLES = 3
_ZERO_L0_SHARE = 0.95


def _counter(derived: dict[str, Any], name: str) -> dict[str, Any] | None:
    for counter in derived.get("counters", []):
        if counter.get("name") == name:
            return counter
    return None


def _component(counter: dict[str, Any], name: str) -> dict[str, Any] | None:
    for component in counter.get("components", []):
        if component.get("name") == name:
            return component
    return None


def build_samples(
    timestamps: list[int],
    submit_start: int,
    window_us: float,
    ticks_per_us: float,
) -> list[dict[str, Any]]:
    """The SPM sample intervals (between two timestamps) that overlap the submit window."""
    samples: list[dict[str, Any]] = []
    for index in range(1, len(timestamps)):
        start_ticks = timestamps[index - 1]
        end_ticks = timestamps[index]
        if end_ticks <= start_ticks:
            continue
        raw_start = (start_ticks - submit_start) / ticks_per_us
        raw_end = (end_ticks - submit_start) / ticks_per_us
        start_us = max(0.0, raw_start)
        end_us = min(window_us, raw_end)
        if end_us <= start_us:
            continue
        samples.append(
            {
                "original": index,
                "start": start_us,
                "end": end_us,
                "duration": end_us - start_us,
                "length_ticks": end_ticks - start_ticks,
                "whole_in_window": raw_start >= 0.0 and raw_end <= window_us,
            }
        )
    return samples


def wave_times_per_sample(
    spans: list[tuple[float, float, str | None]],
    samples: list[dict[str, Any]],
) -> tuple[dict[str | None, array], array]:
    """Integral of the running waves of each pass over every sample, in wave-microseconds."""
    count = len(samples)
    starts = [sample["start"] for sample in samples]
    ends = [sample["end"] for sample in samples]
    durations = [sample["duration"] for sample in samples]
    pass_edges: dict[str | None, array] = {}
    pass_middle: dict[str | None, array] = {}
    total_edge = array("d", [0.0]) * (count + 1)
    total_middle = array("d", [0.0]) * (count + 1)

    def arrays(name: str | None) -> tuple[array, array]:
        if name not in pass_edges:
            pass_edges[name] = array("d", [0.0]) * (count + 1)
            pass_middle[name] = array("d", [0.0]) * (count + 1)
        return pass_edges[name], pass_middle[name]

    if count:
        last_end = ends[-1]
        for start, end, name in spans:
            if end <= start or start >= last_end or end <= starts[0]:
                continue
            left = max(start, starts[0])
            right = min(end, last_end)
            if right <= left:
                continue
            first = bisect.bisect_right(ends, left)
            if first >= count:
                continue
            last = bisect.bisect_left(ends, right)
            if last >= count:
                last = count - 1
            if last < first:
                continue
            edge, middle = arrays(name)
            if first == last:
                amount = right - left
                edge[first] += amount
                total_edge[first] += amount
                continue
            head = ends[first] - left
            tail = right - starts[last]
            edge[first] += head
            total_edge[first] += head
            edge[last] += tail
            total_edge[last] += tail
            if last > first + 1:
                middle[first + 1] += 1.0
                middle[last] -= 1.0
                total_middle[first + 1] += 1.0
                total_middle[last] -= 1.0

    pass_values: dict[str | None, array] = {}
    for name, edge in pass_edges.items():
        middle = pass_middle[name]
        values = array("d", [0.0]) * count
        running = 0.0
        for index in range(count):
            running += middle[index]
            value = edge[index] + running * durations[index]
            if value:
                values[index] = value
        pass_values[name] = values

    total_values = array("d", [0.0]) * count
    running = 0.0
    for index in range(count):
        running += total_middle[index]
        value = total_edge[index] + running * durations[index]
        if value:
            total_values[index] = value
    return pass_values, total_values


def _positions_by_original(samples: list[dict[str, Any]]) -> dict[int, int]:
    return {sample["original"]: position for position, sample in enumerate(samples)}


def _neighbours(
    sample: dict[str, Any],
    positions_by_original: dict[int, int],
) -> tuple[int | None, int | None]:
    original = sample["original"]
    return positions_by_original.get(original - 1), positions_by_original.get(original + 1)


def _zero_wave_control(
    derived: dict[str, Any],
    samples: list[dict[str, Any]],
    total_wave: array,
) -> dict[str, Any]:
    zero_positions = [
        position
        for position, value in enumerate(total_wave)
        if value == 0.0 and samples[position]["whole_in_window"]
    ]
    if len(zero_positions) < _MIN_ZERO_SAMPLES:
        raise IdleError(
            f"SPM control failed: only {len(zero_positions)} samples wholly inside the window without waves, "
            f"at least {_MIN_ZERO_SAMPLES} needed"
        )
    l0 = _counter(derived, "L0 cache hit")
    l0_requests = _component(l0, "Requests") if l0 else None
    if l0_requests is None:
        raise IdleError("SPM control failed: the capture has no L0 request counter to compare with the waves")
    zero_requests = sum(
        1
        for position in zero_positions
        if float(l0_requests["values"][samples[position]["original"]]) == 0.0
    )
    share = zero_requests / len(zero_positions)
    if share < _ZERO_L0_SHARE:
        raise IdleError(
            f"SPM control failed: only {share:.1%} of {len(zero_positions)} samples without waves have "
            f"zero L0 requests ({_ZERO_L0_SHARE:.0%} needed)"
        )
    return {
        "zero_wave_samples": len(zero_positions),
        "zero_l0_requests": zero_requests,
        "share": share,
    }


def _assign_samples(
    samples: list[dict[str, Any]],
    pass_values: dict[str | None, array],
    total_wave: array,
    positions_by_original: dict[int, int],
    capacity: int,
    median_length: float,
) -> dict[str, list[int]]:
    assigned: dict[str, list[int]] = {}
    for position, sample in enumerate(samples):
        if sample["length_ticks"] > _MAX_LENGTH_FACTOR * median_length:
            continue
        if total_wave[position] <= 0.0:
            continue
        fill = total_wave[position] / (sample["duration"] * capacity)
        if fill + 1e-12 < _MIN_FILL:
            continue
        before, after = _neighbours(sample, positions_by_original)
        if before is None or after is None:
            continue
        if total_wave[before] <= 0.0 or total_wave[after] <= 0.0:
            continue
        for name, values in pass_values.items():
            if name is None:
                continue
            if values[position] / total_wave[position] + 1e-12 < _PASS_SHARE:
                continue
            if values[before] / total_wave[before] + 1e-12 < _PASS_SHARE:
                continue
            if values[after] / total_wave[after] + 1e-12 < _PASS_SHARE:
                continue
            assigned.setdefault(name, []).append(position)
            break
    return assigned


def _ratio_sum(
    counter: dict[str, Any],
    positions: list[int],
    samples: list[dict[str, Any]],
) -> dict[str, Any] | None:
    numerator = _component(counter, "Hits")
    denominator = _component(counter, "Requests")
    if numerator is None or denominator is None:
        return None
    hits = sum(float(numerator["values"][samples[position]["original"]]) for position in positions)
    requests = sum(float(denominator["values"][samples[position]["original"]]) for position in positions)
    return {
        "hits": hits,
        "requests": requests,
        "rate": (hits / requests) if requests else None,
    }


def _busy_ratio(
    counter: dict[str, Any],
    denominator_name: str,
    positions: list[int],
    samples: list[dict[str, Any]],
) -> dict[str, Any] | None:
    denominator = _component(counter, denominator_name)
    others = [component for component in counter.get("components", []) if component.get("name") != denominator_name]
    if denominator is None or not others:
        return None
    numerator = others[0]
    busy = sum(float(numerator["values"][samples[position]["original"]]) for position in positions)
    total = sum(float(denominator["values"][samples[position]["original"]]) for position in positions)
    return {
        "cycles": busy,
        "base": total,
        "ratio": (busy / total) if total else None,
    }


def _pass_figures(
    derived: dict[str, Any],
    positions: list[int],
    samples: list[dict[str, Any]],
    own_us: float,
    frequency: float,
) -> dict[str, Any]:
    covered = sum(samples[position]["duration"] for position in positions)
    entry: dict[str, Any] = {
        "samples": len(positions),
        "coverage": (covered / own_us) if own_us > 0 else 0.0,
    }
    if len(positions) < _MIN_SAMPLES:
        entry["too_few"] = True
        return entry
    entry["too_few"] = False
    hitrates: list[dict[str, Any]] = []
    for counter_name in _CACHE_COUNTERS:
        counter = _counter(derived, counter_name)
        if counter is None:
            continue
        ratio = _ratio_sum(counter, positions, samples)
        if ratio is not None:
            hitrates.append({"name": counter_name, **ratio})
    entry["hitrates"] = hitrates
    busy: dict[str, Any] = {}
    for counter_name, denominator_name in _RATIO_COUNTERS.items():
        counter = _counter(derived, counter_name)
        if counter is None:
            continue
        ratio = _busy_ratio(counter, denominator_name, positions, samples)
        if ratio is not None:
            busy[counter_name] = ratio
    entry["busy"] = busy
    vram = _counter(derived, _VRAM_COUNTER)
    if vram is not None:
        total_bytes = sum(float(vram["values"][samples[position]["original"]]) for position in positions)
        total_seconds = sum(samples[position]["length_ticks"] for position in positions) / frequency
        entry["vram_bytes_per_second"] = (total_bytes / total_seconds) if total_seconds > 0 else None
    return entry


def analyze_counters(
    derived: dict[str, Any],
    spans: list[tuple[float, float, str | None]],
    *,
    window_us: float,
    submit_start: int,
    ticks_per_us: float,
    capacity: int,
    pass_own_us: dict[str, float],
) -> dict[str, Any]:
    """Attribute SPM samples to passes, check the zero-wave control and add up the ratios."""
    timestamps_block = derived.get("timestamps") or {}
    timestamps = timestamps_block.get("samples") or []
    if derived.get("status") != "ok" or len(timestamps) < 2:
        return {
            "available": False,
            "note": f"SPM counters are unavailable (status {derived.get('status', 'missing')}).",
        }
    samples = build_samples(timestamps, submit_start, window_us, ticks_per_us)
    if not samples:
        return {"available": False, "note": "SPM samples do not overlap the submit window."}
    median_length = timestamps_block.get("median_delta_ticks")
    if not median_length:
        deltas = sorted(
            float(timestamps[index] - timestamps[index - 1])
            for index in range(1, len(timestamps))
            if timestamps[index] > timestamps[index - 1]
        )
        median_length = deltas[len(deltas) // 2] if deltas else 0.0
    pass_values, total_wave = wave_times_per_sample(spans, samples)
    positions_by_original = _positions_by_original(samples)
    control = _zero_wave_control(derived, samples, total_wave)
    assigned = _assign_samples(
        samples,
        pass_values,
        total_wave,
        positions_by_original,
        capacity,
        median_length,
    )
    frequency = timestamps_block.get("timestamp_frequency_hz") or (ticks_per_us * 1_000_000.0)
    passes_out = {
        name: _pass_figures(derived, assigned.get(name, []), samples, own_us, frequency)
        for name, own_us in pass_own_us.items()
    }
    return {"available": True, "control": control, "passes": passes_out}
