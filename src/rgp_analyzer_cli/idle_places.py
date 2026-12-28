"""Per-place details for ``rgp-analyzer idle``: the longest wave and the wait lines written in a place."""

from __future__ import annotations

import bisect
from typing import Any

#: Event register (0xff) low-six-bit types that make the front end wait for shader work, with the event names of
#: Mesa's gfx11 registers.
WAIT_TYPES: dict[int, str] = {
    7: "compute (CS_PARTIAL_FLUSH)",
    15: "vertex (VS_PARTIAL_FLUSH)",
    16: "pixel (PS_PARTIAL_FLUSH)",
    20: "colour+depth flush (CACHE_FLUSH_AND_INV_TS_EVENT)",
    40: "end of pipe (BOTTOM_OF_PIPE_TS)",
    43: "depth (FLUSH_AND_INV_DB_DATA_TS)",
    45: "colour (FLUSH_AND_INV_CB_DATA_TS)",
}

#: A wait line written up to this many microseconds before a place still belongs to it.
WAIT_BEFORE_US = 1.0
#: The quiet figure is the longest gap over this many following front-end writes.
QUIET_GAPS = 4


def longest_waves(
    places: list[dict[str, Any]],
    spans: list[tuple[float, float, str | None]],
    span_stages: list[str],
) -> list[dict[str, Any] | None]:
    """The wave with the largest overlap with each place, or None when no wave overlaps it.

    ``places`` are disjoint stretches with ``begin_us`` and ``duration_us``; ``span_stages`` is parallel to ``spans``
    and holds ``pixel``, ``geometry`` or ``compute``. The returned ``pass`` is the raw span name.
    """
    if not places:
        return []
    if not spans or len(span_stages) != len(spans):
        return [None] * len(places)
    order = sorted(range(len(places)), key=lambda index: places[index]["begin_us"])
    begins = [places[index]["begin_us"] for index in order]
    ends = [places[index]["begin_us"] + places[index]["duration_us"] for index in order]
    best: list[tuple[float, float, str | None, str] | None] = [None] * len(places)
    count = len(order)
    for index, (start, end, name) in enumerate(spans):
        duration = end - start
        if duration <= 0.0:
            continue
        slot = bisect.bisect_right(ends, start)
        while slot < count and begins[slot] < end:
            place = order[slot]
            overlap = min(end, ends[slot]) - max(start, begins[slot])
            current = best[place]
            if overlap > 0.0 and (
                current is None
                or overlap > current[0]
                or (overlap == current[0] and duration > current[1])
            ):
                best[place] = (overlap, duration, name, span_stages[index])
            slot += 1
    result: list[dict[str, Any] | None] = []
    for current in best:
        if current is None:
            result.append(None)
            continue
        overlap, duration, name, stage = current
        result.append({"pass": name, "stage": stage, "overlap_us": overlap, "duration_us": duration})
    return result


def waits_in_place(
    waits: list[tuple[float, int, float]],
    begin: float,
    end: float,
) -> list[dict[str, Any]]:
    """Wait lines of ``[begin - 1 us, end)``, one entry per type, biggest count first.

    ``waits`` holds ``(time_us, event type, front_end_quiet_us)`` from the marker stream. Unknown event types are not
    shown.
    """
    start = begin - WAIT_BEFORE_US
    found: dict[int, tuple[int, float]] = {}
    for time_us, wait_type, quiet_us in waits:
        if not (start <= time_us < end):
            continue
        if wait_type not in WAIT_TYPES:
            continue
        entry = found.get(wait_type)
        if entry is None:
            found[wait_type] = (1, quiet_us)
        else:
            found[wait_type] = (entry[0] + 1, max(entry[1], quiet_us))
    rows = [
        {"wait": WAIT_TYPES[wait_type], "count": count, "front_end_quiet_us": quiet}
        for wait_type, (count, quiet) in found.items()
    ]
    rows.sort(key=lambda row: (-row["count"], row["wait"]))
    return rows
