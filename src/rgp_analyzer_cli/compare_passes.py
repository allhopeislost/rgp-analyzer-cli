"""``rgp-analyzer compare-passes``: compare two captures pass by pass.

Each capture is read with ``passes`` (wave cycles and waves per pass) and ``idle`` (own time, average waves and
SPM counters per pass). A pass gets a verdict from the relative change of its own time and wave cycles: heavier
or lighter when both move by more than 10 %, same when both stay within 10 %, mixed otherwise, and unclear when
its pass name is uncertain.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import idle, passes
from .idle import IdleError, _display_pass
from .models import CaptureSession, IdleOptions, PassesOptions
from .passes import PassesError
from .services import load_capture

__all__ = ["ComparePassesError", "compare_payload", "render_compare_passes"]

_THRESHOLD = 0.10
_METRICS = ("own_us", "wave_cycles", "waves", "avg_waves", "mem_stalled", "vram_mb_estimated")
# Bytes per second times microseconds, divided by 1e6 (microseconds per second) and 1e6 (bytes per megabyte).
_VRAM_MB_DIVISOR = 1e12

COMPARE_NOTES = (
    "The captures are not a baseline and may not show the same view.",
    "Wave cycles cover the followed SIMDs only.",
    "Passes overlap, so the differences do not add up to frame time.",
    "This does not predict what a change is worth; measure with the change made.",
)


class ComparePassesError(RuntimeError):
    """The two captures cannot be compared; the text says why."""


def _blank_figures() -> dict[str, Any]:
    return {name: None for name in _METRICS}


def _collect(label: str, session: CaptureSession) -> dict[str, Any]:
    name = session.path.name
    try:
        passes_out = passes.passes_payload(session, PassesOptions())
    except PassesError as error:
        raise ComparePassesError(f"{label} {name}: {error}") from error
    try:
        idle_out = idle.idle_payload(session, IdleOptions())
    except IdleError as error:
        raise ComparePassesError(f"{label} {name}: {error}") from error
    if not idle_out.get("passes_trusted"):
        raise ComparePassesError(f"{label} {name}: pass names are uncertain")

    by_pass: dict[str, dict[str, Any]] = {}
    for row in passes_out.get("rows", []):
        entry = by_pass.setdefault(row["pass"], _blank_figures())
        entry["wave_cycles"] = (entry["wave_cycles"] or 0.0) + row["wave_cycles"]
        entry["waves"] = (entry["waves"] or 0.0) + row["waves"]

    counters = idle_out.get("counters") or {}
    counter_passes = (counters.get("passes") or {}) if counters.get("available") else {}
    for row in idle_out.get("passes", []):
        raw_name = row.get("name")
        entry = by_pass.setdefault(_display_pass(raw_name), _blank_figures())
        entry["own_us"] = row.get("own_us")
        entry["avg_waves"] = row.get("avg_waves")
        counter = counter_passes.get(raw_name)
        if counter is None:
            continue
        stalled = (counter.get("busy") or {}).get("Memory unit stalled")
        if stalled is not None:
            entry["mem_stalled"] = stalled.get("ratio")
        rate = counter.get("vram_bytes_per_second")
        if rate is not None and entry["own_us"] is not None:
            entry["vram_mb_estimated"] = rate * entry["own_us"] / _VRAM_MB_DIVISOR

    return {
        "file": str(idle_out.get("file", session.path)),
        "chip": idle_out.get("chip"),
        "capacity": idle_out.get("capacity"),
        "window_us": idle_out.get("window_us"),
        "passes": by_pass,
    }


def _delta(before: Any, after: Any) -> Any:
    if before is None or after is None:
        return None
    return after - before


def _relative(before: Any, after: Any) -> float | None:
    if before is None or after is None or before == 0:
        return None
    return (after - before) / before


def _change_for_verdict(relative: float | None, before: Any, after: Any) -> float | None:
    if relative is not None:
        return relative
    if before == 0 and after == 0:
        return 0.0
    return None


def _verdict(name: str, baseline: dict[str, Any] | None, candidate: dict[str, Any] | None,
             relative: dict[str, Any] | None) -> str:
    if baseline is None:
        return "only in candidate"
    if candidate is None:
        return "only in baseline"
    if name == "uncertain":
        return "unclear"
    own = _change_for_verdict(relative["own_us"], baseline["own_us"], candidate["own_us"])
    cycles = _change_for_verdict(relative["wave_cycles"], baseline["wave_cycles"], candidate["wave_cycles"])
    if own is None or cycles is None:
        return "mixed"
    if own > _THRESHOLD and cycles > _THRESHOLD:
        return "heavier"
    if own < -_THRESHOLD and cycles < -_THRESHOLD:
        return "lighter"
    if -_THRESHOLD <= own <= _THRESHOLD and -_THRESHOLD <= cycles <= _THRESHOLD:
        return "same"
    return "mixed"


def _row(name: str, baseline: dict[str, Any] | None, candidate: dict[str, Any] | None) -> dict[str, Any]:
    if baseline is None or candidate is None:
        return {
            "pass": name,
            "verdict": _verdict(name, baseline, candidate, None),
            "baseline": baseline,
            "candidate": candidate,
            "delta": None,
            "relative": None,
        }
    delta = {metric: _delta(baseline[metric], candidate[metric]) for metric in _METRICS}
    relative = {metric: _relative(baseline[metric], candidate[metric]) for metric in _METRICS}
    return {
        "pass": name,
        "verdict": _verdict(name, baseline, candidate, relative),
        "baseline": baseline,
        "candidate": candidate,
        "delta": delta,
        "relative": relative,
    }


def _sort_key(row: dict[str, Any]) -> tuple[int, float, str]:
    delta = None if row["delta"] is None else row["delta"]["wave_cycles"]
    if delta is None:
        return (1, 0.0, row["pass"])
    return (0, -abs(delta), row["pass"])


def compare_payload(baseline: CaptureSession, candidate: CaptureSession) -> dict[str, Any]:
    base = _collect("baseline", baseline)
    cand = _collect("candidate", candidate)
    if base["chip"] != cand["chip"]:
        raise ComparePassesError(f"different chips: {base['chip']} and {cand['chip']}")
    if base["capacity"] != cand["capacity"]:
        raise ComparePassesError(f"different capacities: {base['capacity']} and {cand['capacity']}")
    rows = [
        _row(name, base["passes"].get(name), cand["passes"].get(name))
        for name in sorted(set(base["passes"]) | set(cand["passes"]))
    ]
    rows.sort(key=_sort_key)
    return {
        "baseline": {
            "file": base["file"],
            "chip": base["chip"],
            "capacity": base["capacity"],
            "window_us": base["window_us"],
        },
        "candidate": {
            "file": cand["file"],
            "chip": cand["chip"],
            "capacity": cand["capacity"],
            "window_us": cand["window_us"],
        },
        "passes": rows,
        "notes": list(COMPARE_NOTES),
    }


# ---- text ------------------------------------------------------------------------------------------------------


def _number(value: Any, digits: int, suffix: str = "") -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}{suffix}"


def _signed(value: float | None, digits: int, suffix: str = "") -> str:
    if value is None:
        return "-"
    return f"{value:+.{digits}f}{suffix}"


def _relative_text(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:+.1%}"


def _figures_line(label: str, figures: dict[str, Any]) -> str:
    return (
        f"    {label}: own time {_number(figures['own_us'], 1, ' us')}, "
        f"wave cycles {_number(figures['wave_cycles'], 0)}, "
        f"waves {_number(figures['waves'], 0)}, "
        f"average waves {_number(figures['avg_waves'], 2)}, "
        f"memory stalled {_number(None if figures['mem_stalled'] is None else figures['mem_stalled'] * 100, 1, '%')}, "
        f"VRAM {_number(figures['vram_mb_estimated'], 2, ' MB (estimate)')}"
    )


def _change_line(row: dict[str, Any]) -> str:
    delta = row["delta"]
    relative = row["relative"]
    stalled = None if delta["mem_stalled"] is None else delta["mem_stalled"] * 100
    return (
        f"    change: own time {_signed(delta['own_us'], 1, ' us')} ({_relative_text(relative['own_us'])}), "
        f"wave cycles {_signed(delta['wave_cycles'], 0)} ({_relative_text(relative['wave_cycles'])}), "
        f"average waves {_signed(delta['avg_waves'], 2)}, "
        f"memory stalled {_signed(stalled, 1, ' points')}, "
        f"VRAM {_signed(delta['vram_mb_estimated'], 2, ' MB (estimate)')}"
    )


def render_compare_passes(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]
    candidate = payload["candidate"]
    lines = [
        f"baseline: {Path(baseline['file']).name}, {baseline['capacity']} slots, {baseline['chip']}, "
        f"{_number(baseline['window_us'], 2, ' us')} window",
        f"candidate: {Path(candidate['file']).name}, {candidate['capacity']} slots, {candidate['chip']}, "
        f"{_number(candidate['window_us'], 2, ' us')} window",
        *(f"- {note}" for note in payload["notes"]),
        "",
        "passes (sorted by absolute wave-cycle change):",
    ]
    if not payload["passes"]:
        lines.append("  none")
    for row in payload["passes"]:
        lines.append(f"  {row['pass']}: {row['verdict']}")
        if row["baseline"] is not None:
            lines.append(_figures_line("baseline", row["baseline"]))
        if row["candidate"] is not None:
            lines.append(_figures_line("candidate", row["candidate"]))
        if row["delta"] is not None:
            lines.append(_change_line(row))
    return "\n".join(lines)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("compare-passes", help="compare two captures pass by pass")
    parser.add_argument("baseline_rgp", type=Path)
    parser.add_argument("candidate_rgp", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")


def run(args: argparse.Namespace) -> int:
    try:
        baseline = load_capture(args.baseline_rgp)
        candidate = load_capture(args.candidate_rgp)
        payload = compare_payload(baseline, candidate)
    except ComparePassesError as error:
        print(f"rgp-analyzer compare-passes: {error}", file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0
    print(render_compare_passes(payload))
    return 0
