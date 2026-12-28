"""``rgp-analyzer memory``: SPM memory counters per pass in one table.

The figures come from ``idle``: pass own time, average waves and the SPM counters that ``idle`` attributes to
each pass. A pass with too few samples keeps its sample count and coverage, and every counter figure is withheld.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import pass_counters
from .idle import IdleError, _display_pass, idle_payload
from .models import CaptureSession, IdleOptions
from .services import load_capture

__all__ = ["MemoryTableError", "MemoryOptions", "memory_payload", "memory_from_idle", "render_memory"]

_L0_HIT, _L1_HIT, _L2_HIT = (
    name for name in pass_counters._CACHE_COUNTERS if name[:1] == "L" and name[1:2].isdigit()
)
_MEM_BUSY, _MEM_STALLED = pass_counters._RATIO_COUNTERS

_MEMORY_NOTES = (
    "Ratios are sums over the samples of a pass (hits over requests; busy and stalled cycles over Gpu Busy "
    "Cycles), not averages of percentages.",
    "Stalled is the worst texture unit, not an average; a low value rules memory out, a high value proves nothing.",
    "Busy is high in almost every pass and tells them apart poorly; no label follows from it.",
    "max% is the highest fill the registers allow per SIMD, from the followed waves; other limits are not counted.",
    "Local video memory is bytes per second over the sample length; the MB column is an estimate of that rate "
    "times the pass own time.",
    "Samples cover only part of each pass, and passes overlap; the MB column is not frame traffic.",
)


class MemoryTableError(RuntimeError):
    """The capture cannot be answered from; the text says why."""


@dataclass(frozen=True)
class MemoryOptions:
    helper: Path | None = None
    build_helper: bool = False
    isa_tool: str | None = None


def _hitrate(entry: dict[str, Any], name: str) -> float | None:
    for item in entry.get("hitrates", []):
        if item.get("name") == name:
            return item.get("rate")
    return None


def _counter_figures(
    entry: dict[str, Any] | None,
    own_us: float,
) -> dict[str, Any]:
    figures: dict[str, Any] = {
        "samples": None,
        "coverage": None,
        "too_few": None,
        "l0_hit": None,
        "l1_hit": None,
        "l2_hit": None,
        "mem_busy": None,
        "mem_stalled": None,
        "vram_gb_per_s": None,
        "vram_mb_estimated": None,
    }
    if entry is None:
        return figures
    figures["samples"] = entry["samples"]
    figures["coverage"] = entry["coverage"]
    figures["too_few"] = bool(entry.get("too_few"))
    if figures["too_few"]:
        return figures
    figures["l0_hit"] = _hitrate(entry, _L0_HIT)
    figures["l1_hit"] = _hitrate(entry, _L1_HIT)
    figures["l2_hit"] = _hitrate(entry, _L2_HIT)
    busy = entry.get("busy") or {}
    if _MEM_BUSY in busy:
        figures["mem_busy"] = busy[_MEM_BUSY].get("ratio")
    if _MEM_STALLED in busy:
        figures["mem_stalled"] = busy[_MEM_STALLED].get("ratio")
    rate = entry.get("vram_bytes_per_second")
    if rate is not None:
        gb_per_s = rate / 1e9
        figures["vram_gb_per_s"] = gb_per_s
        figures["vram_mb_estimated"] = gb_per_s * own_us / 1000.0
    return figures


def memory_from_idle(idle_data: dict[str, Any], *, allow_missing_counters: bool = False) -> dict[str, Any]:
    """The memory table from an ``idle_payload`` result."""
    if not idle_data["passes_trusted"]:
        raise MemoryTableError("pass names are uncertain; memory figures per pass are not shown")
    counters = idle_data["counters"]
    available = bool(counters.get("available"))
    notes = list(_MEMORY_NOTES)
    if not available:
        reason = counters.get("note") or "SPM counters are unavailable."
        if not allow_missing_counters:
            raise MemoryTableError(reason)
        notes.append(reason)
    capacity = idle_data["capacity"]
    counter_passes = (counters.get("passes") or {}) if available else {}
    rows = []
    for row in idle_data["passes"]:
        own_us = row["own_us"]
        avg_waves = row["avg_waves"]
        fill = (avg_waves / capacity) if capacity > 0 else None
        entry = counter_passes.get(row["name"]) if available else None
        rows.append(
            {
                "name": row["name"],
                "own_us": own_us,
                "avg_waves": avg_waves,
                "fill": fill,
                "max_fill": row.get("max_fill"),
                **_counter_figures(entry, own_us),
            }
        )
    rows.sort(key=lambda item: (-item["own_us"], item["name"]))
    return {
        "file": idle_data["file"],
        "window_us": idle_data["window_us"],
        "capacity": capacity,
        "passes_trusted": idle_data["passes_trusted"],
        "passes": rows,
        "notes": notes,
    }


def memory_payload(session: CaptureSession, options: MemoryOptions | None = None) -> dict[str, Any]:
    options = options or MemoryOptions()
    idle_data = idle_payload(
        session,
        IdleOptions(helper=options.helper, build_helper=options.build_helper, isa_tool=options.isa_tool),
    )
    return memory_from_idle(idle_data)


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value * 100.0:.1f}"


def _number(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def render_memory(payload: dict[str, Any]) -> str:
    lines = [
        f"{Path(payload['file']).name}: {payload['window_us']:.2f} us submit window, {payload['capacity']} slots",
        *(f"- {note}" for note in payload["notes"]),
        "",
        f"{'pass':<46} {'us':>7} {'fill%':>6} {'max%':>6} {'samples':>7} {'cover%':>6} {'L0':>6} {'L1':>6} "
        f"{'L2':>6} {'busy':>6} {'stall':>6} {'GB/s':>7} {'MB':>7}",
    ]
    for row in payload["passes"]:
        samples = "-" if row["samples"] is None else str(row["samples"])
        line = (
            f"{_display_pass(row['name']):<46} {row['own_us']:7.1f} {_percent(row['fill']):>6} "
            f"{_percent(row['max_fill']):>6} {samples:>7} "
            f"{_percent(row['coverage']):>6} {_percent(row['l0_hit']):>6} {_percent(row['l1_hit']):>6} "
            f"{_percent(row['l2_hit']):>6} {_percent(row['mem_busy']):>6} {_percent(row['mem_stalled']):>6} "
            f"{_number(row['vram_gb_per_s'], '.0f'):>7} {_number(row['vram_mb_estimated'], '.1f'):>7}"
        )
        if row["too_few"]:
            line += "  too few samples"
        lines.append(line)
    return "\n".join(lines)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("memory", help="SPM memory counters per pass in one table")
    parser.add_argument("rgp_file", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--helper", type=Path, default=None, help="another build of native/sqtt_hot")
    parser.add_argument("--build-helper", action="store_true", help="build native/sqtt_hot again first")
    parser.add_argument("--isa-tool", default=None, help="another llvm-objdump")


def run(args: argparse.Namespace) -> int:
    try:
        session = load_capture(args.rgp_file)
        payload = memory_payload(
            session,
            MemoryOptions(helper=args.helper, build_helper=args.build_helper, isa_tool=args.isa_tool),
        )
    except (IdleError, MemoryTableError) as error:
        print(f"rgp-analyzer memory: {error}", file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    print(render_memory(payload))
    return 0
