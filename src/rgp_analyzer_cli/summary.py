"""``rgp-analyzer summary``: short overview: the dearest passes and what probably holds them back."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import draws, memory_table
from .idle import IdleError, _display_pass, idle_payload
from .models import CaptureSession, IdleOptions
from .services import load_capture

__all__ = ["SummaryOptions", "summary_payload", "probable_limit", "render_summary"]

_TOP_DEFAULT = 6
_MEMORY_STALLED = 0.25
_LOW_FILL = 0.50

_EXPLANATION = (
    "Probable limit is an estimate: memory at 25 % or more stalled, too little work below 50 % fill, otherwise "
    "compute when stalled is known. Own time overlaps between passes and does not predict what a change is "
    "worth; waiting on textures can look like compute, hot shows what waits."
)


@dataclass(frozen=True)
class SummaryOptions:
    top: int = _TOP_DEFAULT
    helper: Path | None = None
    build_helper: bool = False
    isa_tool: str | None = None


def probable_limit(mem_stalled: float | None, fill: float | None) -> str:
    """The probable limit of a pass, in the order memory, too little work, compute, unknown."""
    if mem_stalled is not None and mem_stalled >= _MEMORY_STALLED:
        return "memory"
    if fill is not None and fill < _LOW_FILL:
        return "too little work"
    if mem_stalled is not None:
        return "compute"
    return "unknown"


def summary_payload(session: CaptureSession, options: SummaryOptions | None = None) -> dict[str, Any]:
    options = options or SummaryOptions()
    idle_data = idle_payload(
        session,
        IdleOptions(helper=options.helper, build_helper=options.build_helper, isa_tool=options.isa_tool),
    )
    memory = memory_table.memory_from_idle(idle_data, allow_missing_counters=True)
    draws_note: str | None = None
    draw_rows: dict[str, dict[str, Any]] = {}
    try:
        draws_data = draws.draws_payload(
            session,
            draws.DrawsOptions(
                helper=options.helper,
                build_helper=options.build_helper,
                isa_tool=options.isa_tool,
            ),
        )
    except draws.DrawsError as error:
        draws_note = str(error)
    else:
        for row in draws_data.get("passes", []):
            draw_rows[row["name"]] = row
    spm_available = bool(idle_data["counters"].get("available"))
    spm_note = None if spm_available else (idle_data["counters"].get("note") or "SPM counters are unavailable.")
    chosen = [row for row in memory["passes"] if row["name"] != "uncertain"]
    chosen.sort(key=lambda item: (-item["own_us"], item["name"]))
    rows = []
    for row in chosen[: options.top]:
        draw_row = draw_rows.get(_display_pass(row["name"]))
        rows.append(
            {
                "name": row["name"],
                "own_us": row["own_us"],
                "fill": row["fill"],
                "mem_stalled": row["mem_stalled"],
                "probable_limit": probable_limit(row["mem_stalled"], row["fill"]),
                "draws": draw_row.get("draws") if draw_row is not None else None,
                "indices_median": draw_row.get("indices_median") if draw_row is not None else None,
            }
        )
    notes = [_EXPLANATION]
    if spm_note is not None:
        notes.append(spm_note)
    return {
        "file": memory["file"],
        "window_us": memory["window_us"],
        "capacity": memory["capacity"],
        "top": options.top,
        "spm_available": spm_available,
        "spm_note": spm_note,
        "draws_available": draws_note is None,
        "draws_note": draws_note,
        "passes": rows,
        "notes": notes,
    }


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value * 100.0:.1f}"


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        f"{Path(payload['file']).name}: {payload['window_us']:.2f} us submit window, top {payload['top']} passes "
        "by own time",
    ]
    if payload["draws_note"] is not None:
        lines.append(f"draw figures unavailable: {payload['draws_note']}")
    if not payload["spm_available"]:
        lines.append(f"memory counters: {payload['spm_note']}")
    header = f"{'pass':<46} {'us':>7} {'fill%':>6} {'stall%':>7} {'probable limit (estimate)':<27}"
    if payload["draws_available"]:
        header += f" {'draws':>6} {'median indices':>14}"
    lines.append(header)
    for row in payload["passes"]:
        draws_text = "-" if row["draws"] is None else str(row["draws"])
        indices_text = "-" if row["indices_median"] is None else f"{row['indices_median']:.1f}"
        line = (
            f"{_display_pass(row['name']):<46} {row['own_us']:7.1f} {_percent(row['fill']):>6} "
            f"{_percent(row['mem_stalled']):>7} {row['probable_limit']:<27}"
        )
        if payload["draws_available"]:
            line += f" {draws_text:>6} {indices_text:>14}"
        lines.append(line)
    lines.append("")
    lines.append(_EXPLANATION)
    return "\n".join(lines)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("summary", help="short overview: the dearest passes and what probably holds them back")
    parser.add_argument("rgp_file", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--top", type=_positive, default=_TOP_DEFAULT, help="how many passes (default 6)")
    parser.add_argument("--helper", type=Path, default=None, help="another build of native/sqtt_hot")
    parser.add_argument("--build-helper", action="store_true", help="build native/sqtt_hot again first")
    parser.add_argument("--isa-tool", default=None, help="another llvm-objdump")


def run(args: argparse.Namespace) -> int:
    try:
        session = load_capture(args.rgp_file)
        payload = summary_payload(
            session,
            SummaryOptions(
                top=args.top,
                helper=args.helper,
                build_helper=args.build_helper,
                isa_tool=args.isa_tool,
            ),
        )
    except (IdleError, memory_table.MemoryTableError) as error:
        print(f"rgp-analyzer summary: {error}", file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    print(render_summary(payload))
    return 0
