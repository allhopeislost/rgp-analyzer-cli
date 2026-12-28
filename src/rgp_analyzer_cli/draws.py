"""``rgp-analyzer draws``: draws per pass: how many, how large, how full the card is."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import CaptureSession


class DrawsError(RuntimeError):
    """The capture cannot be answered from; the text says why."""


@dataclass(frozen=True)
class DrawsOptions:
    helper: Path | None = None
    build_helper: bool = False
    isa_tool: str | None = None


def draws_payload(session: CaptureSession, options: DrawsOptions) -> dict[str, Any]:
    raise DrawsError("draws is not built yet")


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("draws", help="draws per pass: how many, how large, how full the card is")
    parser.add_argument("rgp_file", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")


def run(args: argparse.Namespace) -> int:
    print("rgp-analyzer draws: not built yet", file=sys.stderr)
    return 1
