"""``rgp-analyzer memory``: SPM memory counters per pass in one table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("memory", help="SPM memory counters per pass in one table")
    parser.add_argument("rgp_file", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")


def run(args: argparse.Namespace) -> int:
    print("rgp-analyzer memory: not built yet", file=sys.stderr)
    return 1
