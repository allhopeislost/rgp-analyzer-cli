"""``rgp-analyzer compare-passes``: compare two captures pass by pass."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("compare-passes", help="compare two captures pass by pass")
    parser.add_argument("baseline_rgp", type=Path)
    parser.add_argument("candidate_rgp", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")


def run(args: argparse.Namespace) -> int:
    print("rgp-analyzer compare-passes: not built yet", file=sys.stderr)
    return 1
