"""``rgp-analyzer lines``: instruction to shader source line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("lines", help="instruction to shader source line")
    parser.add_argument("rgp_file", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")


def run(args: argparse.Namespace) -> int:
    print("rgp-analyzer lines: not built yet", file=sys.stderr)
    return 1
