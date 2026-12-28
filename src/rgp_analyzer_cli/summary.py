"""``rgp-analyzer summary``: short overview: the dearest passes and what probably holds them back."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("summary", help="short overview: the dearest passes and what probably holds them back")
    parser.add_argument("rgp_file", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")


def run(args: argparse.Namespace) -> int:
    print("rgp-analyzer summary: not built yet", file=sys.stderr)
    return 1
