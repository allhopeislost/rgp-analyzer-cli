#!/usr/bin/env bash
# Builds the instruction walker of `rgp-analyzer hot`. It needs a C++17 compiler and nothing else.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUT="${BUILD_DIR}/sqtt-hot"
mkdir -p "${BUILD_DIR}"

# Written beside the target and moved over it, so that a walker in use is never half a file.
TEMPORARY="$(mktemp "${OUT}.XXXXXX")"
trap 'rm -f "${TEMPORARY}"' EXIT
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra "${SCRIPT_DIR}/main.cpp" -o "${TEMPORARY}"
chmod 755 "${TEMPORARY}"
mv -f "${TEMPORARY}" "${OUT}"

echo "${OUT}"
