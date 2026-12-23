#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
mkdir -p "${BUILD_DIR}"

CXX="${CXX:-g++}"

# Prefer the project-local, pinned dependency prefix so the helper builds
# without a system ROCm install. Fall back to /opt/rocm for machines that have
# rocprofiler-sdk installed system-wide.
LOCAL_ROCM_ROOT="${REPO_ROOT}/.cache/deps/sdk/opt/rocm-7.2.0"
if [[ -z "${ROCM_ROOT:-}" ]]; then
  if [[ -d "${LOCAL_ROCM_ROOT}/include/rocprofiler-sdk" ]]; then
    ROCM_ROOT="${LOCAL_ROCM_ROOT}"
  else
    ROCM_ROOT="/opt/rocm"
  fi
fi

INCLUDE_DIR="${ROCM_ROOT}/include"
LIB_DIR="${ROCM_ROOT}/lib"
OUT="${BUILD_DIR}/rocm-sqtt-decoder-helper"

EXTRA_INCLUDES=()
# rocprofiler-sdk's agent.h pulls in <hsakmt/hsakmttypes.h>. The project cache
# keeps a copy of those MIT-licensed headers so no libhsakmt-dev install is
# required.
if [[ -d "${REPO_ROOT}/.cache/deps/include/hsakmt" ]]; then
  EXTRA_INCLUDES+=("-I${REPO_ROOT}/.cache/deps/include")
fi

if [[ ! -f "${INCLUDE_DIR}/rocprofiler-sdk/experimental/thread_trace.h" ]]; then
  echo "rocprofiler-sdk headers not found under ${INCLUDE_DIR}" >&2
  echo "Set ROCM_ROOT, or populate .cache/deps/sdk (see docs/native-decoder-deps.md)." >&2
  exit 2
fi

"${CXX}" \
  -std=c++17 \
  -O2 \
  -Wall \
  -Wextra \
  -D__HIP_PLATFORM_AMD__=1 \
  -I"${INCLUDE_DIR}" \
  "${EXTRA_INCLUDES[@]}" \
  "${SCRIPT_DIR}/main.cpp" \
  -L"${LIB_DIR}" \
  -Wl,-rpath,'$ORIGIN/../../../.cache/deps/sdk/opt/rocm-7.2.0/lib' \
  -Wl,-rpath,"${LIB_DIR}" \
  -lrocprofiler-sdk \
  -ldl \
  -pthread \
  -o "${OUT}"

echo "${OUT}"
