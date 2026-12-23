# Native SQTT decoder dependencies

This document records the pinned, user-local dependencies used to build
`native/rocm_sqtt_decoder_helper`. Nothing here is installed system-wide, and
no binary is committed to the repository. The actual files live under
`.cache/deps/`, which is gitignored.

## Pinned artifacts

| Artifact | Version / revision | SHA-256 | License | Local path |
|---|---|---|---|---|
| `rocprofiler-sdk_1.1.0-43~24.04_amd64.deb` | 1.1.0-43~24.04 | `b8ffb6a27455f6900268882a0caf680406af1023c1af1f18e6e399c14ec16db9` | MIT | `.cache/deps/sdk/opt/rocm-7.2.0` |
| `hsa-amd-aqlprofile_1.0.0.70200-43~24.04_amd64.deb` | 1.0.0.70200-43~24.04 | `ebc34ebabebbcb1c378dee3d5d063af12a82a131ffd2ffc336d0924b427cd0c9` | MIT | `.cache/deps/sdk/opt/rocm-7.2.0/lib` |
| `librocprof-trace-decoder.so` | `amd-mainline` commit `7e58204a955e5787b9b38087f3ad502f07ff78ef` (2026-04-10) | `3f58eeb657b3bf7fd12e0e9ef512c73d95780fe5c2ce89101ca1ace97410c053` | **AMD Software EULA (proprietary, not MIT)** — see below | `.cache/deps/decoder` |
| `hsakmt/`, `hsa/`, `hip/` headers | system ROCm 7.2 headers | n/a | MIT | `.cache/deps/include` |

Exact download URLs:

```text
https://repo.radeon.com/rocm/apt/7.2/pool/main/r/rocprofiler-sdk/rocprofiler-sdk_1.1.0-43~24.04_amd64.deb
https://repo.radeon.com/rocm/apt/7.2/pool/main/h/hsa-amd-aqlprofile/hsa-amd-aqlprofile_1.0.0.70200-43~24.04_amd64.deb
https://raw.githubusercontent.com/ROCm/rocprof-trace-decoder/7e58204a955e5787b9b38087f3ad502f07ff78ef/releases/linux_glibc_2_28_x86_64/librocprof-trace-decoder.so
```

The decoder library is normally served from the `amd-mainline` branch. The
commit above is the revision that was verified; use the commit-pinned URL
instead of the mutable branch URL when reproducing.

## System runtime prerequisites

These are pre-existing system components and are **not** installed or modified
by this project:

- glibc >= 2.28 (x86-64)
- a C++17 compiler (`g++`)
- `libelf.so.1`
- `libdrm.so.2`, `libdrm_amdgpu.so.1`
- `libhsa-runtime64.so.1`
- `librocprofiler-register.so.0`

On the verified machine the last two resolve from `/opt/rocm/lib` through the
system loader. If `/opt/rocm` is absent on another machine, those libraries
must be provided locally before the helper can run. That is a separate
scope decision; this project does not download or install a ROCm runtime.

## Rebuild recipe

```bash
cd /path/to/rgp-analyzer-cli
mkdir -p .cache/deps/decoder .cache/deps/sdk

# 1. SDK and aqlprofile packages (extract only; no install)
curl -L -o .cache/deps/rocprofiler-sdk.deb \
  https://repo.radeon.com/rocm/apt/7.2/pool/main/r/rocprofiler-sdk/rocprofiler-sdk_1.1.0-43~24.04_amd64.deb
curl -L -o .cache/deps/hsa-amd-aqlprofile.deb \
  https://repo.radeon.com/rocm/apt/7.2/pool/main/h/hsa-amd-aqlprofile/hsa-amd-aqlprofile_1.0.0.70200-43~24.04_amd64.deb
sha256sum .cache/deps/rocprofiler-sdk.deb .cache/deps/hsa-amd-aqlprofile.deb
# compare with the table above

mkdir -p .cache/deps/sdk && cd .cache/deps/sdk
ar x ../rocprofiler-sdk.deb && tar xf data.tar.gz
cd ../ && mkdir -p aql && cd aql
ar x ../hsa-amd-aqlprofile.deb && tar xf data.tar.gz
cp -a opt/rocm-7.2.0/lib/libhsa-amd-aqlprofile64.so* \
  ../sdk/opt/rocm-7.2.0/lib/

# 2. Decoder library at the pinned commit
cd /path/to/rgp-analyzer-cli
curl -L -o .cache/deps/decoder/librocprof-trace-decoder.so \
  https://raw.githubusercontent.com/ROCm/rocprof-trace-decoder/7e58204a955e5787b9b38087f3ad502f07ff78ef/releases/linux_glibc_2_28_x86_64/librocprof-trace-decoder.so
sha256sum .cache/deps/decoder/librocprof-trace-decoder.so
# compare with the table above

# 3. Header-only dependencies pulled in by rocprofiler-sdk/agent.h
mkdir -p .cache/deps/include/hsakmt .cache/deps/include/hsa .cache/deps/include/hip
cp /opt/rocm/include/hsakmt/*.h .cache/deps/include/hsakmt/
cp /opt/rocm/include/hsa/*.h .cache/deps/include/hsa/
cp -r /opt/rocm/include/hip/* .cache/deps/include/hip/

# 4. Build
bash native/rocm_sqtt_decoder_helper/build.sh
```

`build.sh` auto-detects `.cache/deps/sdk/opt/rocm-7.2.0` and
`.cache/deps/include`, so no `ROCM_ROOT` or `LD_LIBRARY_PATH` is required. It
falls back to `/opt/rocm` when the project cache is absent.

## Runtime resolution

`rgp_analyzer_cli.native_decode.default_decoder_lib_dir()` checks, in order:

1. `RGP_ANALYZER_DECODER_LIB_DIR`
2. `.cache/deps/decoder`
3. the historical `/home/taowen/...` path
4. `/opt/rocm/lib`

`decode-sqtt` and `trace-quality --decode` use the same resolution.

## Tests

Run from the repository root:

```bash
PYTHONPATH=src:. .venv/bin/python -m unittest discover -s tests -t . -v
```

The `-t .` is required because the tests use package-relative imports
(`tests.fixtures`). With only `-s tests`, discovery imports the test modules as
top-level modules and the relative imports fail.

## Licensing

- rocprofiler-sdk: MIT.
- rocprof-trace-decoder **source and headers**: MIT.
- rocprof-trace-decoder **prebuilt binary** (`librocprof-trace-decoder.so`):
  **AMD Software End User License Agreement**, not MIT. The upstream README states
  this explicitly ("Headers are provided under the MIT license. The .so and .dylib
  binaries use a custom LICENSE"), and the prebuilt release at the pinned commit
  ships that EULA at
  `https://raw.githubusercontent.com/ROCm/rocprof-trace-decoder/7e58204a955e5787b9b38087f3ad502f07ff78ef/LICENSE`.
  The EULA grants a limited, revocable, non-transferable license to use the binary
  and restricts distributing/publishing/sublicensing it. Consequence for this
  project: the binary is fetched into `.cache/deps/` for local use only and is
  **not** committed, bundled or redistributed. Anyone re-hosting it needs their own
  legal basis.
- hsakmt/HSA/HIP headers: MIT.
- Mesa format definitions used to write the parser (`ac_rgp.c`, `ac_spm.c`,
  `ac_spm.h`): MIT.

No license files are copied into the repository; the upstream packages retain
their own licenses in the cache.
