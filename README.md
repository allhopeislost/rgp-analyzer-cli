# rgp-analyzer-cli

CLI for Linux/RADV `.rgp` captures, aimed at Vulkan compute shader tuning without opening RGP GUI.
It reports capture structure, runtime signals, stitch confidence, and shader-resource facts. It does not try to prescribe optimizations.
The old v1 code is archived under [`bak/rgp_analyzer_cli_v1`](/home/taowen/projects/rgp-analyzer-cli/bak/rgp_analyzer_cli_v1). The canonical package is `rgp_analyzer_cli`.

## Current Release Scope

This repo is now centered on:

- real-workload Linux/RADV profiling
- focused shader analysis for Vulkan compute captures
- A/B compare for shader or backend changes
- report-ready metric documentation
- trace-quality reporting for RADV captures, including derived SPM counters and per-stage AMDGPU metadata

Current public-path limits are explicit in tool output and in [docs/metrics.md](/home/taowen/projects/rgp-analyzer-cli/docs/metrics.md):

- no active-lane / `exec_mask` data
- no fine-grained not-issued-reason taxonomy
- no stride / cacheline-efficiency metrics
- no exact RGP-GUI-equivalent runtime-PC stitching for Mesa graphics captures: PAL code objects now load, but this decoder has no RADV code-object marker packets or graphics PGM-register tracking, so graphics instruction PCs stay unattributed (compute dispatch entry PCs are visible)
- no per-draw or per-shader attribution of SPM samples

## What I need from this tool

When iterating on a Vulkan compute shader, I want to answer these questions quickly:

- did the capture succeed?
- which code objects and pipelines are in the trace?
- can `.rgp` correlate `Code Object -> PSO -> Loader Event` cleanly?
- what does runtime SQTT say about instruction mix?
- what do the embedded code objects say about `VGPR / SGPR / LDS / scratch`?
- can the top hotspot be mapped back to a shader symbol or at least to likely code objects?

This repo is built around that loop.

## Fast path

Install:

```bash
cd ~/projects/rgp-analyzer-cli
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Smoke check:

```bash
bash ./scripts/release-check.sh
```

Extended scenario check:

```bash
bash ./examples/minimal-vulkan-compute-rgp/src/validate-scenarios.sh --analyze-only --skip-decode
```

Typical capture on Linux + RADV:

```bash
MESA_VK_TRACE=rgp MESA_VK_TRACE_PER_SUBMIT=1 ./your_app
capture="$(ls -1t /tmp/*.rgp | head -n 1)"
```

Minimal analysis loop:

```bash
rgp-analyzer stitch-report "$capture"
rgp-analyzer decode-sqtt "$capture" --build-helper
rgp-analyzer resource-summary "$capture"
rgp-analyzer dispatch-isa-map "$capture"
rgp-analyzer shader-triage "$capture" --build-helper
```

Heavy commands (`decode-sqtt`, `dispatch-isa-map`, `shader-triage`) now cache JSON results under `.cache/rgp-analyzer-cli`. Use `--no-cache` when you explicitly want a cold rerun.

## Commands That Matter

- `stitch-report`
  Shows the authoritative `.rgp` stitch model:
  `Code Object -> internal_pipeline_hash -> PSO -> Loader Event`.
  Use this before trusting hotspot mapping.

- `decode-sqtt`
  Runs the ROCm helper on SQTT streams and emits runtime instruction-category summaries plus stitched hotspot hints.

- `resource-summary`
  Extracts AMDGPU metadata note values from embedded code objects:
  `vgpr_count`, `sgpr_count`, `lds_size`, `scratch_memory_size`, `wavefront_size`.

- `shader-triage`
  Highest-level signal summary. Combines runtime SQTT, ISA summary, resource metadata, and stitch facts into a compact report.
  It now also reports `trace_quality.runtime_evidence_level`, so sparse real-model captures can be identified quickly.

- `shader-focus`
  Shader-tuning view for the hottest code object in a capture. It compresses the current capture to:
  `VGPR / SGPR / LDS / scratch`, runtime stall and occupancy, top hotspot cost, top dispatch-ISA PCs, and runtime metrics such as
  `global_memory_duration_share`, `lds_stall_per_inst`, `sync_wait_share`, and `immed_stall_per_inst`.
  It also supports `--source-file`, plus `instruction_ranking` and `memory_access_hints` sections to make shader work more source-facing.
  Use `--source-excerpt` only when you want expanded code snippets; default output stays short.
  The runtime summary is still capture-global; the most shader-specific evidence is the focused hotspot bucket plus `top_pcs`.

- `compare-shader-focus`
  A/B compare for shader work. It keeps the compare centered on the focused code object and quantifies:
  occupancy, `sync_wait_cycles`, `immed_stall_per_inst`, `lds_stall_per_inst`, average stall, and hotspot cost per hit.
  It also emits `instruction_ranking_delta`, so the hottest ISA buckets can be compared directly between two captures.
  Use `--source-excerpt` to expand source snippets only when needed.

- `metrics-doc`
  Emits the current metric reference as either a report-friendly plain-text chapter or Markdown.
  Use this when you want a stable explanation section for a tuning report.
  The same content is also checked into [docs/metrics.md](/home/taowen/projects/rgp-analyzer-cli/docs/metrics.md).

- `trace-quality`
  The capture-level evidence report. It lists chunk IDs/versions/sizes, ASIC identity and the active SE/CU mask,
  submit classification (main frame vs startup/upload), SQTT stream coverage, optional native decode quality,
  raw vs derived SPM presence with units and scope, marker/barrier availability, and per-stage code-object resources.
  Use `--decode` to include native SQTT instruction/wave-state metrics. Use `--json` for a machine-readable report.
  This is the command to run before trusting a hotspot ranking.

- `dispatch-isa-map`
  Uses the `.rgp` stitch model plus vendored raw SQTT decode to recover dispatch-segment ISA evidence without relying on an external `tinygrad` checkout.

## Trace quality and SPM

RADV writes `DERIVED_SPM_DB` for gfx10 and newer (`ac_use_derived_spm_trace` in
Mesa), so a NAVI31 capture normally has derived SPM counters and no raw
`SPM_DB`. The parser handles both layouts:

- `DERIVED_SPM_DB` (type 128): Mesa-computed counter/component values as
  `double` arrays, with names, descriptions, units and group membership.
- `SPM_DB` (type 8, major 2): raw 16-bit hardware event counts with
  block/instance/event ids. Raw values are reported as raw counts; the format
  does not repeat the muxsel configuration, so no percentage is invented.

Every offset, length and record size is bounds-checked. A malformed chunk is
reported as `truncated` or `invalid` with an issue list; it never becomes a
silent zero.

Scope rules enforced by the report:

- SPM counters are **GPU-global** interval aggregates. They are not
  per-draw, per-pipeline or per-shader measurements, and the SPM window can
  include other overlapping queue work.
- A counter that is present but identically zero is reported with
  `all_zero: true` and `collection_status: unknown`; it is classified as
  `ambiguous_zero`, not as a measured zero and not automatically as a missing
  source. `not_applicable` requires independent verified feature/instruction/
  workload evidence; zero ray-tracing stages in metadata is not enough because
  Vulkan `rayQuery` can be used inside fragment/compute shaders.
- Means are arithmetic sample means over decoded samples, not wall-time-weighted
  rates. `trimmed_mean` excludes leading zero samples by index and is not a
  proven steady state.
- Byte rates use each interval's value divided by that interval's actual
  timestamp delta when timestamps are valid; otherwise they are explicitly
  approximate or unavailable. They are not DRAM bandwidth.
- `CMDBUF_SUBMIT` GPU duration is a submit window, not a frame time.

Code-object metadata is read directly from the `NT_AMDGPU_METADATA` MessagePack
note. This keeps every hardware stage of a graphics pipeline:

```
code_object[9] entry_point=_amdgpu_gs_main
  stage=gs api=vertex entry=_amdgpu_gs_main vgpr=12 sgpr=108 lds=0 scratch=0
  stage=ps api=pixel  entry=_amdgpu_ps_main vgpr=60 sgpr=108 lds=0 scratch=0
```

The old `readelf -n` text path is kept as a fallback, but it only exposed the
pipeline-level entry point and silently lost the pixel stage.

## PS-stage ISA export

`scripts/export_ps_stage_isa.py` exports every PS stage from an existing `.rgp`
(not just one code object):

```bash
PYTHONPATH=src .venv/bin/python scripts/export_ps_stage_isa.py \
    capture.rgp outdir
```

The JSON contains the stage entry symbol, symbol bounds, exact machine-code
bytes (hex + SHA-256), `api_shader_hash`, `pipeline_hash`, static resources,
optional `.rodata`/`.data` bytes and optional `llvm-objdump` disassembly. It
keeps duplicate machine-code hashes under different pipeline hashes as
candidates. Exact machine-code bytes are native identity; a VGPR count or a
source SPIR-V hash alone is not.

## Native SQTT decoder

The helper in `native/rocm_sqtt_decoder_helper` builds against a pinned,
project-local rocprofiler-sdk prefix under `.cache/deps/`. See
[`docs/native-decoder-deps.md`](docs/native-decoder-deps.md) for exact URLs,
full SHA-256 values, the decoder commit, system runtime prerequisites and the
local rebuild recipe. No system package is installed or modified.

```bash
bash native/rocm_sqtt_decoder_helper/build.sh
.venv/bin/rgp-analyzer decode-sqtt <capture.rgp>
```

The ROCm decoder still rejects Mesa's relocatable AMDGPU-PAL ELF as a
runtime-loadable code object, so runtime PCs collapse to `0x0` and per-PC
hotspots are not available. Instruction counts, category mixes, wave-state
mixes and occupancy proxies are still real per-stream metrics; they are
capture-global across all shaders.

## Tests

```bash
PYTHONPATH=src:. .venv/bin/python -m unittest discover -s tests -t . -v
```

The `-t .` is required because the tests use package-relative imports
(`tests.fixtures`); `-s tests` alone imports them as top-level modules and
fails.

The suite covers valid/truncated/invalid derived and raw SPM chunks, bad
offsets and record sizes, non-monotonic timestamps, zero-variance counters,
MessagePack metadata (including malformed notes and bounded padding), chunk
inventory/truncation, and trace-quality classification/scope rules.

## Current stitch model

Primary path:

1. read `internal_pipeline_hash` from embedded AMDGPU metadata
2. correlate to `PSO_CORRELATION`
3. correlate to `CODE_OBJECT_LOADER_EVENTS`
4. use recovered `BIND_PIPELINE` and API lifecycle markers as runtime context

Important constraint:

- ROCm's native decoder still rejects Mesa's relocatable `AMDGPU-PAL` ELF as a runtime-loadable code object.
- Because of that, hotspot stitching still relies on `.rgp` metadata and fallback logic on top of the ROCm summary.
- The raw SQTT packet decoder is vendored into this repo; there is no runtime dependency on an external `tinygrad` checkout anymore.

Current behavior:

- single-kernel captures can map the top hotspot back to `_amdgpu_cs_main+0x0`
- multi-pipeline captures fall back to dispatch-span-weighted candidate ranking per stream

## What this tool is good at

- validating `.rgp` structure
- extracting code objects, PSOs, loader events, and SQTT streams
- disassembling embedded code objects
- recovering `VGPR / SGPR / LDS / scratch`
- summarizing runtime instruction mix
- reconstructing enough runtime context to say which code objects are plausible hotspot owners

## What it still does not do

- exact RGP-GUI-equivalent runtime-PC stitching for Mesa captures
- full barrier / occupancy / stall-reason interpretation
- full SQTT packet semantics
- per-draw or per-shader attribution of SPM samples
- total-GPU instruction counts from SQTT; RADV traces a WGP/SIMD subset per SE
- per-marker GPU timestamps for barrier-to-SPM alignment
- replacing RGA for deep static resource analysis

## Example

There is a bundled end-to-end example:

```bash
cd ~/projects/rgp-analyzer-cli/examples/minimal-vulkan-compute-rgp/src
bash ./compile-shaders.sh
bash ./build.sh
bash ./capture-rgp.sh reg_pressure
bash ./capture-scenarios.sh
bash ./analyze-latest.sh
```

That example now includes:

- single-pipeline capture
- multi-pipeline capture
- multi-command-buffer capture
- barrier-heavy capture

See [examples/minimal-vulkan-compute-rgp/README.md](/home/taowen/projects/rgp-analyzer-cli/examples/minimal-vulkan-compute-rgp/README.md).

## Practical workflow

If I am tuning a compute shader, the shortest useful loop is:

1. capture `.rgp`
2. run `stitch-report`
3. run `decode-sqtt`
4. run `resource-summary`
5. run `shader-triage`
6. use `shader-focus` or `compare-shader-focus` when changing a shader or backend heuristic
7. if still ambiguous, inspect dispatch-level ISA evidence with `dispatch-isa-map`
8. if that is still not enough, open RGP or hand the ELF to RGA

For a report appendix or metrics chapter:

```bash
PYTHONPATH=src python3 -m rgp_analyzer_cli metrics-doc --format report
PYTHONPATH=src python3 -m rgp_analyzer_cli metrics-doc --format markdown
```
