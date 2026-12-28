# rgp-analyzer-cli (graphics fork)

Reads Radeon GPU Profiler `.rgp` captures of **whole rendered frames** on the command line, on Linux with the RADV
driver. No GUI, plain text or `--json`, so scripts and AI agents can use it too.

This is a fork of [taowen/rgp-analyzer-cli](https://github.com/taowen/rgp-analyzer-cli), which is aimed at compute
shaders. All of that is still here. The fork adds commands for graphics frames:

| Command | Answers |
|---|---|
| `hot` | Which instructions of which shader and pass cost the waves the most time, and what they wait for |
| `passes` | Every pass and shader by share of the wave cycles, with early exits and estimated layers |
| `idle` | Where the GPU has no or hardly any shader work, and which passes stand around it |
| `trace-quality` | What data is really in the capture, before you trust any figure |

## Quick start

You need Python 3.10 or newer, `llvm-objdump` and a C++17 compiler. AMD's closed trace decoder is **not** needed for
`hot`, `passes` and `idle`; only `decode-sqtt` and the commands built on it use it. It is not included here: see
[docs/native-decoder-deps.md](docs/native-decoder-deps.md).

```bash
git clone https://github.com/allhopeislost/rgp-analyzer-cli
cd rgp-analyzer-cli
python3 -m venv .venv
.venv/bin/pip install -e .

.venv/bin/rgp-analyzer trace-quality capture.rgp
.venv/bin/rgp-analyzer hot capture.rgp
.venv/bin/rgp-analyzer passes capture.rgp
.venv/bin/rgp-analyzer idle capture.rgp
```

Pass names come from debug labels (`vkCmdBeginDebugUtilsLabelEXT`). Without labels in your program the figures are
there, but the passes have no useful name.

## Know this first

- **Taking a capture can hang the GPU.** It happened to us once, and the PC had to be switched off. Save your work
  before you capture. Reading an existing file does not touch the GPU.
- **A capture can hold private data** of the program you captured. Look before you share one.
- **Tested on one card only:** an RX 7900 GRE (gfx1100) with Mesa RADV. `hot`, `passes` and `idle` refuse other chip
  families on purpose.
- **Wave cycles are not milliseconds.** The figures show where to look. Measure what a change is worth with the change
  made.

## Licence and changes

GPL-2.0, like the original; see [LICENSE](LICENSE). Changed from the original since November 2026; every change is in
the git history after commit `be7a9ba`. Code and formats of others: [THIRD_PARTY.md](THIRD_PARTY.md).

The rest of this file is the full reference, for the original commands and the new ones.

# Reference

CLI for Linux/RADV `.rgp` captures, aimed at Vulkan compute shader tuning without opening RGP GUI.
It reports capture structure, runtime signals, stitch confidence, and shader-resource facts. It does not try to prescribe optimizations.
The old v1 code is archived under [`bak/rgp_analyzer_cli_v1`](bak/rgp_analyzer_cli_v1). The canonical package is `rgp_analyzer_cli`.

## Current Release Scope

This repo is now centered on:

- real-workload Linux/RADV profiling
- focused shader analysis for Vulkan compute captures
- A/B compare for shader or backend changes
- report-ready metric documentation
- trace-quality reporting for RADV captures, including derived SPM counters and per-stage AMDGPU metadata

Current public-path limits are explicit in tool output and in [docs/metrics.md](docs/metrics.md):

- no active-lane / `exec_mask` data
- no fine-grained not-issued-reason taxonomy
- no stride / cacheline-efficiency metrics
- `hot` ties instructions to shaders for gfx1100 RADV captures; the other commands do not: PAL code objects now load, but this decoder has no RADV code-object marker packets or graphics PGM-register tracking, so graphics instruction PCs stay unattributed (compute dispatch entry PCs are visible)
- no per-draw or per-shader attribution of SPM samples (`idle` joins a sample to one pass only under strict share and fill conditions)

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
  The same content is also checked into [docs/metrics.md](docs/metrics.md).

- `hot`
  The dearest shaders and instructions of a gfx1100 RADV capture, with the name of the pass. See below.
- `idle`
  Places with no shader work (or at most `--low` percent of the slots filled) in a gfx1100 RADV capture, with the
  passes before and after, the last draw label, barriers and front-end events there, and SPM counters per pass when
  the capture has `DERIVED_SPM_DB`. See below.
- `passes`
  Every pass and shader of a gfx1100 RADV capture, sorted by share of the wave cycles, with early exits of
  conditional branches and estimated layers for pixel passes. See below.
- `draws`
  Draws, sizes, waves and fill per pass of a gfx1100 RADV capture. See below.
- `memory`
  Memory counters per pass of a gfx1100 RADV capture: cache hits, memory busy and stalled, estimated local video
  memory. See below.
- `summary`
  Short overview of the dearest passes of a gfx1100 RADV capture with their probable limit and draw size. See below.
- `compare-passes`
  Two gfx1100 RADV captures side by side per pass, with own time, wave cycles and SPM counters. See below.
- `trace-quality`
  The capture-level evidence report. It lists chunk IDs/versions/sizes, ASIC identity and the active SE/CU mask,
  submit classification (main frame vs startup/upload), SQTT stream coverage, optional native decode quality,
  raw vs derived SPM presence with units and scope, marker/barrier availability, and per-stage code-object resources.
  Use `--decode` to include native SQTT instruction/wave-state metrics. Use `--json` for a machine-readable report.
  This is the command to run before trusting a hotspot ranking.

- `dispatch-isa-map`
  Uses the `.rgp` stitch model plus vendored raw SQTT decode to recover dispatch-segment ISA evidence without relying on an external `tinygrad` checkout.

## Dearest instructions: `hot`

```bash
rgp-analyzer hot capture.rgp                        # the 6 dearest shaders, 6 instructions of each
rgp-analyzer hot capture.rgp --stage pixel --shaders 10 --top 3
rgp-analyzer hot capture.rgp --shader 60 --top 10   # one code object, with surroundings and its branches
rgp-analyzer hot capture.rgp --json
```

For RADV captures of gfx1100 with instruction timing. Every instruction packet of every wave on the traced SIMD is
tied to an instruction of its shader, for pixel, geometry and compute shaders, and the shader engines are added up.
It needs `llvm-objdump` and a C++ compiler (the walker in `native/sqtt_hot` is built at the first use), not the AMD
decoder.

How it works: the program registers in the stream give the entry points of the shaders. A wave belongs to the shader
whose code can leave exactly the packets the wave left, from the entry point to `s_endpgm`; the last six programs of
its stage are tried, the newest first. The name of the pass is the debug label (`vkCmdBeginDebugUtilsLabelEXT`) that
was open when a draw or dispatch was recorded with that shader. A copy or clear the driver does with a shader of its
own is named `[driver: CopyImage]` behind the label.

What the figures are, and are not:

- `cycles` is the time a wave stood before an instruction: from its packet before to this one. For a wait the line
  also names the instruction waited for.
- Cycles are added up over waves that run side by side, on one SIMD of each engine. They are **no milliseconds and no
  share of the frame**. What a change is worth has to be measured with the change made.
- `busy` is the number of vector instructions the other waves of the SIMD issued per cycle meanwhile. Near 0 the SIMD
  stood still and the wait is lost time. About 0.5 or more means the vector unit was full (near 1 for
  waves of 32 threads) and the wave queued: a
  `v_rcp_f32` with a thousand cycles at busy 0.6 is not dear itself, it is where the wave lost its turn. Making the
  shader do less helps there, removing that one instruction does not.
- `threads` counts what the wave start says; a pixel wave can hold helper pixels, so it is an upper limit for pixels.
  Geometry waves do not tell theirs.
- A line of the report that says "also fit another shader" cannot tell two variants of one shader apart; the one bound
  last gets the wave.
- `loops` are branches that jump backwards. By head address there is one loop, ending at the last branch that jumps
  back to it; a loop inside another is listed on its own. `rounds` are the hits of the loop's first instruction that
  does work (`s_delay_alu` is skipped) divided by all waves of the shader, so it is the average over the waves. Only
  loops with at least 1.5 rounds a wave are shown. `share` is the part of the shader's wave cycles inside the loop,
  and `wait_share` the part of that in `s_wait`.
- A forward `s_cbranch_execz` can skip a block when no thread is active. Its `guarded` lines give the rounds of the
  skipped block, counted the same way, and its share of the shader's wave cycles. A skipped block is shown when it
  holds at least 1 % of the shader's wave cycles and ran in fewer than 95 % of the loop's rounds; "some thread took
  part" means the block ran in that many rounds of the loop, not that every thread did.

Seen on two captures of 130 MB (December 2026): 100.00 % of 26.4 and 22.7 million packets fit, in 1.3 and 1.6 seconds.

It refuses with exit code 1 when under 95 % of the packets of any engine fit an instruction ("not to be trusted"),
and for any other chip.

The "ready" packets of the stream do not split a wait into waiting for data and waiting for a turn: none of 414,248
waits looked at had one, and 7 % of the slow `v_rcp` did. That is why `busy` is there instead.

The packet layout follows AMD's `rocprof-trace-decoder` (MIT). The idea of walking along the disassembly is also used
by [`wavewait`](https://github.com/amarbarosys/wavewait) (Apache-2.0). The walker here was written anew after a trial
of our own, whose author had read `wavewait`. The two were compared on 28 December 2026 (`wavewait` at `7e446ff`): no
code was taken over.

## Places without shader work: `idle`

```bash
rgp-analyzer idle capture.rgp                    # longest 10 places with at most 5 % of the slots filled
rgp-analyzer idle capture.rgp --low 2 --top 20   # a stricter fill threshold, more places
rgp-analyzer idle capture.rgp --json             # for a script
```

For RADV captures of gfx1100 with instruction timing. The window is the longest `CMDBUF_SUBMIT`. Every wave of every
traced shader engine is put on one timeline through the clock points in its stream; the 36-bit clock wraps are
unwrapped and its upper bits come from the submit timestamp. The report is about **no shader work**, not about an
idle GPU: a part without waves has no shader work, but whether raster or depth work ran there is not visible in the
capture.

A wave that was followed gets the label of the last draw or dispatch with its shader on or before its start. A wave
on an untraced SIMD gets the pass of its previous and next followed wave of the same kind on the same engine when
those agree; otherwise it is uncertain. Pass names are marked uncertain and the overlap figure is withheld when under
99 % of the leave-one-out checks agree or more than 5 % of wave time has no certain pass.

What the figures are, and are not:

- `no shader work` is time in the window with no wave running on any traced SIMD of any engine. All SIMDs of all
  active engines are followed for wave starts and ends; only instructions are limited to one SIMD per engine.
- `at most N % of the slots` includes time with no waves and time with at most N % of the capacity running
  (`--low` changes N, default 5). The header line names this total, and when `--low` is under 5 also the total up
  to 5 %; in that case the totals hold `low5_us` and `low5_share` as well. Capacity is the active CUs times 2
  SIMDs times the wave slots of a SIMD (2560 on a full 80-CU gfx1100).
- `average waves` is the time-weighted number of running waves over the window.
- `overlap` is at least the time with waves of two or more different certain passes at once, because waves with an
  uncertain pass name are not counted. It is not summed over passes.
- A place is a contiguous stretch at most `--low` percent full. Its `pass before` and `pass after` are the majority
  of the waves running just before it and at the first moment above the threshold after it.
- `events` are the hardware front-end event packets (`0x61`) in the part of the place without waves. The
  capture's own marker events (`0xe1`) and its trace start, stop and finish events (types 51, 52 and 55) are not
  counted. The remaining packets are state, flush and timestamp messages: they prove neither that raster or depth
  work ran nor that it did not. They are repeated in the stream of each engine, so the rate is divided by the number
  of engines and shown per engine. The longest silence is the longest gap between events or boundaries inside that
  part.
- Barriers are reported by their marker bit names. RADV sometimes records the real wait later, so an end marker with
  no flags is shown as "barrier recorded, wait type not known".
- `longest wave` is the wave with the largest overlap with the place: its pass, its stage (`pixel`, `geometry` or
  `compute`), how much of the place it covers and its duration in the window. The pass is `uncertain` when pass
  names are not trusted or the wave has no certain pass; without an overlapping wave it is `none`.
- `waits` are the event-register wait lines written from 1 us before the place until its end, taken from the same
  stream as the barriers. Per type they give the number of lines and the longest gap in the front end over the
  next four front-end writes after such a line. The types shown are compute (CS_PARTIAL_FLUSH), vertex
  (VS_PARTIAL_FLUSH), pixel (PS_PARTIAL_FLUSH), colour+depth flush (CACHE_FLUSH_AND_INV_TS_EVENT), end of pipe
  (BOTTOM_OF_PIPE_TS), depth (FLUSH_AND_INV_DB_DATA_TS) and colour (FLUSH_AND_INV_CB_DATA_TS). A wait line shows
  what the front end had to wait for, not that it is the cause of the idle stretch; when none was written the
  report says the capture does not show the cause.
- The pair listing adds up the places of each pass-before and pass-after pair: its number of places, total duration
  and the part without shader work, sorted by total duration.
- SPM counters per pass are only joined to samples where the pass has at least 90 % of the wave time in the sample
  and both neighbours, the fill is at least 5 %, and the sample is no longer than 1.5 times the median. Hit rates are
  sum of hits over sum of requests, busy and stalled are sums over Gpu Busy Cycles, and VRAM bytes are divided by
  the sample length. Under 5 samples the entry says too few. Samples wholly inside the window whose interval is
  entirely without waves must have zero L0 requests in at least 95 % of cases, with at least 3 such samples, or the
  command refuses. Busy is high in almost every pass and tells them apart poorly; no label or conclusion follows
  from it.

The capture makes a submit longer than an ordinary frame and stretches moments without shader work; these figures
are no baseline and predict no gain. Measure with the change made.

Refused (exit code 1): another chip; no submit timestamp; a stream that does not cover the window with its first and
last clock point; fewer traced active shader engines than `cu_mask` has; an engine with waves on fewer SIMDs than
active CUs times 2; over 0.1 % waves without end or ends without start; a peak above capacity; a non-monotonic
clock; or a failed zero-wave L0 control. Meaning of each figure: this section.

## Every pass and shader: `passes`

```bash
rgp-analyzer passes capture.rgp                  # one row per pass and shader, sorted by wave cycles
rgp-analyzer passes capture.rgp --json           # for a script
```

For RADV captures of gfx1100 with instruction timing. The list covers all passes and shaders that ran, not only the
dearest: one row per pass and shader, sorted by share of the wave cycles. The share is the same wave-cycle measure
as `hot`, not milliseconds.

Early exits group the waves of a shader by the outcome of every conditional branch at its **first** visit. A jump
outcome is an early exit when it is taken by at least 1 % of the shader's waves, its average remaining instructions
after the jump are at most one third of the other outcome's, and the difference is at least 10 % of the other side's
average wave length. The outcome must also skip code, not just correlate with other waves: code reachable over the
static instructions (next and jump, loops included) from the other outcome and not from this one must have carried
at least 10 % of the shader's packets. A branch whose two sides meet again after a few instructions therefore is no
exit, and neither is a jump to a register, whose control flow is unknown. A wave belongs to its first early exit in
execution order, so the exits and `ran on` exclude each other and add up to 100 %. Exits left under 1 % of the waves
after that are not shown one by one: they are added up as `other exits (each under 1%)`, so the shares still add up
to 100 %. Each exit names the jump, whether it was taken, its share of waves and cycles, and its average
instructions a wave against the other side. A taken exit says `leaves early`; a not-taken one says `takes the short
path`. Whether the skipped work is unnecessary can only be told from the source code.

For pixel passes, `layers` divides the threads of all pixel waves with a certain pass name (all SIMDs, no sampling)
by the target size from the stream: the viewport scissor TL/BR (`0xa094`/`0xa095`) or, when absent, the window
scissor BR (`0xa082`, decoded as `y << 16 | x`). A pass with one target size has a ratio; with more than one size
its sizes are shown and there is no ratio. The reference point is the median threads per pixel of passes with
exactly one pixel draw over the whole target (expected 1.00 to 1.05); it checks that the scale is right and is not
a divisor. Without a reference, or when it deviates more than 10 % from 1, layer counts are withheld and only the
ratio to the largest full-screen pass (among those reference passes) is shown. A pass with
more than one render pass begin marker reports how many renderings it has, because all targets count together, and
also shows its layers divided by the number of renderings as about that many per rendering if each has its own
target.
The figures are estimates: threads include helper pixels and small triangles raise the figure; pixels rejected
early by the depth test do not count; MSAA and sample shading cannot be seen in the stream. Geometry rows do not
show threads or layers. The share of pixel wave time with an uncertain pass name is reported.

## Comparing two captures pass by pass: `compare-passes`

```bash
rgp-analyzer compare-passes before.rgp after.rgp          # passes side by side with their change
rgp-analyzer compare-passes before.rgp after.rgp --json   # for a script
```

For RADV captures of gfx1100 with instruction timing. Each capture is read with `passes` (wave cycles and waves per
pass) and `idle` (own time, average waves and SPM counters per pass). Passes are matched by their display name. Both
captures must have the same chip and the same slot capacity, and neither may have uncertain pass names.

Per pass it shows own time, wave cycles, waves, average waves, memory stalled and an estimated VRAM total for both
captures, and the change from baseline to candidate (candidate minus baseline, and as a fraction of baseline when
baseline is not zero). The estimated VRAM total is the VRAM bytes per second of the pass times its own time. A pass
that appears in only one capture is marked `only in baseline` or `only in candidate` and sorted after the matched
passes. Matched passes are sorted by the absolute change in wave cycles.

The verdict comes from the relative change of own time **and** wave cycles:

- `heavier`: both rose by more than 10 %.
- `lighter`: both fell by more than 10 %.
- `same`: both stayed within -10 % to +10 %, including exactly 10 %.
- `mixed`: anything else, for example one figure moving more than the other.
- `unclear`: the pass name is uncertain.

What the figures are, and are not:

- The captures are **not** a baseline and may not show the same view, so a difference is not proof of a change.
- Wave cycles cover the followed SIMDs only, as in `passes`.
- Passes overlap, so the differences do not add up to frame time.
- The command does not predict what a change is worth; measure with the change made.

Refused (exit code 1): an error from `passes` or `idle`, or uncertain pass names, in either capture (the message names
the capture); different chips; different slot capacities.

## Draws per pass: `draws`

```bash
rgp-analyzer draws capture.rgp          # draws, sizes, waves and fill per pass
rgp-analyzer draws capture.rgp --json   # for a script
```

For RADV captures of gfx1100 with instruction timing. For every pass the report counts the draw commands and
dispatches issued under its debug label, adds up the indices and instances of the draws, and shows the time and
average waves of the pass and the share of the card that fill brings. The pass time and fill come from the same
wave timeline and checks as `idle`; pass names are marked uncertain and time and fill are withheld when the
leave-one-out check or the share of wave time without a certain pass fails.

The size of a draw comes from the `VGT_NUM_INDICES` register writes (`0xc24c`) between its draw event and the next
event in the stream. Draws with no recorded index count are counted in `draws`, not in `draws_with_size`, and their
size is not taken from the previous draw. A draw command that issues several sub-draws (indirect count) has one
index count for each; their sum is its size. `VGT_NUM_INSTANCES` (`0xc24d`) is a state register: the last written
value holds until it changes, and instances are unknown before it is first written. When fewer than 90 % of the
direct draws (`Draw` and `DrawIndexed`) have a recorded index count, the index figures are withheld with a note.

What the figures are, and are not:

- `indices` are indices, not triangles; vertices can be shared by an index buffer.
- `draws_small` counts sized draws with at most 300 indices (300 counts, 301 does not).
- `fill` is the time-weighted average waves of the pass over its own time divided by capacity. Waves of other
  passes running at the same time do not count.
- `max_fill` (shown as `of at most`) is the highest fill the registers allow per SIMD, from the followed waves;
  other limits are not counted. Two thirds of it separates `too little work` from the rest in `summary`.
- The stream holds no time per draw, so the report has no time or cost per draw and no frame share.
- Dispatches are counted, not sized: their thread groups are not part of this report.

## Memory counters per pass: `memory`

```bash
rgp-analyzer memory capture.rgp           # one table row per pass, sorted by own time
rgp-analyzer memory capture.rgp --json    # for a script
```

For RADV captures of gfx1100 with instruction timing and SPM counters. It runs `idle` and puts the pass time,
average waves and SPM counters per pass in one table. The columns are: pass name, own time in us, fill percent
(average waves over the slot capacity), max percent, samples, coverage percent of the pass time, L0/L1/L2 cache
hit rates, memory unit busy and stalled, estimated local video memory in GB/s, and the estimated MB moved over the
pass time.
`-` means not known. A pass with under 5 samples still shows its sample count and coverage, says `too few samples`
and has `-` in every counter column.

What the figures are, and are not:

- Cache hit rates are sums of hits over sums of requests; busy and stalled are sums over Gpu Busy Cycles. They are
  not averages of percentages.
- Stalled is the worst texture unit, not an average: a low value rules memory out, a high value proves nothing.
- Busy is high in almost every pass and tells them apart poorly; no label follows from it.
- max% is the highest fill the registers allow per SIMD, from the followed waves; other limits are not counted.
- GB/s is local video memory bytes per second over the sample length. MB is that rate times the pass own time and
  is an estimate. Samples cover only part of each pass and passes overlap, so the MB column is not frame traffic.
- The capture makes the submit longer than an ordinary frame; these figures are no baseline.

Refused (exit code 1): an error from `idle`; no SPM counters in the capture (or the counters are unavailable); or
uncertain pass names.

## Short overview: `summary`

```bash
rgp-analyzer summary capture.rgp              # the 6 dearest passes with their probable limit
rgp-analyzer summary capture.rgp --top 10     # more passes
rgp-analyzer summary capture.rgp --json       # for a script
```

For the same captures as `idle` and `memory`. It shows the `--top` (default 6) passes with the largest own time:
own time in us, fill percent, max percent, memory stalled percent, a probable limit, the number of draws and the
median number of indices per draw when `draws` can answer. The probable limit is always an estimate and is chosen
in this order:

- `too little work` when fill and max fill are known and fill is below two thirds of the maximum;
- `registers` when max fill is known and below 99 %;
- `memory possible` when memory stalled is known and at least 25 %;
- `compute` when memory stalled is known;
- `unknown` otherwise.

Stalled is the worst texture unit, not an average: a low value rules memory out, a high value proves nothing.
Busy is high in almost every pass and tells them apart poorly; no label follows from it. max% is the register limit
per SIMD from the followed waves; other limits are not counted.

Own time overlaps between passes and does not predict what a change is worth. Waiting on textures can look like
`compute`; `hot` shows what the instructions wait on.

Without SPM counters the command still shows the idle figures and names the reason; memory stalled and the limit
fall back accordingly. When `draws` cannot answer, the draw columns are left out and the reason is printed as
`draw figures unavailable: ...`. Refused (exit code 1): an error from `idle` or uncertain pass names.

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

- exact RGP-GUI-equivalent runtime-PC stitching for Mesa captures outside `hot` (gfx1100)
- full barrier / occupancy / stall-reason interpretation
- full SQTT packet semantics
- per-draw or per-shader attribution of SPM samples (only per pass, and only for samples dominated by that pass)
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

See [examples/minimal-vulkan-compute-rgp/README.md](examples/minimal-vulkan-compute-rgp/README.md).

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
