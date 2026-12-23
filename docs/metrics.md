# RGP Analyzer Metrics Reference

This document is the report-friendly reference for the metrics emitted by `shader-focus`, `compare-shader-focus`, and related reports.

The same content can be emitted from the CLI:

```bash
cd ~/projects/rgp-analyzer-cli
PYTHONPATH=src python3 -m rgp_analyzer_cli metrics-doc --format markdown
PYTHONPATH=src python3 -m rgp_analyzer_cli metrics-doc --format report
```

## Capture Scope

### `trace_quality.level`

- `kind`: enum
- `source`: RGP container + thread-trace decode + dispatch/ISA mapping
- `units`: level
- `values`: resource_only, dispatch_isa
- `meaning`: Overall evidence depth available in the capture.

### `profiling_constraints.submit_dilution_suspected`

- `kind`: bool
- `source`: thread-trace diagnostics
- `units`: boolean
- `meaning`: Whether SQTT exists but dispatch/instruction evidence is too diluted to support shader tuning.

### `capture_capabilities.*`

- `kind`: bool-set
- `source`: tool capability model
- `units`: boolean
- `meaning`: Which metric families are actually available on the current capture path.

## Static Resource Metrics

### `vgpr_count`

- `kind`: static
- `source`: embedded code object metadata
- `units`: registers per wave
- `meaning`: Vector general-purpose registers declared by the focused shader.

### `sgpr_count`

- `kind`: static
- `source`: embedded code object metadata
- `units`: registers per wave
- `meaning`: Scalar general-purpose registers declared by the focused shader.

### `lds_size`

- `kind`: static
- `source`: embedded code object metadata
- `units`: bytes
- `meaning`: Static LDS allocation for the focused shader.

### `scratch_memory_size`

- `kind`: static
- `source`: embedded code object metadata
- `units`: bytes
- `meaning`: Static scratch allocation for the focused shader.

### `wavefront_size`

- `kind`: static
- `source`: embedded code object metadata
- `units`: lanes
- `meaning`: Wavefront width declared by the focused shader.

## Runtime Totals

### `instructions`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: decoded instruction samples
- `meaning`: Total decoded dynamic instruction count in the capture-global runtime profile.

### `avg_stall_per_inst`

- `kind`: derived
- `source`: ROCm thread-trace decoder
- `units`: stall cycles per decoded instruction
- `meaning`: Average accumulated stall cycles per decoded instruction sample.

### `stall_share_of_duration`

- `kind`: derived
- `source`: ROCm thread-trace decoder
- `units`: ratio
- `meaning`: Fraction of total runtime duration accumulated as stall.

### `stalled_instruction_share`

- `kind`: derived
- `source`: ROCm thread-trace decoder
- `units`: ratio
- `meaning`: Fraction of decoded instruction samples marked stalled.

### `avg_wave_lifetime`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: cycles
- `meaning`: Average accumulated lifetime per traced wave in the current runtime window.

### `max_wave_lifetime`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: cycles
- `meaning`: Maximum accumulated lifetime among traced waves.

## Occupancy Metrics

### `occupancy_average_active / runtime_average_active`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: active-wave proxy
- `meaning`: Capture-window average active wave proxy. Use for A/B comparison, not as literal waves-per-CU.

### `occupancy_max_active / runtime_max_active`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: active-wave proxy
- `meaning`: Maximum active wave proxy observed in the traced window.

## Instruction Category Metrics

### `VALU / SALU / VMEM / SMEM / LDS / IMMED counts`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: decoded instruction samples
- `meaning`: Dynamic instruction counts by category.

### `<category>.duration_total`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: accumulated cycles
- `meaning`: Accumulated runtime duration attributed to this category across traced waves.

### `<category>.stall_total`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: accumulated stall cycles
- `meaning`: Accumulated stall cycles attributed to this category across traced waves.

### `stall_over_duration`

- `kind`: derived
- `source`: ROCm thread-trace decoder
- `units`: ratio
- `meaning`: Category stall_total divided by duration_total.

## Wave-State Metrics

### `EXEC share`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: ratio
- `meaning`: Fraction of wave-state duration spent actively executing instructions.

### `WAIT share`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: ratio
- `meaning`: Fraction of wave-state duration spent waiting on sync-style instructions such as waitcnt/barrier.

### `IDLE share`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: ratio
- `meaning`: Fraction of wave-state duration where the wave is resident but not doing useful work.

### `STALL share`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: ratio
- `meaning`: Fraction of wave-state duration blocked by resource/dependency hazards outside explicit wait instructions.

## Runtime Proxy Metrics

### `sync_wait_share`

- `kind`: derived
- `source`: WAIT wave-state duration
- `units`: ratio
- `meaning`: Share of capture runtime accumulated in WAIT state.

### `sync_wait_cycles / sync_wait_cycles_per_inst`

- `kind`: derived
- `source`: WAIT wave-state duration
- `units`: cycles / cycles per instruction
- `meaning`: Absolute and normalized WAIT-state cost.

### `immed_duration_share / immed_stall_share / immed_stall_per_inst`

- `kind`: derived
- `source`: IMMED instruction category
- `units`: ratio / cycles per instruction
- `meaning`: Proxy for sync-style scalar instructions such as waitcnt/barrier dominating runtime.

### `global_memory_duration_share / global_memory_stall_share`

- `kind`: derived
- `source`: VMEM + SMEM categories
- `units`: ratio
- `meaning`: Capture-global proxy for global/scalar memory contribution.

### `lds_duration_share / lds_stall_share / lds_stall_per_inst`

- `kind`: derived
- `source`: LDS category
- `units`: ratio / cycles per instruction
- `meaning`: Proxy for LDS pressure, barrier interaction, or LDS dependency cost.

## Hotspot Metrics

### `runtime_top_hotspot.address`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: PC address
- `meaning`: Top aggregated runtime hotspot bucket. `0x0` commonly means kernel-entry bucket, not necessarily a single slow instruction.

### `duration / stall / hitcount`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: cycles / count
- `meaning`: Accumulated cost and sample count for a hotspot bucket.

### `avg_duration_per_hit / avg_stall_per_hit`

- `kind`: derived
- `source`: ROCm thread-trace decoder
- `units`: cycles per hotspot hit
- `meaning`: Normalized hotspot cost useful for A/B comparisons.

### `dispatch_share / dispatch_isa_share`

- `kind`: derived
- `source`: stitch model + dispatch ISA mapping
- `units`: ratio
- `meaning`: How much of the focused hotspot aligns with the focused dispatch assignment and dispatch-ISA evidence.

## Event and Barrier Context

### `dispatch_spans / dispatch_assignments`

- `kind`: stitch
- `source`: RGP markers + stitch model
- `units`: count
- `meaning`: Recovered dispatch spans and assignment count in the capture.

### `bind_markers / cb_spans`

- `kind`: stitch
- `source`: RGP markers + stitch model
- `units`: count
- `meaning`: Recovered bind-pipeline markers and command-buffer spans.

### `barrier_markers / barrier_spans / unmatched_barrier_begins`

- `kind`: stitch
- `source`: RGP markers + stitch model
- `units`: count
- `meaning`: Recovered barrier structure and unmatched begin markers.

### `dispatches_per_cb / barriers_per_dispatch`

- `kind`: derived
- `source`: stitch model
- `units`: ratio
- `meaning`: Capture-structure density proxies for submit and synchronization organization.

## Instruction and Source Correlation

### `top_pcs / instruction_ranking`

- `kind`: stitch + static ISA
- `source`: dispatch ISA mapping + disassembly
- `units`: ranked PC list
- `meaning`: Most relevant PCs for the focused shader, with static ISA text.

### `instruction_ranking_delta`

- `kind`: compare
- `source`: hotspot score + dispatch ISA mapping
- `units`: delta
- `meaning`: A/B change in instruction score, hotspot duration, and hotspot stall for the same PC bucket.

### `source_hints / source_delta_hints`

- `kind`: source correlation
- `source`: heuristic keyword match against provided shader source
- `units`: line numbers
- `meaning`: Source lines most likely related to the current runtime bottleneck or delta.

## SPM Metrics

### `spm.status`

- `kind`: enum
- `source`: `.rgp` chunk table (`SPM_DB`, `DERIVED_SPM_DB`)
- `units`: level
- `values`: missing, raw_present, derived_present
- `meaning`: Which SPM representation the capture actually contains. RADV writes derived SPM for gfx10+.

### `spm.scope`

- `kind`: scope
- `source`: RGP SPM chunk + Mesa derived-trace semantics
- `units`: scope label
- `values`: gpu_global
- `meaning`: SPM samples are GPU-global. They do not identify a draw, pipeline or shader.

### `spm.sampling_interval_sclk`

- `kind`: static
- `source`: SPM chunk header
- `units`: shader clock cycles
- `meaning`: Programmed SPM sample interval. The measured timestamp delta is reported separately.

### `spm.timestamps.*`

- `kind`: dynamic
- `source`: SPM chunk timestamp table
- `units`: GPU timestamp ticks (frequency from `ASIC_INFO.gpu_timestamp_frequency`)
- `meaning`: Sample window, monotonicity and median sample spacing. Used to derive bytes/second.

### `spm.counters[].stats.mean / min / max / trimmed_mean`

- `kind`: derived
- `source`: Mesa `DERIVED_SPM_DB` values
- `units`: counter unit (`percent`, `cycles`, `bytes`, `items`)
- `meaning`: Arithmetic sample mean over decoded samples (`mean_kind=arithmetic_sample_mean`). `trimmed_mean` excludes leading zero samples by index and is not a proven steady state.

### `spm.counters[].has_finite_samples / all_zero / constant`

- `kind`: quality
- `source`: SPM value series
- `units`: boolean
- `meaning`: Separate sample-presence, all-zero and constant-value facts. A zero sample is a valid sample value; the format carries no collected flag.

### `spm.counters[].collection_status`

- `kind`: quality
- `source`: SPM value series
- `units`: enum
- `values`: unknown
- `meaning`: Whether the format proves the counter was collected. The derived SPM format does not carry a collected flag.

### `spm.unusable_counters[].category`

- `kind`: quality
- `source`: SPM values + static stage metadata
- `units`: enum
- `values`: ambiguous_zero, not_applicable, no_finite_samples
- `meaning`: Why a counter cannot be used as evidence. `ambiguous_zero` means all-zero without a collected flag; it is not proof of a zero measurement or a missing source. `not_applicable` requires independent verified feature/instruction/workload evidence. Zero ray-tracing stages in code-object metadata is not sufficient, because Vulkan `rayQuery` can be used inside fragment/compute shaders.

### `spm.counters[].rate_mean / rate_total / rate_method / rate_validity`

- `kind`: derived
- `source`: counter values + per-interval timestamp deltas
- `units`: bytes/second or cycles/second
- `meaning`: Per-interval value divided by actual elapsed time when timestamps are valid; otherwise explicitly approximate or unavailable. Includes cache effects as defined by the counter; not DRAM bandwidth.

### `spm.timestamps.valid_for_rates`

- `kind`: quality
- `source`: SPM timestamp table
- `units`: boolean
- `meaning`: False for non-monotonic, duplicate or missing timestamps; rates and coverage are then not treated as valid time-series facts.

## Trace-Quality Metrics

### `submit.classification`

- `kind`: heuristic
- `source`: queue events + code-object/SQTT sizes + PRESENT frame match
- `units`: enum
- `values`: main_frame_candidate, driver_indexed_frame_candidate, gpu_work_candidate, startup_or_upload_candidate
- `meaning`: Capture-shape candidate classification. It is not a driver frame marker. `driver_indexed_frame_candidate` requires a PRESENT event whose frame index matches the submit.

### `sqtt.traced_shader_engines / missing_active_shader_engines`

- `kind`: dynamic
- `source`: `SQTT_DESC` streams + `ASIC_INFO.cu_mask`
- `units`: shader-engine indices
- `meaning`: Which active shader engines have a trace stream. Missing active SEs are a coverage gap. Engine coverage does not imply CU/WGP coverage.

### `sqtt.cu_wgp_coverage`

- `kind`: coverage
- `source`: `SQTT_DESC.compute_unit_index` + Mesa `ac_sqtt.c` trace mask
- `units`: coverage label
- `meaning`: Mesa programs `WGP_SEL(active_cu/2)` and `SIMD_SEL(0)`, so each SE stream traces a WGP/SIMD subset, not all CUs or WGPs.

### `sqtt.native_decode.pc_stitching.status`

- `kind`: quality
- `source`: code-object load results + `pc_coverage` resolved `.text` ranges
- `units`: enum
- `values`: unavailable, partial, unvalidated, validated, unknown
- `meaning`: Explicit evidence-based PC-stitching status. `validated` requires at least one observed instruction record to resolve to a registered code object's executable `.text` range; a nonzero raw address with `code_object_id == 0` is not validation. It is never inferred from zero load failures alone. `pc_coverage` also reports observed-hotspot coverage separately from full-stream representation because `--hotspot-limit` truncates the hotspot list.

### `sqtt.native_decode.category_mix / wave_state_mix`

- `kind`: dynamic
- `source`: ROCm thread-trace decoder
- `units`: ratio
- `meaning`: Instruction-category and wave-state shares over decoded records from the traced WGP/SIMD subset. Not wall-time fractions, not total GPU instructions, not per draw or per shader.

### `code_objects.per_stage_resources`

- `kind`: static
- `source`: `NT_AMDGPU_METADATA` MessagePack note
- `units`: registers / bytes / lanes
- `meaning`: Per hardware stage VGPR, SGPR, LDS, scratch and wavefront size. Static facts, not runtime occupancy.

### `markers.timestamps_available`

- `kind`: capability
- `source`: SQTT marker scanner
- `units`: boolean
- `meaning`: False means markers are decoded in packet order only; exact barrier-to-SPM sample attribution is not available.

## Current Public-Path Limits

### `active_lane_count`

- `kind`: missing
- `source`: not available on current RGP thread-trace path
- `units`: boolean capability
- `meaning`: Per-instruction active lane / exec mask is not present in the current RADV + RGP thread-trace path.

### `not_issued_reason`

- `kind`: missing
- `source`: not available on current RGP thread-trace path
- `units`: boolean capability
- `meaning`: Fine-grained not-issued reasons are not present in the current RADV + RGP thread-trace path.

### `memory_stride / cacheline_efficiency`

- `kind`: missing
- `source`: not available on current RGP thread-trace path
- `units`: boolean capability
- `meaning`: Stride, cacheline efficiency, and unaligned-transfer style metrics are not present in the current RADV + RGP thread-trace path.
