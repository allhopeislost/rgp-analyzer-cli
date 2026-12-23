from __future__ import annotations

from typing import Any


def metrics_reference_payload() -> dict[str, Any]:
    return {
        "title": "RGP Analyzer Metrics Reference",
        "sections": [
            {
                "name": "Capture Scope",
                "metrics": [
                    {
                        "name": "trace_quality.level",
                        "kind": "enum",
                        "source": "RGP container + thread-trace decode + dispatch/ISA mapping",
                        "units": "level",
                        "meaning": "Overall evidence depth available in the capture.",
                        "values": "resource_only, dispatch_isa",
                    },
                    {
                        "name": "profiling_constraints.submit_dilution_suspected",
                        "kind": "bool",
                        "source": "thread-trace diagnostics",
                        "units": "boolean",
                        "meaning": "Whether SQTT exists but dispatch/instruction evidence is too diluted to support shader tuning.",
                    },
                    {
                        "name": "capture_capabilities.*",
                        "kind": "bool-set",
                        "source": "tool capability model",
                        "units": "boolean",
                        "meaning": "Which metric families are actually available on the current capture path.",
                    },
                ],
            },
            {
                "name": "Static Resource Metrics",
                "metrics": [
                    {
                        "name": "vgpr_count",
                        "kind": "static",
                        "source": "embedded code object metadata",
                        "units": "registers per wave",
                        "meaning": "Vector general-purpose registers declared by the focused shader.",
                    },
                    {
                        "name": "sgpr_count",
                        "kind": "static",
                        "source": "embedded code object metadata",
                        "units": "registers per wave",
                        "meaning": "Scalar general-purpose registers declared by the focused shader.",
                    },
                    {
                        "name": "lds_size",
                        "kind": "static",
                        "source": "embedded code object metadata",
                        "units": "bytes",
                        "meaning": "Static LDS allocation for the focused shader.",
                    },
                    {
                        "name": "scratch_memory_size",
                        "kind": "static",
                        "source": "embedded code object metadata",
                        "units": "bytes",
                        "meaning": "Static scratch allocation for the focused shader.",
                    },
                    {
                        "name": "wavefront_size",
                        "kind": "static",
                        "source": "embedded code object metadata",
                        "units": "lanes",
                        "meaning": "Wavefront width declared by the focused shader.",
                    },
                ],
            },
            {
                "name": "Runtime Totals",
                "metrics": [
                    {
                        "name": "instructions",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "decoded instruction samples",
                        "meaning": "Total decoded dynamic instruction count in the capture-global runtime profile.",
                    },
                    {
                        "name": "avg_stall_per_inst",
                        "kind": "derived",
                        "source": "ROCm thread-trace decoder",
                        "units": "stall cycles per decoded instruction",
                        "meaning": "Average accumulated stall cycles per decoded instruction sample.",
                    },
                    {
                        "name": "stall_share_of_duration",
                        "kind": "derived",
                        "source": "ROCm thread-trace decoder",
                        "units": "ratio",
                        "meaning": "Fraction of total runtime duration accumulated as stall.",
                    },
                    {
                        "name": "stalled_instruction_share",
                        "kind": "derived",
                        "source": "ROCm thread-trace decoder",
                        "units": "ratio",
                        "meaning": "Fraction of decoded instruction samples marked stalled.",
                    },
                    {
                        "name": "avg_wave_lifetime",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "cycles",
                        "meaning": "Average accumulated lifetime per traced wave in the current runtime window.",
                    },
                    {
                        "name": "max_wave_lifetime",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "cycles",
                        "meaning": "Maximum accumulated lifetime among traced waves.",
                    },
                ],
            },
            {
                "name": "Occupancy Metrics",
                "metrics": [
                    {
                        "name": "occupancy_average_active / runtime_average_active",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "active-wave proxy",
                        "meaning": "Capture-window average active wave proxy. Use for A/B comparison, not as literal waves-per-CU.",
                    },
                    {
                        "name": "occupancy_max_active / runtime_max_active",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "active-wave proxy",
                        "meaning": "Maximum active wave proxy observed in the traced window.",
                    },
                ],
            },
            {
                "name": "Instruction Category Metrics",
                "metrics": [
                    {
                        "name": "VALU / SALU / VMEM / SMEM / LDS / IMMED counts",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "decoded instruction samples",
                        "meaning": "Dynamic instruction counts by category.",
                    },
                    {
                        "name": "<category>.duration_total",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "accumulated cycles",
                        "meaning": "Accumulated runtime duration attributed to this category across traced waves.",
                    },
                    {
                        "name": "<category>.stall_total",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "accumulated stall cycles",
                        "meaning": "Accumulated stall cycles attributed to this category across traced waves.",
                    },
                    {
                        "name": "stall_over_duration",
                        "kind": "derived",
                        "source": "ROCm thread-trace decoder",
                        "units": "ratio",
                        "meaning": "Category stall_total divided by duration_total.",
                    },
                ],
            },
            {
                "name": "Wave-State Metrics",
                "metrics": [
                    {
                        "name": "EXEC share",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "ratio",
                        "meaning": "Fraction of wave-state duration spent actively executing instructions.",
                    },
                    {
                        "name": "WAIT share",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "ratio",
                        "meaning": "Fraction of wave-state duration spent waiting on sync-style instructions such as waitcnt/barrier.",
                    },
                    {
                        "name": "IDLE share",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "ratio",
                        "meaning": "Fraction of wave-state duration where the wave is resident but not doing useful work.",
                    },
                    {
                        "name": "STALL share",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "ratio",
                        "meaning": "Fraction of wave-state duration blocked by resource/dependency hazards outside explicit wait instructions.",
                    },
                ],
            },
            {
                "name": "Runtime Proxy Metrics",
                "metrics": [
                    {
                        "name": "sync_wait_share",
                        "kind": "derived",
                        "source": "WAIT wave-state duration",
                        "units": "ratio",
                        "meaning": "Share of capture runtime accumulated in WAIT state.",
                    },
                    {
                        "name": "sync_wait_cycles / sync_wait_cycles_per_inst",
                        "kind": "derived",
                        "source": "WAIT wave-state duration",
                        "units": "cycles / cycles per instruction",
                        "meaning": "Absolute and normalized WAIT-state cost.",
                    },
                    {
                        "name": "immed_duration_share / immed_stall_share / immed_stall_per_inst",
                        "kind": "derived",
                        "source": "IMMED instruction category",
                        "units": "ratio / cycles per instruction",
                        "meaning": "Proxy for sync-style scalar instructions such as waitcnt/barrier dominating runtime.",
                    },
                    {
                        "name": "global_memory_duration_share / global_memory_stall_share",
                        "kind": "derived",
                        "source": "VMEM + SMEM categories",
                        "units": "ratio",
                        "meaning": "Capture-global proxy for global/scalar memory contribution.",
                    },
                    {
                        "name": "lds_duration_share / lds_stall_share / lds_stall_per_inst",
                        "kind": "derived",
                        "source": "LDS category",
                        "units": "ratio / cycles per instruction",
                        "meaning": "Proxy for LDS pressure, barrier interaction, or LDS dependency cost.",
                    },
                ],
            },
            {
                "name": "Hotspot Metrics",
                "metrics": [
                    {
                        "name": "runtime_top_hotspot.address",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "PC address",
                        "meaning": "Top aggregated runtime hotspot bucket. `0x0` commonly means kernel-entry bucket, not necessarily a single slow instruction.",
                    },
                    {
                        "name": "duration / stall / hitcount",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "cycles / count",
                        "meaning": "Accumulated cost and sample count for a hotspot bucket.",
                    },
                    {
                        "name": "avg_duration_per_hit / avg_stall_per_hit",
                        "kind": "derived",
                        "source": "ROCm thread-trace decoder",
                        "units": "cycles per hotspot hit",
                        "meaning": "Normalized hotspot cost useful for A/B comparisons.",
                    },
                    {
                        "name": "dispatch_share / dispatch_isa_share",
                        "kind": "derived",
                        "source": "stitch model + dispatch ISA mapping",
                        "units": "ratio",
                        "meaning": "How much of the focused hotspot aligns with the focused dispatch assignment and dispatch-ISA evidence.",
                    },
                ],
            },
            {
                "name": "Event and Barrier Context",
                "metrics": [
                    {
                        "name": "dispatch_spans / dispatch_assignments",
                        "kind": "stitch",
                        "source": "RGP markers + stitch model",
                        "units": "count",
                        "meaning": "Recovered dispatch spans and assignment count in the capture.",
                    },
                    {
                        "name": "bind_markers / cb_spans",
                        "kind": "stitch",
                        "source": "RGP markers + stitch model",
                        "units": "count",
                        "meaning": "Recovered bind-pipeline markers and command-buffer spans.",
                    },
                    {
                        "name": "barrier_markers / barrier_spans / unmatched_barrier_begins",
                        "kind": "stitch",
                        "source": "RGP markers + stitch model",
                        "units": "count",
                        "meaning": "Recovered barrier structure and unmatched begin markers.",
                    },
                    {
                        "name": "dispatches_per_cb / barriers_per_dispatch",
                        "kind": "derived",
                        "source": "stitch model",
                        "units": "ratio",
                        "meaning": "Capture-structure density proxies for submit and synchronization organization.",
                    },
                ],
            },
            {
                "name": "Instruction and Source Correlation",
                "metrics": [
                    {
                        "name": "top_pcs / instruction_ranking",
                        "kind": "stitch + static ISA",
                        "source": "dispatch ISA mapping + disassembly",
                        "units": "ranked PC list",
                        "meaning": "Most relevant PCs for the focused shader, with static ISA text.",
                    },
                    {
                        "name": "instruction_ranking_delta",
                        "kind": "compare",
                        "source": "hotspot score + dispatch ISA mapping",
                        "units": "delta",
                        "meaning": "A/B change in instruction score, hotspot duration, and hotspot stall for the same PC bucket.",
                    },
                    {
                        "name": "source_hints / source_delta_hints",
                        "kind": "source correlation",
                        "source": "heuristic keyword match against provided shader source",
                        "units": "line numbers",
                        "meaning": "Source lines most likely related to the current runtime bottleneck or delta.",
                    },
                ],
            },
            {
                "name": "SPM Metrics",
                "metrics": [
                    {
                        "name": "spm.status",
                        "kind": "enum",
                        "source": "RGP chunk table (SPM_DB, DERIVED_SPM_DB)",
                        "units": "level",
                        "meaning": "Which SPM representation the capture contains.",
                        "values": "missing, raw_present, derived_present",
                    },
                    {
                        "name": "spm.scope",
                        "kind": "scope",
                        "source": "SPM chunk + Mesa derived-trace semantics",
                        "units": "scope label",
                        "meaning": "SPM samples are GPU-global; they do not identify a draw, pipeline or shader.",
                        "values": "gpu_global",
                    },
                    {
                        "name": "spm.sampling_interval_sclk",
                        "kind": "static",
                        "source": "SPM chunk header",
                        "units": "shader clock cycles",
                        "meaning": "Programmed SPM sample interval; measured timestamp spacing is reported separately.",
                    },
                    {
                        "name": "spm.counters[].stats.mean / min / max / trimmed_mean",
                        "kind": "derived",
                        "source": "Mesa DERIVED_SPM_DB values",
                        "units": "counter unit (percent, cycles, bytes, items)",
                        "meaning": "Arithmetic sample mean over decoded samples (mean_kind=arithmetic_sample_mean). trimmed_mean excludes leading zero samples by index and is not a proven steady state.",
                    },
                    {
                        "name": "spm.counters[].has_finite_samples / all_zero / constant",
                        "kind": "quality",
                        "source": "SPM value series",
                        "units": "boolean",
                        "meaning": "Separate sample-presence, all-zero and constant-value facts. A zero sample is a valid sample value; the format carries no collected flag.",
                    },
                    {
                        "name": "spm.counters[].collection_status",
                        "kind": "quality",
                        "source": "SPM value series",
                        "units": "enum",
                        "meaning": "Whether the format proves the counter was collected.",
                        "values": "unknown",
                    },
                    {
                        "name": "spm.unusable_counters[].category",
                        "kind": "quality",
                        "source": "SPM values + static stage metadata",
                        "units": "enum",
                        "meaning": "Why a counter cannot be used as evidence. ambiguous_zero means all-zero without a collected flag; it is not proof of a zero measurement or a missing source. not_applicable requires independent verified feature/instruction/workload evidence; zero RT stages in metadata is not enough because rayQuery can be used in fragment/compute shaders.",
                        "values": "ambiguous_zero, not_applicable, no_finite_samples",
                    },
                    {
                        "name": "spm.counters[].rate_mean / rate_total / rate_method / rate_validity",
                        "kind": "derived",
                        "source": "counter values + per-interval timestamp deltas",
                        "units": "bytes/second or cycles/second",
                        "meaning": "Per-interval value divided by actual elapsed time when timestamps are valid; otherwise explicitly approximate or unavailable. Includes cache effects and is not DRAM bandwidth.",
                    },
                    {
                        "name": "spm.timestamps.valid_for_rates",
                        "kind": "quality",
                        "source": "SPM timestamp table",
                        "units": "boolean",
                        "meaning": "False for non-monotonic, duplicate or missing timestamps; rates and coverage are then not treated as valid time-series facts.",
                    },
                ],
            },
            {
                "name": "Trace-Quality Metrics",
                "metrics": [
                    {
                        "name": "submit.classification",
                        "kind": "heuristic",
                        "source": "queue events + code-object/SQTT sizes + PRESENT frame match",
                        "units": "enum",
                        "meaning": "Capture-shape candidate classification, not a driver frame marker. driver_indexed_frame_candidate requires a PRESENT event whose frame index matches the submit.",
                        "values": "main_frame_candidate, driver_indexed_frame_candidate, gpu_work_candidate, startup_or_upload_candidate",
                    },
                    {
                        "name": "sqtt.traced_shader_engines / missing_active_shader_engines",
                        "kind": "dynamic",
                        "source": "SQTT_DESC streams + ASIC_INFO.cu_mask",
                        "units": "shader-engine indices",
                        "meaning": "Which active shader engines have a trace stream; missing active SEs are a coverage gap. Engine coverage does not imply CU/WGP coverage.",
                    },
                    {
                        "name": "sqtt.cu_wgp_coverage",
                        "kind": "coverage",
                        "source": "SQTT_DESC compute_unit_index + Mesa ac_sqtt.c trace mask",
                        "units": "coverage label",
                        "meaning": "Mesa programs WGP_SEL(active_cu/2) and SIMD_SEL(0), so each SE stream traces a WGP/SIMD subset, not all CUs or WGPs.",
                        "values": "subset",
                    },
                    {
                        "name": "sqtt.native_decode.pc_stitching.status",
                        "kind": "quality",
                        "source": "code-object load results + decoded hotspot PC evidence",
                        "units": "enum",
                        "meaning": "unavailable/partial/unvalidated/validated/unknown, with explicit evidence. Never inferred from zero load failures alone.",
                        "values": "unavailable, partial, unvalidated, validated, unknown",
                    },
                    {
                        "name": "sqtt.native_decode.category_mix / wave_state_mix",
                        "kind": "dynamic",
                        "source": "ROCm thread-trace decoder",
                        "units": "ratio",
                        "meaning": "Instruction-category and wave-state shares over decoded records from the traced WGP/SIMD subset. Not wall-time fractions, not total GPU instructions, not per draw or per shader.",
                    },
                    {
                        "name": "code_objects.per_stage_resources",
                        "kind": "static",
                        "source": "NT_AMDGPU_METADATA MessagePack note",
                        "units": "registers / bytes / lanes",
                        "meaning": "Per hardware stage VGPR, SGPR, LDS, scratch and wavefront size; static facts, not runtime occupancy.",
                    },
                    {
                        "name": "markers.timestamps_available",
                        "kind": "capability",
                        "source": "SQTT marker scanner",
                        "units": "boolean",
                        "meaning": "False means markers are packet-order only; exact barrier-to-SPM sample attribution is unavailable.",
                    },
                ],
            },
            {
                "name": "Current Public-Path Limits",
                "metrics": [
                    {
                        "name": "active_lane_count",
                        "kind": "missing",
                        "source": "not available on current RGP thread-trace path",
                        "units": "boolean capability",
                        "meaning": "Per-instruction active lane / exec mask is not present in the current RADV + RGP thread-trace path.",
                    },
                    {
                        "name": "not_issued_reason",
                        "kind": "missing",
                        "source": "not available on current RGP thread-trace path",
                        "units": "boolean capability",
                        "meaning": "Fine-grained not-issued reasons are not present in the current RADV + RGP thread-trace path.",
                    },
                    {
                        "name": "memory_stride / cacheline_efficiency",
                        "kind": "missing",
                        "source": "not available on current RGP thread-trace path",
                        "units": "boolean capability",
                        "meaning": "Stride, cacheline efficiency, and unaligned-transfer style metrics are not present in the current RADV + RGP thread-trace path.",
                    },
                ],
            },
        ],
    }


def render_metrics_reference_markdown(payload: dict[str, Any], *, title: str | None = None) -> str:
    lines: list[str] = []
    lines.append(f"# {title or payload.get('title') or 'Metrics Reference'}")
    lines.append("")
    for section in payload.get("sections") or []:
        lines.append(f"## {section.get('name')}")
        lines.append("")
        for metric in section.get("metrics") or []:
            lines.append(f"### `{metric.get('name')}`")
            lines.append("")
            lines.append(f"- `kind`: {metric.get('kind')}")
            lines.append(f"- `source`: {metric.get('source')}")
            lines.append(f"- `units`: {metric.get('units')}")
            if metric.get("values"):
                lines.append(f"- `values`: {metric.get('values')}")
            lines.append(f"- `meaning`: {metric.get('meaning')}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_metrics_reference_report_section(payload: dict[str, Any], *, title: str | None = None) -> str:
    lines: list[str] = []
    lines.append(f"{title or payload.get('title') or 'Metrics Reference'}:")
    for section in payload.get("sections") or []:
        lines.append(f"  {section.get('name')}:")
        for metric in section.get("metrics") or []:
            line = (
                f"    - {metric.get('name')}: "
                f"kind={metric.get('kind')} source={metric.get('source')} units={metric.get('units')}"
            )
            if metric.get("values"):
                line += f" values={metric.get('values')}"
            line += f" meaning={metric.get('meaning')}"
            lines.append(line)
    return "\n".join(lines)
