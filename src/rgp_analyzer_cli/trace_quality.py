"""Trace-quality report for RADV `.rgp` captures.

The report separates what the file actually contains from what a profiler GUI
might imply:

* chunk inventory with versions, sizes and truncation
* ASIC identity and the active shader-engine/CU mask
* submit classification (main frame vs startup/upload)
* SQTT stream coverage and optional native decode quality
* SPM raw/derived presence, units, scope and unusable counters
* marker/barrier availability
* per-stage code-object resources

It deliberately does not turn global SPM samples into per-draw claims, and it
does not present a submit GPU duration as a frame time.
"""

from __future__ import annotations

from typing import Any

from .amdgpu_metadata import collect_stage_metadata
from .analyze import flattened_events
from .spm import summarize_spm


def _submit_events(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        event
        for event in flattened_events(report)
        if event.get("event_name") == "CMDBUF_SUBMIT"
    ]


def _ticks_to_ns(ticks: int | float | None, frequency_hz: int | None) -> float | None:
    if ticks is None or not frequency_hz:
        return None
    return float(ticks) / float(frequency_hz) * 1e9


def _classify_submit(
    event: dict[str, Any],
    *,
    code_object_count: int,
    sqtt_bytes: int,
    timestamp_frequency_hz: int | None,
    has_present_event: bool,
    present_frame_indices: list[int],
) -> dict[str, Any]:
    duration_ns = _ticks_to_ns(event.get("gpu_duration"), timestamp_frequency_hz)
    frame_index = event.get("frame_index")
    present_frame_matches_submit = (
        frame_index is not None and frame_index in present_frame_indices
    )
    if duration_ns is None:
        classification = "unknown"
    elif duration_ns >= 100_000 and code_object_count >= 20 and sqtt_bytes >= 1_000_000:
        if has_present_event and present_frame_matches_submit:
            classification = "driver_indexed_frame_candidate"
        else:
            classification = "main_frame_candidate"
    elif duration_ns >= 100_000:
        classification = "gpu_work_candidate"
    else:
        classification = "startup_or_upload_candidate"
    return {
        "classification": classification,
        "classification_kind": "heuristic_candidate",
        "gpu_duration_ticks": event.get("gpu_duration"),
        "gpu_duration_ns": duration_ns,
        "frame_index": frame_index,
        "submit_sub_index": event.get("submit_sub_index"),
        "code_object_count": code_object_count,
        "sqtt_bytes": sqtt_bytes,
        "frame_boundary_evidence": {
            "has_present_event": has_present_event,
            "present_frame_indices": present_frame_indices,
            "present_frame_matches_submit": present_frame_matches_submit,
            "driver_frame_index": frame_index,
            "note": (
                "A PRESENT event whose frame index matches the submit supports a "
                "driver-indexed frame candidate. Without that match or a full-frame "
                "boundary this remains a capture-shape candidate, not a proven frame "
                "boundary."
            ),
        },
        "heuristic": (
            "candidate classification requires >=100 us GPU duration, >=20 code "
            "objects and >=1 MB SQTT payload; this is a capture-shape heuristic, "
            "not a driver frame marker."
        ),
    }


def _stage_summary(report: dict[str, Any], limit: int) -> dict[str, Any]:
    metadata = collect_stage_metadata(report, limit=limit)
    stage_histogram: dict[str, int] = {}
    max_by_stage: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    graphics_pipelines = 0
    compute_pipelines = 0
    metadata_ok = 0
    metadata_failed = 0

    for item in metadata:
        if item.get("status") == "ok":
            metadata_ok += 1
        else:
            metadata_failed += 1
        for pipeline in item.get("pipelines", []):
            if pipeline.get("has_graphics_stages"):
                graphics_pipelines += 1
            if pipeline.get("has_compute_stage"):
                compute_pipelines += 1
            for stage in pipeline.get("stages", []):
                hardware_stage = stage.get("hardware_stage")
                if not hardware_stage:
                    continue
                stage_histogram[hardware_stage] = stage_histogram.get(hardware_stage, 0) + 1
                rows.append(
                    {
                        "code_object_index": item.get("code_object_index"),
                        "hardware_stage": hardware_stage,
                        "api_stage": stage.get("api_stage"),
                        "entry_point": stage.get("entry_point"),
                        "vgpr_count": stage.get("vgpr_count"),
                        "sgpr_count": stage.get("sgpr_count"),
                        "lds_size": stage.get("lds_size"),
                        "scratch_memory_size": stage.get("scratch_memory_size"),
                        "wavefront_size": stage.get("wavefront_size"),
                        "api_shader_hash": stage.get("api_shader_hash"),
                        "scope": "code_object_stage",
                    }
                )
                for metric in ("vgpr_count", "sgpr_count", "lds_size", "scratch_memory_size"):
                    value = stage.get(metric)
                    if not isinstance(value, (int, float)):
                        continue
                    current = max_by_stage.setdefault(hardware_stage, {})
                    if metric not in current or value > current[metric]:
                        current[metric] = value

    rows.sort(
        key=lambda row: (
            -(row.get("vgpr_count") or 0),
            row.get("code_object_index") or 0,
            row.get("hardware_stage") or "",
        )
    )
    unique_hashes_by_stage: dict[str, int] = {}
    hashes_by_stage: dict[str, set[str]] = {}
    pipeline_pairs: set[tuple[str, ...]] = set()
    stages_by_code_object: dict[Any, dict[str, str]] = {}
    for row in rows:
        stage = row.get("hardware_stage")
        shader_hash = row.get("api_shader_hash")
        if stage and shader_hash:
            hashes_by_stage.setdefault(stage, set()).add(str(shader_hash))
            stages_by_code_object.setdefault(row.get("code_object_index"), {})[stage] = str(shader_hash)
    for stage, hashes in hashes_by_stage.items():
        unique_hashes_by_stage[stage] = len(hashes)
    for stages in stages_by_code_object.values():
        if "gs" in stages and "ps" in stages:
            pipeline_pairs.add((stages["gs"], stages["ps"]))
    return {
        "code_objects_with_metadata": len(metadata),
        "metadata_ok_count": metadata_ok,
        "metadata_failed_count": metadata_failed,
        "graphics_pipeline_count": graphics_pipelines,
        "compute_pipeline_count": compute_pipelines,
        "stage_histogram": stage_histogram,
        "unique_api_shader_hashes_by_stage": unique_hashes_by_stage,
        "unique_graphics_pipeline_pairs": len(pipeline_pairs),
        "pipeline_variant_note": (
            "Code-object count is not unique-shader count: pipeline variants share "
            "api_shader_hash values. RGP api_shader_hash is a Mesa hash, not a "
            "SPIR-V module SHA-256."
        ),
        "max_stage_resources": max_by_stage,
        "per_stage_resources": rows,
        "source": "NT_AMDGPU_METADATA MessagePack note",
        "scope": "static per code-object stage; not runtime occupancy",
        "inventory_semantics": (
            "static loaded code objects; not proof that every pipeline executed in the frame"
        ),
    }


def _sqtt_summary(
    report: dict[str, Any],
    *,
    decode_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    asic = report.get("asic_info") or {}
    api = report.get("api_info") or {}
    descs = report.get("sqtt_descs") or []
    chunks = report.get("sqtt_data_chunks") or []
    active_ses = asic.get("active_shader_engines") or []
    shader_clock = asic.get("trace_shader_core_clock_hz")
    effective_sclk_hz = None
    derived_chunks = (report.get("spm") or {}).get("derived_chunks") or []
    if derived_chunks:
        derived = derived_chunks[0]
        interval_sclk = derived.get("sampling_interval_sclk")
        median_delta_ns = (derived.get("timestamps") or {}).get("median_delta_ns")
        if interval_sclk and median_delta_ns:
            effective_sclk_hz = interval_sclk / (median_delta_ns / 1e9)
    traced_ses = sorted({desc.get("shader_engine_index") for desc in descs})
    missing_ses = [se for se in active_ses if se not in traced_ses]
    streams = []
    for index, desc in enumerate(descs):
        chunk = chunks[index] if index < len(chunks) else {}
        streams.append(
            {
                "index": index,
                "shader_engine_index": desc.get("shader_engine_index"),
                "compute_unit_index": desc.get("compute_unit_index"),
                "sqtt_version": desc.get("sqtt_version"),
                "instrumentation_spec_version": desc.get("instrumentation_spec_version"),
                "instrumentation_api_version": desc.get("instrumentation_api_version"),
                "bytes": chunk.get("size"),
                "payload_offset": chunk.get("payload_offset"),
            }
        )

    native: dict[str, Any]
    if decode_payload:
        stream_summaries = decode_payload.get("streams") or []
        total_instructions = sum(int(stream.get("instructions") or 0) for stream in stream_summaries)
        total_waves = sum(int(stream.get("wave_records") or 0) for stream in stream_summaries)
        info_counts: dict[str, int] = {}
        category_counts: dict[str, int] = {}
        category_durations: dict[str, int] = {}
        category_stalls: dict[str, int] = {}
        wave_state_durations: dict[str, int] = {}
        decoded_streams: list[dict[str, Any]] = []
        for stream in stream_summaries:
            for name, count in (stream.get("info_counts") or {}).items():
                info_counts[name] = info_counts.get(name, 0) + int(count)
            for name, count in (stream.get("category_counts") or {}).items():
                category_counts[name] = category_counts.get(name, 0) + int(count)
            for name, count in (stream.get("category_duration_totals") or {}).items():
                category_durations[name] = category_durations.get(name, 0) + int(count)
            for name, count in (stream.get("category_stall_totals") or {}).items():
                category_stalls[name] = category_stalls.get(name, 0) + int(count)
            for name, count in (stream.get("wave_state_durations") or {}).items():
                wave_state_durations[name] = wave_state_durations.get(name, 0) + int(count)

            realtime_min = stream.get("realtime_min_shader_clock")
            realtime_max = stream.get("realtime_max_shader_clock")
            realtime_initialized = bool(
                stream.get(
                    "realtime_initialized",
                    (stream.get("realtime_records") or 0) > 0,
                )
            )
            realtime_span = (
                int(realtime_max) - int(realtime_min)
                if realtime_initialized
                and realtime_min is not None
                and realtime_max is not None
                else None
            )
            realtime_clock_min = stream.get("realtime_min_clock")
            realtime_clock_max = stream.get("realtime_max_clock")
            realtime_clock_span = (
                int(realtime_clock_max) - int(realtime_clock_min)
                if realtime_initialized
                and realtime_clock_min is not None
                and realtime_clock_max is not None
                else None
            )
            decoded_streams.append(
                {
                    "index": stream.get("index"),
                    "shader_engine_index": stream.get("shader_engine_index"),
                    "compute_unit_index": stream.get("compute_unit_index"),
                    "instructions": stream.get("instructions"),
                    "waves": stream.get("wave_records"),
                    "occupancy_max_active": stream.get("occupancy_max_active"),
                    "occupancy_begin_time": stream.get("occupancy_begin_time"),
                    "occupancy_end_time": stream.get("occupancy_end_time"),
                    "realtime_records": stream.get("realtime_records"),
                    "realtime_initialized": realtime_initialized,
                    "realtime_min_shader_clock": realtime_min if realtime_initialized else None,
                    "realtime_max_shader_clock": realtime_max if realtime_initialized else None,
                    "realtime_span_cycles": realtime_span,
                    "realtime_span_ns_if_asic_clock": (
                        realtime_span / shader_clock * 1e9
                    )
                    if (realtime_span is not None and shader_clock)
                    else None,
                    "realtime_span_ns_if_effective_sclk": (
                        realtime_span / effective_sclk_hz * 1e9
                    )
                    if (realtime_span is not None and effective_sclk_hz)
                    else None,
                    "realtime_clock_span_ticks": realtime_clock_span,
                    "realtime_clock_frequency_hz": stream.get("rt_frequency") or None,
                    "info_counts": stream.get("info_counts") or {},
                }
            )

        total_duration = sum(category_durations.values())
        total_stall = sum(category_stalls.values())
        category_shares = {
            name: {
                "count": count,
                "count_share": (count / total_instructions) if total_instructions else None,
                "duration_total": category_durations.get(name, 0),
                "duration_share": (category_durations.get(name, 0) / total_duration)
                if total_duration
                else None,
                "stall_total": category_stalls.get(name, 0),
                "stall_share": (category_stalls.get(name, 0) / total_stall)
                if total_stall
                else None,
            }
            for name, count in category_counts.items()
        }
        total_wave_state = sum(wave_state_durations.values())
        wave_state_shares = {
            name: {
                "duration": duration,
                "share": (duration / total_wave_state) if total_wave_state else None,
            }
            for name, duration in wave_state_durations.items()
        }

        co_count = int(decode_payload.get("code_object_count") or 0)
        load_failures = int(decode_payload.get("code_object_load_failures") or 0)
        hotspots = [
            hotspot
            for stream in stream_summaries
            for hotspot in (stream.get("hotspots") or [])
        ]
        nonzero_address_hotspots = sum(
            1
            for hotspot in hotspots
            if (hotspot.get("address") or 0) != 0
        )
        pc_coverage = decode_payload.get("pc_coverage") or {}
        resolved_observed = int(pc_coverage.get("resolved_observed_instructions", 0) or 0)
        observed = int(pc_coverage.get("observed_hotspot_instructions", 0) or 0)
        if co_count == 0:
            pc_status = "unavailable"
            pc_evidence = "the decode payload contains no code objects"
        elif load_failures >= co_count:
            pc_status = "unavailable"
            pc_evidence = f"all {co_count} code-object loads failed"
        elif load_failures > 0:
            pc_status = "partial"
            pc_evidence = f"{load_failures}/{co_count} code-object loads failed"
        elif resolved_observed > 0:
            # Range resolution is not instruction validation: 4-byte alignment
            # is necessary but not sufficient, and no opcode/stage check is
            # performed. Never report "validated" from ranges alone.
            pc_status = "address_resolved"
            pc_evidence = (
                f"code objects loaded and {resolved_observed}/{observed} observed "
                "instruction records fall inside a code object's validated .text "
                "range; instruction boundaries and pipeline stages were not validated"
            )
        elif observed > 0:
            pc_status = "unvalidated"
            pc_evidence = (
                f"code objects loaded but 0/{observed} observed instruction records "
                "resolved to a code object; the decoder reported no usable PC "
                "attribution (see pc_coverage.unresolved_reasons)"
            )
        else:
            pc_status = "unvalidated"
            pc_evidence = "code objects loaded but the decode payload has no hotspot records"

        native = {
            "status": decode_payload.get("status"),
            "code_object_count": co_count,
            "code_object_load_failures": load_failures,
            "stream_count": decode_payload.get("stream_count"),
            "total_instructions": total_instructions,
            "total_waves": total_waves,
            "instruction_count_semantics": (
                "decoded SQTT instruction records from the traced streams; not total "
                "executed GPU instructions when the trace is a WGP/SIMD subset"
            ),
            "wave_count_semantics": (
                "decoded SQTT wave records from the traced streams; not all waves in "
                "the application"
            ),
            "info_counts": info_counts,
            "category_mix": category_shares,
            "wave_state_mix": wave_state_shares,
            "streams": decoded_streams,
            "warnings": decode_payload.get("warnings", []),
            "pc_stitching": {
                "status": pc_status,
                "evidence": pc_evidence,
                "code_object_count": co_count,
                "code_object_load_failures": load_failures,
                "hotspot_count": len(hotspots),
                "nonzero_address_hotspot_count": nonzero_address_hotspots,
                "observed_hotspot_instructions": observed,
                "address_resolved_instructions": resolved_observed,
                "resolved_observed_instructions": resolved_observed,
                "validated_instruction_count": pc_coverage.get("validated_instruction_count", 0),
                "instruction_validation_performed": pc_coverage.get(
                    "instruction_validation_performed", False
                ),
                "instruction_validation": pc_coverage.get("instruction_validation"),
                "decoded_instructions": int(pc_coverage.get("decoded_instructions", 0) or 0),
                "omitted_instructions": int(pc_coverage.get("omitted_instructions", 0) or 0),
                "observed_hotspot_coverage_fraction": pc_coverage.get(
                    "observed_hotspot_coverage_fraction"
                ),
                "resolved_fraction_of_decoded": pc_coverage.get("resolved_fraction_of_decoded"),
                "represented_instruction_fraction": pc_coverage.get(
                    "represented_instruction_fraction"
                ),
                "hotspot_representation_complete": pc_coverage.get(
                    "hotspot_representation_complete"
                ),
                "coverage_complete": pc_coverage.get("coverage_complete"),
                "hotspot_limit": pc_coverage.get("hotspot_limit"),
                "address_domain_semantics": pc_coverage.get("address_domain_semantics"),
                "unresolved_reasons": pc_coverage.get("unresolved_reasons"),
            },
            "scope": (
                "per SQTT stream (shader engine); category/wave-state mixes are "
                "capture-global across the traced streams, not per draw or per shader"
            ),
        }
    else:
        native = {
            "status": "not_run",
            "pc_stitching": {
                "status": "unknown",
                "evidence": "no decode payload was provided",
            },
            "note": "Run `rgp-analyzer decode-sqtt <capture>` to add instruction-level SQTT metrics.",
        }

    return {
        "stream_count": len(streams),
        "total_bytes": sum(int(chunk.get("size") or 0) for chunk in chunks),
        "traced_shader_engines": traced_ses,
        "active_shader_engines": active_ses,
        "missing_active_shader_engines": missing_ses,
        "streams": streams,
        "sqtt_version": descs[0].get("sqtt_version") if descs else None,
        "instruction_trace_mode": api.get("instruction_trace_mode_name"),
        "instruction_trace_shader_engine_mask": api.get(
            "instruction_trace_shader_engine_mask"
        ),
        "clock_context": {
            "asic_trace_shader_core_clock_hz": shader_clock,
            "spm_effective_sclk_hz": effective_sclk_hz,
            "note": (
                "ASIC_INFO trace_shader_core_clock is a capture-time snapshot and may "
                "not be the frame clock. The SPM interval/timestamp spacing implies an "
                "effective sclk; use raw shader-clock cycles and timestamp ticks for "
                "validation, not a single clock field, and do not convert a trace span "
                "to frame time."
            ),
        },
        "engine_coverage": {
            "status": "full" if not missing_ses else "subset",
            "traced": traced_ses,
            "active": active_ses,
            "missing": missing_ses,
            "note": (
                "Engine coverage only. It does not imply full CU/WGP coverage; see "
                "cu_wgp_coverage."
            ),
        },
        "cu_wgp_coverage": {
            "status": "subset",
            "compute_unit_indices": [
                desc.get("compute_unit_index") for desc in descs
            ],
            "descriptor_semantics": (
                "On GFX10+ Mesa reports compute_unit_index in WGP units "
                "(ac_sqtt.c: data_se.compute_unit = active_cu / 2)."
            ),
            "evidence": (
                "Mesa ac_sqtt.c programs SQ_THREAD_TRACE_MASK with "
                "WGP_SEL(active_cu / 2) and SIMD_SEL(0); each SE stream therefore "
                "traces one WGP/SIMD selection, not all CUs or WGPs."
            ),
            "instruction_count_scope": (
                "decoded records from the traced WGP/SIMD selection per SE, not "
                "total GPU executed instructions"
            ),
        },
        "native_decode": native,
        "scope": (
            "per shader-engine stream; instruction mix is not per draw or per shader, "
            "and the CU/WGP selection is a subset"
        ),
    }


def _marker_summary(report: dict[str, Any]) -> dict[str, Any]:
    try:
        from .stitch_model import build_stitch_model

        model = build_stitch_model(report)
    except Exception as exc:  # pragma: no cover - defensive, marker scan is optional
        return {
            "status": "error",
            "error": str(exc),
            "timestamps_available": False,
        }
    return {
        "status": "ok",
        "barrier_markers": model.get("barrier_marker_count", 0),
        "barrier_spans": model.get("barrier_span_count", 0),
        "unmatched_barrier_begins": model.get("unmatched_barrier_begin_count", 0),
        "bind_pipeline_markers": model.get("bind_marker_count", 0),
        "command_buffer_spans": model.get("command_buffer_span_count", 0),
        "dispatch_markers": model.get("dispatch_marker_count", 0),
        "api_markers": model.get("api_marker_count", 0),
        "pso_resolution": {
            "code_object_records": model.get("code_object_record_count", 0),
            "pso_records": model.get("pso_record_count", 0),
            "loader_load_records": model.get("loader_load_record_count", 0),
            "resolved_entries": model.get("resolved_entry_count", 0),
            "partially_resolved_entries": model.get("partially_resolved_entry_count", 0),
            "unresolved_entries": model.get("unresolved_entry_count", 0),
            "ambiguous_entries": [
                {
                    "code_object_index": entry.get("code_object_index"),
                    "entry_point": entry.get("entry_point"),
                    "pipeline_hash": entry.get("internal_pipeline_hash_text"),
                    "loader_match_count": entry.get("loader_match_count"),
                    "reasons": entry.get("unresolved_reasons", []),
                }
                for entry in model.get("entries", [])
                if not entry.get("resolved")
            ],
        },
        "timestamps_available": False,
        "scope": (
            "markers are decoded in SQTT packet order; the current marker scanner "
            "does not expose per-marker GPU timestamps, so exact barrier-to-SPM "
            "sample attribution is not available"
        ),
    }


def build_trace_quality(
    report: dict[str, Any],
    *,
    decode_payload: dict[str, Any] | None = None,
    limit: int = 64,
    include_markers: bool = True,
) -> dict[str, Any]:
    asic = report.get("asic_info") or {}
    api = report.get("api_info") or {}
    timestamp_frequency = asic.get("gpu_timestamp_frequency_hz")
    submits = _submit_events(report)
    all_events = flattened_events(report)
    present_events = [event for event in all_events if event.get("event_name") == "PRESENT"]
    present_frame_indices = sorted(
        {
            int(event["frame_index"])
            for event in present_events
            if event.get("frame_index") is not None
        }
    )
    primary_submit = max(submits, key=lambda event: event.get("gpu_duration") or 0) if submits else None
    code_object_count = sum(
        len(database.get("records", [])) for database in report.get("code_object_databases", [])
    )
    sqtt_bytes = sum(int(chunk.get("size") or 0) for chunk in report.get("sqtt_data_chunks", []))

    submit_window = None
    submit_summary: dict[str, Any] = {"status": "no_cmdbuf_submit"}
    if primary_submit is not None:
        if primary_submit.get("gpu_timestamp_0") and primary_submit.get("gpu_timestamp_1"):
            submit_window = (
                int(primary_submit["gpu_timestamp_0"]),
                int(primary_submit["gpu_timestamp_1"]),
            )
        submit_summary = _classify_submit(
            primary_submit,
            code_object_count=code_object_count,
            sqtt_bytes=sqtt_bytes,
            timestamp_frequency_hz=timestamp_frequency,
            has_present_event=bool(present_events),
            present_frame_indices=present_frame_indices,
        )
        submit_summary["event_name"] = primary_submit.get("event_name")
        submit_summary["queue_type"] = primary_submit.get("queue_type_name")
        submit_summary["engine_type"] = primary_submit.get("engine_type_name")

    spm = summarize_spm(report, submit_window=submit_window)
    sqtt = _sqtt_summary(report, decode_payload=decode_payload)
    markers = (
        _marker_summary(report)
        if include_markers
        else {
            "status": "not_scanned",
            "timestamps_available": False,
            "note": "Marker scan skipped for this report (include_markers=False).",
        }
    )
    stages = _stage_summary(report, limit=limit)

    warnings: list[str] = []
    warnings.extend(report.get("chunk_issues", []))
    if not asic:
        warnings.append("No ASIC_INFO chunk was decoded.")
    if not api:
        warnings.append("No API_INFO chunk was decoded.")
    if sqtt.get("missing_active_shader_engines"):
        warnings.append(
            "SQTT streams do not cover all active shader engines: missing "
            f"{sqtt['missing_active_shader_engines']}."
        )
    if spm.get("status") == "missing":
        warnings.append("No SPM data (raw or derived) is present.")
    for issue in spm.get("issues", []):
        warnings.append(f"SPM: {issue}")
    if spm.get("unusable_counters"):
        for item in spm["unusable_counters"]:
            if item.get("category") == "ambiguous_zero":
                warnings.append(
                    f"SPM counter '{item['name']}' is all-zero but ambiguous: the format "
                    "has no collected flag, so do not read it as a measured zero or as proof "
                    "that the source was missing."
                )
        warnings.append(
            "SPM counters not usable as evidence: "
            + ", ".join(
                f"{item['name']} ({item.get('category')})" for item in spm["unusable_counters"]
            )
        )
    if stages.get("metadata_failed_count"):
        warnings.append(
            f"{stages['metadata_failed_count']} code objects have no decodable AMDGPU metadata note."
        )
    if markers.get("status") == "error":
        warnings.append(f"Marker scan failed: {markers.get('error')}")

    scope_notes = [
        "One .rgp file per submit. The submit index in the filename is not a frame index.",
        "SPM counters are GPU-global interval aggregates. They do not identify a draw, pipeline or shader, and the SPM window can include other overlapping queue work.",
        "SQTT instruction metrics are per shader-engine stream, and Mesa traces a WGP/SIMD subset per SE. They are not total GPU executed instructions and not per shader.",
        "Static VGPR/SGPR/LDS/scratch values are per code-object stage; they are not runtime occupancy proof.",
        "CMDBUF_SUBMIT GPU duration is a submit window, not a frame time. Do not report it as total frame time.",
        "RenderDoc captures come from a different run; event IDs are not directly comparable.",
    ]

    metric_definitions = {
        "IMMED": (            "Native decoder instruction category. It is an instruction-class label, "
            "not a barrier-cost measurement; it can include wait/sync-class "
            "instructions, but the category alone does not prove a specific "
            "s_waitcnt or barrier caused a stall."
        ),
        "wave_state.WAIT": (
            "Sum of per-wave WAIT-state durations from the decoder timeline. Waves "
            "overlap in wall time, so this is not a wall-time fraction."
        ),
        "stall": (
            "Sum of per-instruction stall cycles across decoded waves. It is not "
            "wall time and can overlap across waves."
        ),
        "category_share_denominator": (
            "Sum over decoded instruction records in the traced streams."
        ),
        "wave_state_share_denominator": (
            "Sum over per-wave state durations in the traced streams."
        ),
        "cache_hit_ratio": (
            "A cache hit ratio is not a bottleneck by itself; pair it with request "
            "volume, latency evidence and the workload's access pattern."
        ),
        "vgpr_count": (
            "A static VGPR count does not prove an occupancy limit; register "
            "allocation granularity, wave limits and runtime occupancy are separate."
        ),
    }

    timestamp_validation = {
        "queue_submit_window_ns": submit_summary.get("gpu_duration_ns"),
        "queue_submit_window_ticks": submit_summary.get("gpu_duration_ticks"),
        "timestamp_frequency_hz": timestamp_frequency,
        "spm_span_ns": (spm.get("timestamps") or {}).get("span_ns"),
        "spm_span_ticks": (spm.get("timestamps") or {}).get("span_ticks"),
        "spm_covers_submit": (spm.get("coverage") or {}).get("submit_overlap_fraction"),
        "sqtt_realtime_clock_span_ticks": [
            stream.get("realtime_clock_span_ticks")
            for stream in ((sqtt.get("native_decode") or {}).get("streams") or [])
        ],
        "sqtt_realtime_clock_frequency_hz": [
            stream.get("realtime_clock_frequency_hz")
            for stream in ((sqtt.get("native_decode") or {}).get("streams") or [])
        ],
        "sqtt_sclk_span_cycles": [
            stream.get("realtime_span_cycles")
            for stream in ((sqtt.get("native_decode") or {}).get("streams") or [])
        ],
        "asic_sclk_hz": (sqtt.get("clock_context") or {}).get(
            "asic_trace_shader_core_clock_hz"
        ),
        "spm_effective_sclk_hz": (sqtt.get("clock_context") or {}).get(
            "spm_effective_sclk_hz"
        ),
        "conclusion": (
            "Queue and SPM timestamps use the ASIC GPU timestamp frequency; the "
            "submit window and SPM span are directly comparable. SQTT realtime-clock "
            "ticks are reported without a proven frequency when RT_FREQUENCY is 0. "
            "Do not convert a shader-clock span to frame time using the ASIC_INFO "
            "trace clock alone."
        ),
    }

    return {
        "report_kind": "rgp_trace_quality",
        "file": report.get("file"),
        "size_bytes": report.get("size_bytes"),
        "metric_definitions": metric_definitions,
        "timestamp_validation": timestamp_validation,
        "header": {
            "magic_hex": report.get("header", {}).get("magic_hex"),
            "valid_magic": report.get("header", {}).get("valid_magic"),
            "version_major": report.get("header", {}).get("version_major"),
            "version_minor": report.get("header", {}).get("version_minor"),
            "captured_at": report.get("header", {}).get("timestamp"),
        },
        "chunk_inventory": [
            {
                "type": chunk.get("type_name"),
                "index": chunk.get("index"),
                "major_version": chunk.get("major_version"),
                "minor_version": chunk.get("minor_version"),
                "offset": chunk.get("offset"),
                "size_in_bytes": chunk.get("size_in_bytes"),
                "truncated": chunk.get("truncated", False),
            }
            for chunk in report.get("chunks", [])
        ],
        "chunk_issues": report.get("chunk_issues", []),
        "asic": {
            "gpu_name": asic.get("gpu_name"),
            "gfxip_name": asic.get("gfxip_name"),
            "gpu_type": asic.get("gpu_type_name"),
            "device_id": asic.get("device_id"),
            "device_revision_id": asic.get("device_revision_id"),
            "shader_engines": asic.get("shader_engines"),
            "active_shader_engines": asic.get("active_shader_engines"),
            "active_shader_engine_count": asic.get("active_shader_engine_count"),
            "active_compute_unit_count": asic.get("active_compute_unit_count"),
            "compute_unit_count": asic.get("compute_unit_count"),
            "trace_shader_core_clock_hz": asic.get("trace_shader_core_clock_hz"),
            "max_shader_core_clock_hz": asic.get("max_shader_core_clock_hz"),
            "gpu_timestamp_frequency_hz": asic.get("gpu_timestamp_frequency_hz"),
            "vram_size_bytes": asic.get("vram_size_bytes"),
            "l2_cache_size_bytes": asic.get("l2_cache_size_bytes"),
            "lds_size_bytes": asic.get("lds_size_bytes"),
            "truncated": asic.get("truncated"),
        },
        "api": {
            "api_type": api.get("api_type_name"),
            "api_version": f"{api.get('api_major_version')}.{api.get('api_minor_version')}",
            "profiling_mode": api.get("profiling_mode_name"),
            "instruction_trace_mode": api.get("instruction_trace_mode_name"),
            "instruction_trace_shader_engine_mask": api.get(
                "instruction_trace_shader_engine_mask"
            ),
        },
        "submit": submit_summary,
        "sqtt": sqtt,
        "spm": spm,
        "markers": markers,
        "code_objects": stages,
        "scope_notes": scope_notes,
        "warnings": warnings,
    }


def render_trace_quality(payload: dict[str, Any]) -> str:
    lines = ["trace_quality:"]
    header = payload.get("header") or {}
    lines.append(
        f"  file: {payload.get('file')} size={payload.get('size_bytes')} "
        f"version={header.get('version_major')}.{header.get('version_minor')}"
    )
    asic = payload.get("asic") or {}
    lines.append(
        "  asic: "
        f"{asic.get('gpu_name')} {asic.get('gfxip_name')} "
        f"active_se={asic.get('active_shader_engine_count')} "
        f"active_cus={asic.get('active_compute_unit_count')} "
        f"sclk={asic.get('trace_shader_core_clock_hz')} "
        f"timestamp_freq={asic.get('gpu_timestamp_frequency_hz')}"
    )
    api = payload.get("api") or {}
    lines.append(
        f"  api: {api.get('api_type')} {api.get('api_version')} "
        f"profiling={api.get('profiling_mode')} trace={api.get('instruction_trace_mode')}"
    )
    submit = payload.get("submit") or {}
    boundary = submit.get("frame_boundary_evidence") or {}
    lines.append(
        "  submit: "
        f"{submit.get('classification')} ({submit.get('classification_kind')}) "
        f"gpu_ns={submit.get('gpu_duration_ns')} "
        f"frame_index={submit.get('frame_index')} code_objects={submit.get('code_object_count')} "
        f"present_event={boundary.get('has_present_event')} "
        f"present_frames={boundary.get('present_frame_indices')} "
        f"present_matches_submit={boundary.get('present_frame_matches_submit')}"
    )
    validation = payload.get("timestamp_validation") or {}
    if validation:
        lines.append(
            "  timestamp_validation: "
            f"queue_ns={validation.get('queue_submit_window_ns')} "
            f"spm_ns={validation.get('spm_span_ns')} "
            f"spm_covers_submit={validation.get('spm_covers_submit')} "
            f"sqtt_rt_clock_ticks={validation.get('sqtt_realtime_clock_span_ticks')} "
            f"sqtt_sclk_cycles={validation.get('sqtt_sclk_span_cycles')} "
            f"asic_sclk_hz={validation.get('asic_sclk_hz')} "
            f"spm_effective_sclk_hz={validation.get('spm_effective_sclk_hz')}"
        )

    lines.append("  chunk_inventory:")
    for chunk in payload.get("chunk_inventory", []):
        lines.append(
            f"    {chunk.get('type')}#{chunk.get('index')} "
            f"v{chunk.get('major_version')}.{chunk.get('minor_version')} "
            f"size={chunk.get('size_in_bytes')} truncated={chunk.get('truncated')}"
        )

    sqtt = payload.get("sqtt") or {}
    lines.append(
        "  sqtt: "
        f"streams={sqtt.get('stream_count')} bytes={sqtt.get('total_bytes')} "
        f"version={sqtt.get('sqtt_version')} "
        f"traced_se={sqtt.get('traced_shader_engines')} "
        f"missing_se={sqtt.get('missing_active_shader_engines')}"
    )
    native = sqtt.get("native_decode") or {}
    lines.append(
        f"  sqtt_decode: status={native.get('status')} "
        f"instructions={native.get('total_instructions')} "
        f"waves={native.get('total_waves')} "
        f"code_object_load_failures={native.get('code_object_load_failures')}"
    )
    if native.get("instruction_count_semantics"):
        lines.append(f"  sqtt_instruction_semantics: {native.get('instruction_count_semantics')}")
    pc = native.get("pc_stitching") or {}
    if pc:
        lines.append(
            f"  sqtt_pc_stitching: status={pc.get('status')} evidence={pc.get('evidence')}"
        )
    engine_coverage = sqtt.get("engine_coverage") or {}
    if engine_coverage:
        lines.append(
            "  sqtt_engine_coverage: "
            f"status={engine_coverage.get('status')} "
            f"traced={engine_coverage.get('traced')} "
            f"active={engine_coverage.get('active')} "
            f"missing={engine_coverage.get('missing')}"
        )
    cu_coverage = sqtt.get("cu_wgp_coverage") or {}
    if cu_coverage:
        lines.append(
            "  sqtt_cu_wgp_coverage: "
            f"status={cu_coverage.get('status')} "
            f"compute_unit_indices={cu_coverage.get('compute_unit_indices')} "
            f"evidence={cu_coverage.get('evidence')}"
        )
    clock = sqtt.get("clock_context") or {}
    if clock:
        lines.append(
            "  sqtt_clock_context: "
            f"asic_sclk_hz={clock.get('asic_trace_shader_core_clock_hz')} "
            f"spm_effective_sclk_hz={clock.get('spm_effective_sclk_hz')}"
        )
    for stream in (native.get("streams") or [])[:5]:
        lines.append(
            f"    se={stream.get('shader_engine_index')} "
            f"cu={stream.get('compute_unit_index')} "
            f"rt_cycles={stream.get('realtime_span_cycles')} "
            f"rt_clock_ticks={stream.get('realtime_clock_span_ticks')} "
            f"rt_ns_asic={stream.get('realtime_span_ns_if_asic_clock')} "
            f"rt_ns_eff={stream.get('realtime_span_ns_if_effective_sclk')}"
        )
    category_mix = native.get("category_mix") or {}
    if category_mix:
        ordered = sorted(
            category_mix.items(),
            key=lambda item: item[1].get("count") or 0,
            reverse=True,
        )
        lines.append("  sqtt_category_mix:")
        for name, item in ordered:
            lines.append(
                f"    {name}: count={item.get('count')} "
                f"count_share={item.get('count_share')} "
                f"duration_share={item.get('duration_share')} "
                f"stall_share={item.get('stall_share')}"
            )
    wave_state_mix = native.get("wave_state_mix") or {}
    if wave_state_mix:
        lines.append(
            "  sqtt_wave_state_mix: "
            + ", ".join(
                f"{name}={item.get('share')}"
                for name, item in sorted(
                    wave_state_mix.items(),
                    key=lambda item: item[1].get("duration") or 0,
                    reverse=True,
                )
            )
        )

    spm = payload.get("spm") or {}
    lines.append(
        "  spm: "
        f"status={spm.get('status')} raw={spm.get('raw_present')} "
        f"derived={spm.get('derived_present')} "
        f"samples={(spm.get('timestamps') or {}).get('count')} "
        f"interval_sclk={spm.get('sampling_interval_sclk')} "
        f"scope={spm.get('scope')} "
        f"timestamps_valid_for_rates={spm.get('timestamps_valid_for_rates')}"
    )
    coverage = spm.get("coverage") or {}
    lines.append(
        "  spm_coverage: "
        f"submit_overlap_fraction={coverage.get('submit_overlap_fraction')} "
        f"spm_span_ticks={coverage.get('spm_span_ticks')}"
    )
    for counter in spm.get("counters", []):
        stats = counter.get("stats") or {}
        def _fmt(value: Any) -> str:
            if isinstance(value, (int, float)):
                return f"{value:.4g}"
            return "n/a"

        flags = []
        if counter.get("all_zero"):
            flags.append("all_zero")
        if counter.get("constant"):
            flags.append("constant")
        if stats.get("non_finite_count"):
            flags.append(f"non_finite={stats.get('non_finite_count')}")
        rate = ""
        if counter.get("rate_unit"):
            rate = (
                f" rate_mean={_fmt(counter.get('rate_mean'))} {counter.get('rate_unit')}"
                f" rate_method={counter.get('rate_method')}"
                f" rate_validity={counter.get('rate_validity')}"
            )
        trimmed = ""
        if stats.get("trimmed_mean") is not None and stats.get("trimmed_from_index") is not None:
            trimmed = (
                f" trimmed_mean={_fmt(stats.get('trimmed_mean'))}"
                f" trimmed_from_index={stats.get('trimmed_from_index')}"
                f" trimmed_count={stats.get('trimmed_count')}"
            )
        lines.append(
            f"    counter {counter.get('name')} [{counter.get('unit')}] "
            f"samples={stats.get('sample_count')} mean={_fmt(stats.get('mean'))} "
            f"min={_fmt(stats.get('min'))} max={_fmt(stats.get('max'))} "
            f"flags={','.join(flags) if flags else 'none'}"
            f"{trimmed}{rate}"
        )
    for item in spm.get("unusable_counters", []):
        lines.append(
            f"    unusable[{item.get('category')}] {item.get('name')}: {item.get('reason')}"
        )
    for note in spm.get("notes", []):
        lines.append(f"    spm_note: {note}")

    markers = payload.get("markers") or {}
    lines.append(
        "  markers: "
        f"barriers={markers.get('barrier_markers')} "
        f"barrier_spans={markers.get('barrier_spans')} "
        f"bind_pipeline={markers.get('bind_pipeline_markers')} "
        f"cb_spans={markers.get('command_buffer_spans')} "
        f"timestamps_available={markers.get('timestamps_available')}"
    )
    pso = markers.get("pso_resolution") or {}
    if pso:
        lines.append(
            "  pso_resolution: "
            f"code_objects={pso.get('code_object_records')} "
            f"psos={pso.get('pso_records')} "
            f"loader_loads={pso.get('loader_load_records')} "
            f"resolved={pso.get('resolved_entries')} "
            f"partially_resolved={pso.get('partially_resolved_entries')} "
            f"unresolved={pso.get('unresolved_entries')}"
        )
        ambiguous = pso.get("ambiguous_entries") or []
        if ambiguous:
            lines.append(
                "  pso_ambiguous: "
                + ", ".join(
                    f"co[{item.get('code_object_index')}] matches={item.get('loader_match_count')} "
                    f"reasons={item.get('reasons')}"
                    for item in ambiguous
                )
            )
    code_objects = payload.get("code_objects") or {}
    lines.append(
        "  code_objects: "
        f"metadata_ok={code_objects.get('metadata_ok_count')} "
        f"graphics_pipelines={code_objects.get('graphics_pipeline_count')} "
        f"compute_pipelines={code_objects.get('compute_pipeline_count')} "
        f"stages={code_objects.get('stage_histogram')} "
        f"unique_hashes={code_objects.get('unique_api_shader_hashes_by_stage')} "
        f"unique_gs_ps_pairs={code_objects.get('unique_graphics_pipeline_pairs')}"
    )
    if code_objects.get("inventory_semantics"):
        lines.append(f"  code_objects_inventory_semantics: {code_objects.get('inventory_semantics')}")
    for row in (code_objects.get("per_stage_resources") or [])[:8]:
        lines.append(
            f"    co[{row.get('code_object_index')}] {row.get('hardware_stage')} "
            f"api={row.get('api_stage')} entry={row.get('entry_point')} "
            f"vgpr={row.get('vgpr_count')} sgpr={row.get('sgpr_count')} "
            f"lds={row.get('lds_size')} scratch={row.get('scratch_memory_size')}"
        )

    lines.append("  scope:")
    for note in payload.get("scope_notes", []):
        lines.append(f"    - {note}")
    if payload.get("warnings"):
        lines.append("  warnings:")
        for warning in payload["warnings"]:
            lines.append(f"    - {warning}")
    return "\n".join(lines)
