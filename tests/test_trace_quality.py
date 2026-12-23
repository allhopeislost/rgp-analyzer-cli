from __future__ import annotations

import json
import unittest

from rgp_analyzer_cli.spm import parse_derived_spm_db_chunk
from rgp_analyzer_cli.trace_quality import _classify_submit, build_trace_quality

from .fixtures import build_derived_spm_chunk, build_metadata_note_document


def _derived_chunk() -> dict:
    blob = build_derived_spm_chunk(
        timestamps=[1_000, 1_200, 1_400, 1_600],
        groups=[
            {"name": "Cache", "counter_ids": [0]},
            {"name": "LDS", "counter_ids": [1]},
        ],
        counters=[
            {
                "name": "L2 cache hit",
                "description": "",
                "usage_type": 1,
                "component_ids": [],
                "values": [10.0, 20.0, 30.0, 40.0],
            },
            {
                "name": "LDS Bank Conflict",
                "description": "",
                "usage_type": 1,
                "component_ids": [0, 1],
                "values": [0.0, 0.0, 0.0, 0.0],
            },
        ],
        components=[
            {"name": "Gpu Busy Cycles", "usage_type": 2, "values": [100.0] * 4},
            {"name": "LDS Busy Cycles", "usage_type": 2, "values": [0.0] * 4},
        ],
    )
    chunk = {
        "offset": 0,
        "size_in_bytes": len(blob),
        "type_name": "DERIVED_SPM_DB",
        "index": 0,
        "major_version": 0,
        "minor_version": 0,
    }
    return parse_derived_spm_db_chunk(blob, chunk, timestamp_frequency_hz=100_000_000)


def _report(*, with_present: bool = False) -> dict:
    document = build_metadata_note_document()
    prefix = b"\x00" * 16
    blob = prefix + document
    record = {
        "index": 0,
        "payload_offset": len(prefix),
        "payload_size": len(document),
        "elf": {
            "valid_elf": True,
            "notes": [
                {
                    "name": "AMDGPU",
                    "type": 32,
                    "desc_size": len(document),
                    "desc_offset": 0,
                }
            ],
        },
    }
    return {
        "file": "synthetic.rgp",
        "size_bytes": 4096,
        "header": {
            "magic_hex": "0x50303042",
            "valid_magic": True,
            "version_major": 1,
            "version_minor": 6,
            "timestamp": {"year": 2026, "month": 11, "day": 15, "hour": 12, "minute": 0, "second": 0},
        },
        "chunks": [
            {
                "type_name": "ASIC_INFO",
                "index": 0,
                "major_version": 0,
                "minor_version": 5,
                "offset": 56,
                "size_in_bytes": 768,
                "truncated": False,
            },
            {
                "type_name": "DERIVED_SPM_DB",
                "index": 0,
                "major_version": 0,
                "minor_version": 0,
                "offset": 824,
                "size_in_bytes": 1024,
                "truncated": False,
            },
        ],
        "chunk_issues": [],
        "asic_info": {
            "gpu_name": "NAVI31",
            "gfxip_name": "GFXIP_11_0",
            "gpu_type_name": "DISCRETE",
            "shader_engines": 6,
            "active_shader_engines": [1, 2, 3, 4, 5],
            "active_shader_engine_count": 5,
            "active_compute_unit_count": 80,
            "compute_unit_count": 96,
            "trace_shader_core_clock_hz": 1_964_000_000,
            "gpu_timestamp_frequency_hz": 100_000_000,
            "truncated": False,
        },
        "api_info": {
            "api_type_name": "VULKAN",
            "api_major_version": 0,
            "api_minor_version": 0,
            "profiling_mode_name": "PRESENT",
            "instruction_trace_mode_name": "FULL_FRAME",
            "instruction_trace_shader_engine_mask": 0xFFFFFFFF,
        },
        "queue_event_chunks": [
            {
                "queue_infos": [
                    {"queue_type_name": "UNIVERSAL", "engine_type_name": "UNIVERSAL"}
                ],
                "queue_events": [
                    {
                        "event_name": "CMDBUF_SUBMIT",
                        "gpu_duration": 100_000,
                        "frame_index": 0,
                        "submit_sub_index": 0,
                        "queue_info_index": 0,
                        "gpu_timestamp_0": 1_000,
                        "gpu_timestamp_1": 1_600,
                        "queue_type_name": "UNIVERSAL",
                        "engine_type_name": "UNIVERSAL",
                    }
                ]
                + (
                    [
                        {
                            "event_name": "PRESENT",
                            "gpu_duration": 0,
                            "frame_index": 0,
                            "submit_sub_index": 0,
                            "queue_info_index": 0,
                            "gpu_timestamp_0": 1_600,
                            "gpu_timestamp_1": 0,
                            "queue_type_name": "UNIVERSAL",
                            "engine_type_name": "UNIVERSAL",
                        }
                    ]
                    if with_present
                    else []
                ),
            }
        ],
        "sqtt_descs": [
            {"shader_engine_index": 1, "compute_unit_index": 0, "sqtt_version": 11},
            {"shader_engine_index": 2, "compute_unit_index": 0, "sqtt_version": 11},
        ],
        "sqtt_data_chunks": [{"size": 2_000_000}, {"size": 2_000_000}],
        "code_object_databases": [{"records": [record]}],
        "spm": {"raw_chunks": [], "derived_chunks": [_derived_chunk()]},
        "_blob": blob,
    }


class TraceQualityTests(unittest.TestCase):
    def test_main_frame_classification_heuristic(self) -> None:
        classified = _classify_submit(
            {"gpu_duration": 100_000, "frame_index": 0, "submit_sub_index": 0},
            code_object_count=32,
            sqtt_bytes=17_000_000,
            timestamp_frequency_hz=100_000_000,
            has_present_event=False,
            present_frame_indices=[],
        )
        self.assertEqual(classified["classification"], "main_frame_candidate")
        self.assertEqual(classified["classification_kind"], "heuristic_candidate")
        self.assertFalse(classified["frame_boundary_evidence"]["has_present_event"])

        driver_indexed = _classify_submit(
            {"gpu_duration": 100_000, "frame_index": 0, "submit_sub_index": 0},
            code_object_count=32,
            sqtt_bytes=17_000_000,
            timestamp_frequency_hz=100_000_000,
            has_present_event=True,
            present_frame_indices=[0],
        )
        self.assertEqual(driver_indexed["classification"], "driver_indexed_frame_candidate")

        startup = _classify_submit(
            {"gpu_duration": 1_000, "frame_index": 0, "submit_sub_index": 0},
            code_object_count=2,
            sqtt_bytes=10_000,
            timestamp_frequency_hz=100_000_000,
            has_present_event=False,
            present_frame_indices=[],
        )
        self.assertEqual(startup["classification"], "startup_or_upload_candidate")

    def test_main_frame_classification_and_spm_scope(self) -> None:
        payload = build_trace_quality(_report())
        self.assertEqual(payload["submit"]["classification"], "gpu_work_candidate")
        self.assertEqual(payload["submit"]["gpu_duration_ns"], 1_000_000.0)
        self.assertEqual(payload["spm"]["status"], "derived_present")
        self.assertFalse(payload["spm"]["raw_present"])
        self.assertEqual(payload["spm"]["scope"], "gpu_global")
        self.assertEqual(payload["spm"]["coverage"]["submit_overlap_fraction"], 1.0)
        self.assertTrue(any("do not identify a draw" in note for note in payload["scope_notes"]))
        self.assertTrue(any("WGP/SIMD subset" in note for note in payload["scope_notes"]))

    def test_missing_shader_engines_are_reported(self) -> None:
        payload = build_trace_quality(_report())
        self.assertEqual(payload["sqtt"]["missing_active_shader_engines"], [3, 4, 5])
        self.assertTrue(any("do not cover all active shader engines" in warning for warning in payload["warnings"]))

    def test_zero_lds_counter_is_ambiguous_not_measured(self) -> None:
        payload = build_trace_quality(_report())
        unusable = {item["name"]: item for item in payload["spm"]["unusable_counters"]}
        self.assertEqual(unusable["LDS Bank Conflict"]["category"], "ambiguous_zero")
        self.assertIn("cannot distinguish", unusable["LDS Bank Conflict"]["reason"])
        lds_counter = next(
            counter for counter in payload["spm"]["counters"] if counter["name"] == "LDS Bank Conflict"
        )
        self.assertTrue(lds_counter["all_zero"])
        self.assertEqual(lds_counter["collection_status"], "unknown")

    def test_stage_resources_are_per_stage(self) -> None:
        payload = build_trace_quality(_report())
        stages = payload["code_objects"]["stage_histogram"]
        self.assertEqual(stages, {"gs": 1, "ps": 1})
        rows = payload["code_objects"]["per_stage_resources"]
        self.assertEqual(rows[0]["hardware_stage"], "ps")
        self.assertEqual(rows[0]["vgpr_count"], 48)
        self.assertEqual(
            payload["code_objects"]["inventory_semantics"],
            "static loaded code objects; not proof that every pipeline executed in the frame",
        )

    def test_pc_stitching_status_is_evidence_based(self) -> None:
        unknown = build_trace_quality(_report())
        self.assertEqual(unknown["sqtt"]["native_decode"]["pc_stitching"]["status"], "unknown")

        unavailable = build_trace_quality(
            _report(),
            decode_payload={
                "status": "partial_decode",
                "code_object_count": 1,
                "code_object_load_failures": 1,
                "streams": [{"instructions": 10, "wave_records": 1, "hotspots": []}],
            },
        )
        self.assertEqual(
            unavailable["sqtt"]["native_decode"]["pc_stitching"]["status"], "unavailable"
        )

        validated = build_trace_quality(
            _report(),
            decode_payload={
                "status": "ok",
                "code_object_count": 1,
                "code_object_load_failures": 0,
                "streams": [
                    {
                        "instructions": 10,
                        "wave_records": 1,
                        "hotspots": [
                            {"code_object_id": 1, "address": 16, "hitcount": 1}
                        ],
                    }
                ],
                "pc_coverage": {
                    "observed_hotspot_instructions": 1,
                    "resolved_observed_instructions": 1,
                    "decoded_instructions": 10,
                    "omitted_instructions": 9,
                    "observed_hotspot_coverage_fraction": 1.0,
                    "resolved_fraction_of_decoded": 0.1,
                    "represented_instruction_fraction": 0.1,
                    "coverage_complete": False,
                },
            },
        )
        self.assertEqual(
            validated["sqtt"]["native_decode"]["pc_stitching"]["status"], "address_resolved"
        )

        unattributed = build_trace_quality(
            _report(),
            decode_payload={
                "status": "full_decode",
                "code_object_count": 1,
                "code_object_load_failures": 0,
                "streams": [
                    {
                        "instructions": 10,
                        "wave_records": 1,
                        "hotspots": [
                            {"code_object_id": 0, "address": 0x800000014300, "hitcount": 10}
                        ],
                    }
                ],
                "pc_coverage": {
                    "observed_hotspot_instructions": 10,
                    "resolved_observed_instructions": 0,
                    "decoded_instructions": 10,
                    "omitted_instructions": 0,
                    "observed_hotspot_coverage_fraction": 0.0,
                    "resolved_fraction_of_decoded": 0.0,
                    "represented_instruction_fraction": 1.0,
                    "coverage_complete": True,
                    "unresolved_reasons": {"unknown_absolute_address": 10},
                },
            },
        )
        self.assertEqual(
            unattributed["sqtt"]["native_decode"]["pc_stitching"]["status"], "unvalidated"
        )

    def test_cu_wgp_coverage_is_a_subset(self) -> None:
        payload = build_trace_quality(_report())
        coverage = payload["sqtt"]["cu_wgp_coverage"]
        self.assertEqual(coverage["status"], "subset")
        self.assertIn("WGP_SEL", coverage["evidence"])
        self.assertIn("SIMD_SEL", coverage["evidence"])
        self.assertEqual(coverage["compute_unit_indices"], [0, 0])

    def test_trace_quality_is_strict_json(self) -> None:
        payload = build_trace_quality(_report())
        json.dumps(payload, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
