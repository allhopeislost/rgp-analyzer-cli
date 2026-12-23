from __future__ import annotations

import math
import unittest

from rgp_analyzer_cli.spm import (
    parse_derived_spm_db_chunk,
    parse_spm_db_chunk,
    summarize_spm,
    summarize_values,
)

from .fixtures import (
    build_derived_spm_chunk,
    build_metadata_note_document,
    build_raw_spm_chunk,
)


def _derived_chunk_dict(blob: bytes, *, major_version: int = 0, offset: int = 0) -> dict:
    return {
        "offset": offset,
        "size_in_bytes": len(blob),
        "type_name": "DERIVED_SPM_DB",
        "index": 0,
        "major_version": major_version,
        "minor_version": 0,
    }


def _raw_chunk_dict(blob: bytes, *, major_version: int = 2, offset: int = 0) -> dict:
    return {
        "offset": offset,
        "size_in_bytes": len(blob),
        "type_name": "SPM_DB",
        "index": 0,
        "major_version": major_version,
        "minor_version": 0,
    }


def _basic_chunk() -> bytes:
    return build_derived_spm_chunk(
        timestamps=[100, 300, 500],
        groups=[{"name": "Cache", "counter_ids": [0]}],
        counters=[
            {
                "name": "L2 cache hit",
                "description": "hit percentage",
                "usage_type": 1,
                "component_ids": [0, 1],
                "values": [10.0, 20.0, 30.0],
            }
        ],
        components=[
            {"name": "Requests", "usage_type": 5, "values": [100, 100, 100]},
            {"name": "Hits", "usage_type": 5, "values": [10, 20, 30]},
        ],
    )


def _report_with_derived(parsed: dict, *, asic: dict | None = None, metadata: bool = False) -> dict:
    report: dict = {
        "spm": {"raw_chunks": [], "derived_chunks": [parsed]},
        "asic_info": asic
        or {
            "gpu_timestamp_frequency_hz": 100_000_000,
            "trace_shader_core_clock_hz": 1_000_000_000,
        },
    }
    if metadata:
        document = build_metadata_note_document()
        prefix = b"\x00" * 16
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
        report["_blob"] = prefix + document
        report["code_object_databases"] = [{"records": [record]}]
    return report


class DerivedSpmTests(unittest.TestCase):
    def test_valid_chunk(self) -> None:
        blob = _basic_chunk()
        parsed = parse_derived_spm_db_chunk(
            blob, _derived_chunk_dict(blob), timestamp_frequency_hz=100_000_000
        )
        self.assertEqual(parsed["status"], "ok")
        self.assertEqual(parsed["num_timestamps"], 3)
        self.assertEqual(parsed["timestamps"]["count"], 3)
        self.assertEqual(parsed["timestamps"]["median_delta_ticks"], 200.0)
        self.assertEqual(parsed["timestamps"]["median_delta_ns"], 2000.0)
        self.assertTrue(parsed["timestamps"]["valid_for_rates"])
        self.assertEqual(parsed["counters"][0]["name"], "L2 cache hit")
        self.assertEqual(parsed["counters"][0]["unit"], "percent")
        self.assertEqual(parsed["counters"][0]["group"], "Cache")
        stats = parsed["counters"][0]["stats"]
        self.assertEqual(stats["mean"], 20.0)
        self.assertEqual(stats["mean_kind"], "arithmetic_sample_mean")
        self.assertEqual(stats["collection_status"], "unknown")
        self.assertFalse(stats["all_zero"])
        self.assertEqual(parsed["counters"][0]["components"][1]["name"], "Hits")
        self.assertEqual(parsed["trailing_bytes"], 0)
        self.assertEqual(parsed["issues"], [])

    def test_unsupported_derived_major_fails_closed(self) -> None:
        blob = _basic_chunk()
        parsed = parse_derived_spm_db_chunk(
            blob, _derived_chunk_dict(blob, major_version=1)
        )
        self.assertEqual(parsed["status"], "unsupported_version")
        self.assertEqual(parsed["counters"], [])
        self.assertIsNone(parsed["timestamps"])
        self.assertTrue(any("not supported" in issue for issue in parsed["issues"]))
        summary = summarize_spm(_report_with_derived(parsed))
        self.assertEqual(summary["status"], "derived_unsupported_version")
        self.assertEqual(summary["counters"], [])

    def test_negative_chunk_offset_is_invalid(self) -> None:
        blob = _basic_chunk()
        parsed = parse_derived_spm_db_chunk(blob, _derived_chunk_dict(blob, offset=-1))
        self.assertEqual(parsed["status"], "invalid")
        self.assertTrue(any("invalid chunk bounds" in issue for issue in parsed["issues"]))

    def test_name_offset_into_descriptor_header_is_invalid(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[100, 200],
            groups=[{"name": "Cache", "counter_ids": []}],
            counters=[],
            components=[],
            corrupt_group_name_offset=0,
        )
        parsed = parse_derived_spm_db_chunk(blob, _derived_chunk_dict(blob))
        self.assertEqual(parsed["status"], "invalid")
        self.assertTrue(any("name_offset" in issue for issue in parsed["issues"]))

    def test_group_counter_id_out_of_range_is_invalid(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[100, 200],
            groups=[{"name": "Cache", "counter_ids": [5]}],
            counters=[
                {
                    "name": "L2 cache hit",
                    "description": "",
                    "usage_type": 1,
                    "component_ids": [],
                    "values": [1.0, 2.0],
                }
            ],
            components=[],
        )
        parsed = parse_derived_spm_db_chunk(blob, _derived_chunk_dict(blob))
        self.assertEqual(parsed["status"], "invalid")
        self.assertTrue(any("references counter id 5" in issue for issue in parsed["issues"]))

    def test_component_id_out_of_range_is_invalid(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[100, 200],
            groups=[{"name": "Cache", "counter_ids": [0]}],
            counters=[
                {
                    "name": "L2 cache hit",
                    "description": "",
                    "usage_type": 1,
                    "component_ids": [5],
                    "values": [1.0, 2.0],
                }
            ],
            components=[{"name": "Requests", "usage_type": 5, "values": [1, 2]}],
        )
        parsed = parse_derived_spm_db_chunk(blob, _derived_chunk_dict(blob))
        self.assertEqual(parsed["status"], "invalid")
        self.assertTrue(any("references component id 5" in issue for issue in parsed["issues"]))

    def test_truncated_chunk_is_reported(self) -> None:
        blob = _basic_chunk()
        truncated = blob[:-24]
        parsed = parse_derived_spm_db_chunk(
            truncated, _derived_chunk_dict(blob), timestamp_frequency_hz=100_000_000
        )
        self.assertEqual(parsed["status"], "truncated")
        self.assertTrue(parsed["truncated"])
        self.assertTrue(parsed["issues"])

    def test_truncated_header_does_not_crash_summary(self) -> None:
        blob = _basic_chunk()[:20]
        parsed = parse_derived_spm_db_chunk(blob, _derived_chunk_dict(_basic_chunk()))
        self.assertEqual(parsed["status"], "truncated")
        self.assertIsNone(parsed["timestamps"])
        summary = summarize_spm(_report_with_derived(parsed))
        self.assertEqual(summary["timestamps"], {})
        self.assertFalse(summary["timestamps_valid_for_rates"])
        self.assertFalse(summary["coverage"]["available"])

    def test_non_monotonic_timestamps_invalidate_rates(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[100, 300, 200],
            groups=[{"name": "Memory (bytes)", "counter_ids": [0]}],
            counters=[
                {
                    "name": "Fetch size",
                    "description": "",
                    "usage_type": 4,
                    "component_ids": [],
                    "values": [0.0, 100.0, 200.0],
                }
            ],
            components=[],
        )
        parsed = parse_derived_spm_db_chunk(
            blob, _derived_chunk_dict(blob), timestamp_frequency_hz=100_000_000
        )
        self.assertEqual(parsed["status"], "ok")
        self.assertFalse(parsed["timestamps"]["monotonic"])
        self.assertFalse(parsed["timestamps"]["valid_for_rates"])
        summary = summarize_spm(_report_with_derived(parsed))
        self.assertFalse(summary["timestamps_valid_for_rates"])
        self.assertFalse(summary["coverage"]["available"])
        counter = summary["counters"][0]
        self.assertNotEqual(counter["rate_validity"], "valid")
        self.assertIn("spm_timestamps_non_monotonic", summary["quality_flags"])

    def test_duplicate_timestamps_invalidate_rates(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[100, 100, 200],
            groups=[{"name": "Memory (bytes)", "counter_ids": [0]}],
            counters=[
                {
                    "name": "Fetch size",
                    "description": "",
                    "usage_type": 4,
                    "component_ids": [],
                    "values": [0.0, 100.0, 200.0],
                }
            ],
            components=[],
        )
        parsed = parse_derived_spm_db_chunk(
            blob, _derived_chunk_dict(blob), timestamp_frequency_hz=100_000_000
        )
        self.assertEqual(parsed["status"], "ok")
        self.assertEqual(parsed["timestamps"]["duplicate_count"], 1)
        self.assertFalse(parsed["timestamps"]["valid_for_rates"])
        summary = summarize_spm(_report_with_derived(parsed))
        self.assertIn("spm_timestamps_duplicate", summary["quality_flags"])
        self.assertFalse(summary["coverage"]["available"])

    def test_all_zero_counter_is_ambiguous_not_missing(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[100, 200],
            groups=[{"name": "LDS", "counter_ids": [0]}],
            counters=[
                {
                    "name": "LDS Bank Conflict",
                    "description": "",
                    "usage_type": 1,
                    "component_ids": [0],
                    "values": [0.0, 0.0],
                }
            ],
            components=[
                {"name": "LDS Busy Cycles", "usage_type": 2, "values": [0.0, 0.0]}
            ],
        )
        parsed = parse_derived_spm_db_chunk(blob, _derived_chunk_dict(blob))
        stats = parsed["counters"][0]["stats"]
        self.assertTrue(stats["all_zero"])
        self.assertTrue(stats["has_finite_samples"])
        self.assertEqual(stats["collection_status"], "unknown")
        summary = summarize_spm(_report_with_derived(parsed))
        self.assertEqual(summary["unusable_counters"][0]["category"], "ambiguous_zero")

    def test_constant_nonzero_is_valid(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[100, 200, 300],
            groups=[{"name": "Cache", "counter_ids": [0]}],
            counters=[
                {
                    "name": "L2 cache hit",
                    "description": "",
                    "usage_type": 1,
                    "component_ids": [],
                    "values": [5.0, 5.0, 5.0],
                }
            ],
            components=[],
        )
        parsed = parse_derived_spm_db_chunk(blob, _derived_chunk_dict(blob))
        stats = parsed["counters"][0]["stats"]
        self.assertTrue(stats["constant"])
        self.assertFalse(stats["all_zero"])
        summary = summarize_spm(_report_with_derived(parsed))
        self.assertEqual(summary["unusable_counters"], [])
        self.assertTrue(summary["counters"][0]["constant"])

    def test_non_finite_samples_are_visible_and_rates_partial(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[100, 200, 300],
            groups=[{"name": "Memory (bytes)", "counter_ids": [0]}],
            counters=[
                {
                    "name": "Fetch size",
                    "description": "",
                    "usage_type": 4,
                    "component_ids": [],
                    "values": [0.0, float("nan"), 200.0],
                }
            ],
            components=[],
        )
        parsed = parse_derived_spm_db_chunk(
            blob, _derived_chunk_dict(blob), timestamp_frequency_hz=100_000_000
        )
        stats = parsed["counters"][0]["stats"]
        self.assertEqual(stats["non_finite_count"], 1)
        summary = summarize_spm(_report_with_derived(parsed))
        counter = summary["counters"][0]
        self.assertEqual(counter["stats"]["non_finite_count"], 1)
        self.assertEqual(counter["rate_validity"], "partial_non_finite")
        self.assertIn("spm_non_finite_samples", summary["quality_flags"])

    def test_rate_uses_per_interval_timestamps(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[0, 100, 300],
            groups=[{"name": "Memory (bytes)", "counter_ids": [0]}],
            counters=[
                {
                    "name": "Fetch size",
                    "description": "",
                    "usage_type": 4,
                    "component_ids": [],
                    "values": [0.0, 100.0, 200.0],
                }
            ],
            components=[],
        )
        parsed = parse_derived_spm_db_chunk(
            blob, _derived_chunk_dict(blob), timestamp_frequency_hz=100_000_000
        )
        summary = summarize_spm(_report_with_derived(parsed))
        counter = summary["counters"][0]
        self.assertEqual(counter["rate_method"], "per_interval_value_and_actual_timestamp_delta")
        self.assertEqual(counter["rate_validity"], "valid")
        self.assertEqual(counter["rate_interval_count"], 2)
        self.assertAlmostEqual(counter["rate_mean"], 100_000_000.0)
        self.assertAlmostEqual(counter["rate_total"], 100_000_000.0)
        self.assertTrue(counter["rate_first_sample_excluded"])


class RawSpmTests(unittest.TestCase):
    def test_valid_raw_chunk(self) -> None:
        blob = build_raw_spm_chunk(
            timestamps=[100, 200, 300],
            counters=[
                {"gpu_block": 7, "instance": 0, "event_index": 0x11D, "values": [1, 2, 3]},
                {"gpu_block": 8, "instance": 1, "event_index": 5, "values": [0, 0, 4]},
            ],
        )
        parsed = parse_spm_db_chunk(
            blob, _raw_chunk_dict(blob), timestamp_frequency_hz=100_000_000
        )
        self.assertEqual(parsed["status"], "ok")
        self.assertEqual(parsed["num_timestamps"], 3)
        self.assertEqual(parsed["counters"][0]["gpu_block"], 7)
        self.assertEqual(parsed["counters"][0]["event_index"], 0x11D)
        self.assertEqual(parsed["counters"][0]["stats"]["mean"], 2.0)
        self.assertEqual(parsed["counters"][1]["stats"]["max"], 4.0)

    def test_unsupported_raw_major_fails_closed(self) -> None:
        blob = build_raw_spm_chunk(
            timestamps=[100, 200],
            counters=[{"values": [1, 2]}],
        )
        parsed = parse_spm_db_chunk(blob, _raw_chunk_dict(blob, major_version=3))
        self.assertEqual(parsed["status"], "unsupported_version")
        self.assertEqual(parsed["counters"], [])

    def test_truncated_raw_values(self) -> None:
        blob = build_raw_spm_chunk(
            timestamps=[100, 200, 300],
            counters=[{"values": [1, 2, 3]}],
            truncate_values=True,
        )
        parsed = parse_spm_db_chunk(blob, _raw_chunk_dict(blob))
        self.assertIn(parsed["status"], {"truncated", "invalid"})
        self.assertTrue(parsed["issues"])


class SummaryTests(unittest.TestCase):
    def test_summarize_values_handles_empty_and_non_finite(self) -> None:
        empty = summarize_values([])
        self.assertFalse(empty["has_finite_samples"])
        self.assertFalse(empty["all_zero"])
        self.assertEqual(empty["collection_status"], "unknown")
        mixed = summarize_values([0.0, float("nan"), 2.0])
        self.assertEqual(mixed["sample_count"], 3)
        self.assertEqual(mixed["finite_count"], 2)
        self.assertEqual(mixed["non_finite_count"], 1)
        self.assertEqual(mixed["first_nonzero_index"], 2)
        self.assertFalse(mixed["all_zero"])

    def test_missing_spm_is_explicit(self) -> None:
        summary = summarize_spm({"spm": {"raw_chunks": [], "derived_chunks": []}})
        self.assertEqual(summary["status"], "missing")
        self.assertFalse(summary["raw_present"])
        self.assertFalse(summary["derived_present"])
        self.assertTrue(any("Raw SPM_DB is absent" in note for note in summary["notes"]))

    def test_lds_zero_is_ambiguous_not_source_missing(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[100, 200],
            groups=[{"name": "LDS", "counter_ids": [0]}],
            counters=[
                {
                    "name": "LDS Bank Conflict",
                    "description": "",
                    "usage_type": 1,
                    "component_ids": [0, 1],
                    "values": [0.0, 0.0],
                }
            ],
            components=[
                {"name": "Gpu Busy Cycles", "usage_type": 2, "values": [100.0, 100.0]},
                {"name": "LDS Busy Cycles", "usage_type": 2, "values": [0.0, 0.0]},
            ],
        )
        parsed = parse_derived_spm_db_chunk(blob, _derived_chunk_dict(blob))
        summary = summarize_spm(_report_with_derived(parsed))
        self.assertEqual(summary["unusable_counters"][0]["category"], "ambiguous_zero")
        self.assertNotEqual(summary["unusable_counters"][0]["category"], "source_missing")

    def test_ray_zero_is_ambiguous_without_static_rt_evidence(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[100, 200],
            groups=[{"name": "Ray tracing", "counter_ids": [0]}],
            counters=[
                {
                    "name": "Ray-box tests",
                    "description": "",
                    "usage_type": 5,
                    "component_ids": [],
                    "values": [0.0, 0.0],
                }
            ],
            components=[],
        )
        parsed = parse_derived_spm_db_chunk(blob, _derived_chunk_dict(blob))
        summary = summarize_spm(_report_with_derived(parsed))
        self.assertEqual(summary["unusable_counters"][0]["category"], "ambiguous_zero")

    def test_ray_zero_is_not_applicable_only_with_independent_evidence(self) -> None:
        blob = build_derived_spm_chunk(
            timestamps=[100, 200],
            groups=[{"name": "Ray tracing", "counter_ids": [0]}],
            counters=[
                {
                    "name": "Ray-box tests",
                    "description": "",
                    "usage_type": 5,
                    "component_ids": [],
                    "values": [0.0, 0.0],
                }
            ],
            components=[],
        )
        parsed = parse_derived_spm_db_chunk(blob, _derived_chunk_dict(blob))
        summary = summarize_spm(_report_with_derived(parsed, metadata=True))
        # Zero RT stages in metadata is not proof: rayQuery can live in
        # fragment/compute shaders. Without independent evidence this stays
        # ambiguous.
        self.assertEqual(summary["unusable_counters"][0]["category"], "ambiguous_zero")
        self.assertEqual(summary["unusable_counters"][0]["applicability"], "unknown")
        self.assertIn("rayQuery", summary["unusable_counters"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
