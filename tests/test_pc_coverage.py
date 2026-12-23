from __future__ import annotations

import unittest

from rgp_analyzer_cli.pc_coverage import (
    PC_COVERAGE_SCHEMA_VERSION,
    PC_SENTINEL,
    classify_hotspot,
    summarize_pc_coverage,
)


ENTRIES = [
    {
        "load_id": 1,
        "load_addr": 0x1000,
        "load_size": 0x100,
        "text_vaddr": 0,
        "text_size": 0x100,
        "code_object_index": 7,
    },
    {
        "load_id": 2,
        "load_addr": 0x2000,
        "load_size": 0x40,
        "text_vaddr": 0,
        "text_size": 0x40,
        "code_object_index": 8,
    },
]
BY_ID = {entry["load_id"]: entry for entry in ENTRIES}


class ClassifyTests(unittest.TestCase):
    def test_relative_elf_vaddr_inside_text(self) -> None:
        item = classify_hotspot({"code_object_id": 1, "address": 0x40, "hitcount": 5}, BY_ID)
        self.assertEqual(item["status"], "resolved")
        self.assertEqual(item["reason"], "resolved")
        self.assertEqual(item["address_domain"], "elf_vaddr")
        self.assertEqual(item["relative_vaddr"], 0x40)
        self.assertEqual(item["code_object_index"], 7)
        self.assertEqual(item["bounds_source"], "text_section")

    def test_relative_zero_is_a_legitimate_code_start(self) -> None:
        item = classify_hotspot({"code_object_id": 1, "address": 0, "hitcount": 1}, BY_ID)
        self.assertEqual(item["status"], "resolved")
        self.assertEqual(item["relative_vaddr"], 0)

    def test_relative_address_at_text_end_is_unresolved(self) -> None:
        item = classify_hotspot({"code_object_id": 1, "address": 0x100, "hitcount": 1}, BY_ID)
        self.assertEqual(item["status"], "unresolved")
        self.assertEqual(item["reason"], "out_of_text_range")

    def test_relative_unaligned_address_is_unresolved(self) -> None:
        item = classify_hotspot({"code_object_id": 1, "address": 0x42, "hitcount": 1}, BY_ID)
        self.assertEqual(item["reason"], "unaligned_pc")

    def test_absolute_address_with_zero_id_resolves_via_load_base(self) -> None:
        item = classify_hotspot({"code_object_id": 0, "address": 0x1040, "hitcount": 3}, BY_ID)
        self.assertEqual(item["status"], "resolved")
        self.assertEqual(item["address_domain"], "absolute")
        self.assertEqual(item["relative_vaddr"], 0x40)
        self.assertEqual(item["code_object_index"], 7)

    def test_absolute_address_outside_text_is_unresolved(self) -> None:
        entries = [{
            "load_id": 1,
            "load_addr": 0x1000,
            "load_size": 0x100,
            "text_vaddr": 0,
            "text_size": 0x80,
            "code_object_index": 7,
        }]
        item = classify_hotspot(
            {"code_object_id": 0, "address": 0x10F0, "hitcount": 1},
            {1: entries[0]},
            all_entries=entries,
        )
        self.assertEqual(item["reason"], "outside_text")

    def test_absolute_address_unknown_is_unresolved(self) -> None:
        item = classify_hotspot({"code_object_id": 0, "address": 0x9000, "hitcount": 1}, BY_ID)
        self.assertEqual(item["reason"], "unknown_absolute_address")

    def test_sentinel_is_unresolved(self) -> None:
        item = classify_hotspot({"code_object_id": 0, "address": PC_SENTINEL, "hitcount": 9}, BY_ID)
        self.assertEqual(item["status"], "unresolved")
        self.assertEqual(item["reason"], "unattributed_sentinel")

    def test_zero_id_zero_address_is_explicitly_ambiguous(self) -> None:
        item = classify_hotspot({"code_object_id": 0, "address": 0, "hitcount": 9}, BY_ID)
        self.assertEqual(item["reason"], "zero_address_ambiguous")

    def test_unknown_load_id_is_unresolved(self) -> None:
        item = classify_hotspot({"code_object_id": 99, "address": 0x10, "hitcount": 2}, BY_ID)
        self.assertEqual(item["reason"], "unknown_load_id")

    def test_duplicate_load_id_is_explicitly_ambiguous(self) -> None:
        item = classify_hotspot(
            {"code_object_id": 1, "address": 0x10, "hitcount": 2},
            BY_ID,
            ambiguous_load_ids={1},
        )
        self.assertEqual(item["reason"], "ambiguous_load_id")

    def test_negative_counts_are_not_resolved(self) -> None:
        item = classify_hotspot(
            {"code_object_id": 1, "address": 0x40, "hitcount": -5, "total_duration": -1},
            BY_ID,
        )
        self.assertEqual(item["status"], "unresolved")
        self.assertEqual(item["reason"], "invalid_counts")
        self.assertEqual(item["hitcount"], 0)
        self.assertEqual(item["total_duration"], 0)

    def test_missing_fields_default_to_zero(self) -> None:
        item = classify_hotspot({}, BY_ID)
        self.assertEqual(item["code_object_id"], 0)
        self.assertEqual(item["address"], 0)
        self.assertEqual(item["status"], "unresolved")
        self.assertEqual(item["reason"], "zero_address_ambiguous")


class SummarizeTests(unittest.TestCase):
    def test_no_decode_result(self) -> None:
        summary = summarize_pc_coverage(None, ENTRIES)
        self.assertFalse(summary["available"])
        self.assertIsNone(summary["coverage_fraction"])
        self.assertEqual(summary["streams"], [])
        self.assertEqual(summary["schema_version"], PC_COVERAGE_SCHEMA_VERSION)

    def test_empty_streams(self) -> None:
        summary = summarize_pc_coverage({"streams": []}, ENTRIES)
        self.assertFalse(summary["available"])
        self.assertEqual(summary["reason"], "decoder returned no hotspots")

    def test_mixed_coverage_and_truncation(self) -> None:
        decode = {
            "hotspot_limit": 8,
            "streams": [
                {
                    "index": 0,
                    "shader_engine_index": 1,
                    "instructions": 300,
                    "hotspots": [
                        {"code_object_id": 1, "address": 0x10, "hitcount": 100, "total_duration": 10},
                        {"code_object_id": 0, "address": PC_SENTINEL, "hitcount": 200, "total_duration": 90},
                    ],
                }
            ],
        }
        summary = summarize_pc_coverage(decode, ENTRIES)
        self.assertTrue(summary["available"])
        self.assertEqual(summary["observed_hotspot_instructions"], 300)
        self.assertEqual(summary["resolved_observed_instructions"], 100)
        self.assertEqual(summary["unresolved_observed_instructions"], 200)
        self.assertEqual(summary["decoded_instructions"], 300)
        self.assertEqual(summary["omitted_instructions"], 0)
        self.assertTrue(summary["hotspot_representation_complete"])
        self.assertFalse(summary["coverage_complete"])
        self.assertAlmostEqual(summary["observed_hotspot_coverage_fraction"], 100 / 300)
        self.assertAlmostEqual(summary["resolved_fraction_of_decoded"], 100 / 300)
        self.assertAlmostEqual(summary["represented_instruction_fraction"], 1.0)
        self.assertAlmostEqual(summary["coverage_fraction"], 100 / 300)
        self.assertAlmostEqual(summary["resolved_duration_fraction"], 10 / 100)
        self.assertEqual(summary["resolved_code_object_ids"], [1])
        self.assertEqual(summary["unresolved_reasons"], {"resolved": 100, "unattributed_sentinel": 200})
        self.assertEqual(len(summary["streams"]), 1)
        self.assertEqual(summary["streams"][0]["reasons"]["unattributed_sentinel"], 200)

    def test_top_n_hotspots_do_not_claim_full_stream_coverage(self) -> None:
        decode = {
            "hotspot_limit": 8,
            "streams": [
                {
                    "index": 0,
                    "instructions": 1000,
                    "hotspots": [
                        {"code_object_id": 1, "address": 0x10, "hitcount": 100, "total_duration": 10},
                    ],
                }
            ],
        }
        summary = summarize_pc_coverage(decode, ENTRIES)
        self.assertEqual(summary["observed_hotspot_instructions"], 100)
        self.assertEqual(summary["decoded_instructions"], 1000)
        self.assertEqual(summary["omitted_instructions"], 900)
        self.assertTrue(summary["hotspot_truncated"])
        self.assertFalse(summary["hotspot_representation_complete"])
        self.assertFalse(summary["coverage_complete"])
        self.assertAlmostEqual(summary["observed_hotspot_coverage_fraction"], 1.0)
        self.assertAlmostEqual(summary["resolved_fraction_of_decoded"], 0.1)
        self.assertAlmostEqual(summary["represented_instruction_fraction"], 0.1)

    def test_no_hotspots_but_instructions_decoded(self) -> None:
        decode = {"streams": [{"index": 0, "instructions": 42, "hotspots": []}]}
        summary = summarize_pc_coverage(decode, ENTRIES)
        self.assertFalse(summary["available"])
        self.assertEqual(summary["decoded_instructions"], 42)
        self.assertEqual(summary["omitted_instructions"], 42)
        self.assertFalse(summary["hotspot_representation_complete"])
        self.assertFalse(summary["coverage_complete"])

    def test_duplicate_load_ids_are_ambiguous_not_last_wins(self) -> None:
        entries = ENTRIES + [
            {
                "load_id": 1,
                "load_addr": 0x3000,
                "load_size": 0x10,
                "text_vaddr": 0,
                "text_size": 0x10,
                "code_object_index": 9,
            }
        ]
        summary = summarize_pc_coverage(
            {"streams": [{"index": 0, "instructions": 1, "hotspots": [
                {"code_object_id": 1, "address": 0x4, "hitcount": 1}
            ]}]},
            entries,
        )
        self.assertEqual(summary["ambiguous_load_ids"], [1])
        self.assertEqual(summary["resolved_observed_instructions"], 0)
        self.assertEqual(summary["unresolved_reasons"], {"ambiguous_load_id": 1})

    def test_entries_without_load_id_are_ignored(self) -> None:
        summary = summarize_pc_coverage(
            {"streams": [{"index": 0, "hotspots": [{"code_object_id": 1, "address": 0, "hitcount": 1}]}]},
            [{"code_object_index": 3, "load_addr": 0x1000, "load_size": 0x10}],
        )
        self.assertEqual(summary["resolved_observed_instructions"], 0)
        self.assertEqual(summary["unresolved_reasons"], {"unknown_load_id": 1})

    def test_negative_counts_are_counted_as_invalid(self) -> None:
        summary = summarize_pc_coverage(
            {"streams": [{"index": 0, "instructions": 10, "hotspots": [
                {"code_object_id": 1, "address": 0x10, "hitcount": -3, "total_duration": -1}
            ]}]},
            ENTRIES,
        )
        self.assertEqual(summary["invalid_record_count"], 1)
        self.assertEqual(summary["observed_hotspot_instructions"], 0)
        self.assertEqual(summary["unresolved_reasons"], {})


class AbsoluteLoadRangeAmbiguityTests(unittest.TestCase):
    """An absolute VA must map to exactly one load range, never the first."""

    def test_overlapping_load_ranges_are_ambiguous_not_first_match(self) -> None:
        entries = [
            {"load_id": 1, "load_addr": 0x1000, "load_size": 0x100,
             "text_vaddr": 0, "text_size": 0x100, "code_object_index": 7},
            {"load_id": 2, "load_addr": 0x1080, "load_size": 0x100,
             "text_vaddr": 0, "text_size": 0x100, "code_object_index": 8},
        ]
        item = classify_hotspot(
            {"code_object_id": 0, "address": 0x1090, "hitcount": 4},
            {1: entries[0], 2: entries[1]},
            all_entries=entries,
        )
        self.assertEqual(item["reason"], "ambiguous_absolute_loadrange")
        self.assertEqual(item["status"], "unresolved")
        self.assertFalse(item["address_resolved"])
        self.assertIsNone(item["code_object_index"])
        self.assertFalse(item["cost_eligible"])

    def test_duplicate_identical_load_ranges_are_also_ambiguous(self) -> None:
        entry = {"load_id": 1, "load_addr": 0x1000, "load_size": 0x100,
                 "text_vaddr": 0, "text_size": 0x100, "code_object_index": 7}
        item = classify_hotspot(
            {"code_object_id": 0, "address": 0x1040, "hitcount": 1},
            {1: entry},
            all_entries=[entry, dict(entry, code_object_index=9)],
        )
        self.assertEqual(item["reason"], "ambiguous_absolute_loadrange")

    def test_unique_load_range_still_resolves(self) -> None:
        item = classify_hotspot({"code_object_id": 0, "address": 0x1040, "hitcount": 3}, BY_ID)
        self.assertTrue(item["address_resolved"])
        self.assertEqual(item["reason"], "resolved")


class ExecutableRangeProofTests(unittest.TestCase):
    """load_size is a load range, not an executable range."""

    def test_load_size_without_text_bounds_is_range_match_only(self) -> None:
        entry = {"load_id": 1, "load_addr": 0x1000, "load_size": 0x100,
                 "code_object_index": 7}
        item = classify_hotspot(
            {"code_object_id": 0, "address": 0x1040, "hitcount": 2},
            {1: entry},
            all_entries=[entry],
        )
        self.assertEqual(item["reason"], "range_match_only")
        self.assertFalse(item["address_resolved"])
        self.assertFalse(item["cost_eligible"])
        self.assertIsNone(item["bounds_source"])
        self.assertTrue(item["load_range_matched"])

    def test_relative_load_id_without_text_bounds_is_not_resolved(self) -> None:
        entry = {"load_id": 1, "load_addr": 0x1000, "load_size": 0x100,
                 "code_object_index": 7}
        item = classify_hotspot({"code_object_id": 1, "address": 0x10, "hitcount": 1}, {1: entry})
        self.assertEqual(item["reason"], "out_of_text_range")
        self.assertFalse(item["address_resolved"])

    def test_missing_text_vaddr_is_not_assumed_zero(self) -> None:
        entry = {"load_id": 1, "load_addr": 0x1000, "load_size": 0x100,
                 "text_size": 0x100, "code_object_index": 7}
        item = classify_hotspot(
            {"code_object_id": 0, "address": 0x1040, "hitcount": 1},
            {1: entry},
            all_entries=[entry],
        )
        self.assertEqual(item["reason"], "range_match_only")
        self.assertFalse(item["address_resolved"])


class AlignmentAndValidationTests(unittest.TestCase):
    """4-byte alignment is necessary, not sufficient, and is named as such."""

    def test_dword_alignment_is_reported_but_not_instruction_validation(self) -> None:
        item = classify_hotspot({"code_object_id": 1, "address": 0x40, "hitcount": 1}, BY_ID)
        self.assertTrue(item["dword_aligned"])
        self.assertNotIn("instruction_aligned", item)
        self.assertFalse(item["instruction_boundary_validated"])
        self.assertFalse(item["validated_executable_instruction"])
        self.assertTrue(item["address_resolved"])

    def test_unaligned_address_is_rejected(self) -> None:
        item = classify_hotspot({"code_object_id": 1, "address": 0x42, "hitcount": 1}, BY_ID)
        self.assertFalse(item["dword_aligned"])
        self.assertEqual(item["reason"], "unaligned_pc")

    def test_coverage_complete_never_claims_validation(self) -> None:
        summary = summarize_pc_coverage(
            {"streams": [{"index": 0, "instructions": 4, "hotspots": [
                {"code_object_id": 1, "address": 0x10, "hitcount": 4}
            ]}]},
            ENTRIES,
        )
        self.assertTrue(summary["address_coverage_complete"])
        self.assertFalse(summary["coverage_complete"])
        self.assertFalse(summary["instruction_validation_performed"])
        self.assertEqual(summary["validated_instruction_count"], 0)


class StrictInputTests(unittest.TestCase):
    """Malformed input is classified, never silently coerced or truncated."""

    def test_nan_hitcount_is_invalid_input(self) -> None:
        item = classify_hotspot(
            {"code_object_id": 1, "address": 0x40, "hitcount": float("nan")}, BY_ID
        )
        self.assertEqual(item["reason"], "invalid_input")
        self.assertEqual(item["hitcount"], 0)
        self.assertTrue(item["input_errors"])

    def test_fractional_address_is_not_truncated(self) -> None:
        item = classify_hotspot(
            {"code_object_id": 1, "address": 0x40 + 0.5, "hitcount": 1}, BY_ID
        )
        self.assertEqual(item["reason"], "invalid_input")
        self.assertEqual(item["address"], 0)

    def test_non_numeric_string_is_invalid_input(self) -> None:
        item = classify_hotspot(
            {"code_object_id": 1, "address": "0x40", "hitcount": 1}, BY_ID
        )
        self.assertEqual(item["reason"], "invalid_input")

    def test_integral_float_is_accepted(self) -> None:
        item = classify_hotspot(
            {"code_object_id": 1, "address": 64.0, "hitcount": 1}, BY_ID
        )
        self.assertEqual(item["reason"], "resolved")
        self.assertEqual(item["address"], 0x40)

    def test_invalid_records_break_representation_completeness(self) -> None:
        summary = summarize_pc_coverage(
            {"streams": [{"index": 0, "instructions": 1, "hotspots": [
                {"code_object_id": 1, "address": 0x10, "hitcount": 1},
                {"code_object_id": 1, "address": 0x20, "hitcount": float("inf")},
            ]}]},
            ENTRIES,
        )
        self.assertEqual(summary["invalid_record_count"], 1)
        self.assertFalse(summary["hotspot_representation_complete"])
        self.assertEqual(summary["unresolved_reasons"], {"resolved": 1})


class NormalizationProvenanceTests(unittest.TestCase):
    """normalized_via_load_base must reflect whether a base was subtracted."""

    def test_absolute_address_records_load_base_normalization(self) -> None:
        item = classify_hotspot({"code_object_id": 0, "address": 0x1040, "hitcount": 1}, BY_ID)
        self.assertTrue(item["normalized_via_load_base"])
        self.assertEqual(item["relative_vaddr"], 0x40)

    def test_elf_vaddr_is_not_normalized(self) -> None:
        item = classify_hotspot({"code_object_id": 1, "address": 0x40, "hitcount": 1}, BY_ID)
        self.assertFalse(item["normalized_via_load_base"])

    def test_normalization_is_recorded_even_when_outside_text(self) -> None:
        entries = [{"load_id": 1, "load_addr": 0x1000, "load_size": 0x100,
                    "text_vaddr": 0, "text_size": 0x40, "code_object_index": 7}]
        item = classify_hotspot(
            {"code_object_id": 0, "address": 0x1080, "hitcount": 1},
            {1: entries[0]},
            all_entries=entries,
        )
        self.assertEqual(item["reason"], "outside_text")
        self.assertTrue(item["normalized_via_load_base"])


if __name__ == "__main__":
    unittest.main()
