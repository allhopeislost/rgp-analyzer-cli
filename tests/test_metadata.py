from __future__ import annotations

import unittest

from rgp_analyzer_cli.amdgpu_metadata import (
    decode_pipeline_metadata,
    extract_stage_metadata,
    summarize_pipeline,
)
from rgp_analyzer_cli.resource_metadata import extract_resource_metadata

from .fixtures import build_metadata_note_document


def _report_with_note(document: bytes, *, trailing: bytes = b"") -> tuple[dict, dict]:
    prefix = b"\x00" * 32
    blob = prefix + document + trailing
    record = {
        "index": 0,
        "payload_offset": len(prefix),
        "payload_size": len(document) + len(trailing),
        "elf": {
            "valid_elf": True,
            "notes": [
                {
                    "name": "AMDGPU",
                    "type": 32,
                    "desc_size": len(document) + len(trailing),
                    "desc_offset": 0,
                }
            ],
        },
    }
    report = {
        "_blob": blob,
        "code_object_databases": [{"records": [record]}],
    }
    return report, record


class MetadataTests(unittest.TestCase):
    def test_graphics_pipeline_keeps_both_stages(self) -> None:
        document = build_metadata_note_document()
        report, record = _report_with_note(document)
        decoded = decode_pipeline_metadata(report, record)
        self.assertEqual(decoded["status"], "ok")
        pipeline = summarize_pipeline(decoded["pipelines"][0])
        self.assertTrue(pipeline["has_graphics_stages"])
        self.assertFalse(pipeline["has_compute_stage"])
        self.assertEqual([stage["hardware_stage"] for stage in pipeline["stages"]], ["gs", "ps"])
        self.assertEqual(pipeline["stages"][0]["api_stage"], "vertex")
        self.assertEqual(pipeline["stages"][0]["vgpr_count"], 24)
        self.assertEqual(pipeline["stages"][1]["vgpr_count"], 48)

    def test_compute_pipeline_is_not_a_graphics_pipeline(self) -> None:
        document = build_metadata_note_document(
            stages=[
                {
                    "hardware_stage": ".cs",
                    "api_stage": ".compute",
                    "entry_point": "_amdgpu_cs_main",
                    "vgpr": 12,
                    "sgpr": 108,
                    "lds": 1024,
                    "scratch": 0,
                }
            ]
        )
        report, record = _report_with_note(document)
        pipeline = summarize_pipeline(decode_pipeline_metadata(report, record)["pipelines"][0])
        self.assertTrue(pipeline["has_compute_stage"])
        self.assertFalse(pipeline["has_graphics_stages"])
        self.assertEqual(pipeline["stages"][0]["hardware_stage"], "cs")
        self.assertEqual(pipeline["stages"][0]["lds_size"], 1024)

    def test_missing_note_is_reported(self) -> None:
        report = {"_blob": b"", "code_object_databases": [{"records": [{"index": 0, "elf": {"notes": []}}]}]}
        decoded = decode_pipeline_metadata(report, report["code_object_databases"][0]["records"][0])
        self.assertEqual(decoded["status"], "missing")
        self.assertTrue(decoded["issues"])

    def test_malformed_msgpack_is_reported(self) -> None:
        report, record = _report_with_note(b"\x82\xa1a")
        decoded = decode_pipeline_metadata(report, record)
        self.assertEqual(decoded["status"], "invalid")
        self.assertTrue(any("MessagePack" in issue for issue in decoded["issues"]))

    def test_bounded_trailing_padding_is_tolerated(self) -> None:
        document = build_metadata_note_document()
        report, record = _report_with_note(document, trailing=b"ze")
        decoded = decode_pipeline_metadata(report, record)
        self.assertEqual(decoded["status"], "ok")
        self.assertTrue(any("trailing padding" in issue for issue in decoded["issues"]))

    def test_resource_metadata_prefers_note_and_exposes_stages(self) -> None:
        document = build_metadata_note_document()
        report, _ = _report_with_note(document)
        items = extract_resource_metadata(report, limit=1)
        self.assertEqual(items[0]["metadata_source"], "amdgpu_note_msgpack")
        self.assertEqual(items[0]["entry_point"], "_amdgpu_gs_main")
        self.assertEqual(items[0]["stage_entry_points"], {"gs": "_amdgpu_gs_main", "ps": "_amdgpu_ps_main"})
        self.assertTrue(items[0]["is_graphics_pipeline"])
        self.assertEqual(len(items[0]["stages"]), 2)


if __name__ == "__main__":
    unittest.main()
