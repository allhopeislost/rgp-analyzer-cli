from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from rgp_analyzer_cli.parser import parse_rgp

from .fixtures import build_derived_spm_chunk, build_queue_event_chunk, build_rgp_file


def _asic_stub() -> bytes:
    # A header-only ASIC_INFO chunk. The parser must report it as truncated
    # instead of raising.
    return struct.pack("<IHHii", 0, 5, 0, 16, 0)


def _spm_chunk() -> bytes:
    return build_derived_spm_chunk(
        timestamps=[100, 200, 300],
        groups=[{"name": "Cache", "counter_ids": [0]}],
        counters=[
            {
                "name": "L2 cache hit",
                "description": "",
                "usage_type": 1,
                "component_ids": [],
                "values": [10.0, 20.0, 30.0],
            }
        ],
        components=[],
    )


class ParserChunkTests(unittest.TestCase):
    def _parse_bytes(self, data: bytes) -> dict:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "capture.rgp"
            path.write_bytes(data)
            return parse_rgp(path)

    def test_chunk_inventory_and_spm_are_parsed(self) -> None:
        report = self._parse_bytes(build_rgp_file([_asic_stub(), _spm_chunk()]))
        self.assertEqual([chunk["type_name"] for chunk in report["chunks"]], ["ASIC_INFO", "DERIVED_SPM_DB"])
        self.assertEqual(report["chunk_issues"], [])
        self.assertTrue(report["asic_info"]["truncated"])
        self.assertEqual(report["spm"]["derived_chunks"][0]["status"], "ok")
        self.assertEqual(report["spm"]["derived_chunks"][0]["counters"][0]["name"], "L2 cache hit")

    def test_truncated_chunk_is_flagged(self) -> None:
        chunk = _spm_chunk()
        # Claim 64 extra bytes that are not in the file.
        corrupted = bytearray(chunk)
        struct.pack_into("<i", corrupted, 8, len(chunk) + 64)
        report = self._parse_bytes(build_rgp_file([bytes(corrupted)]))
        self.assertTrue(report["chunks"][0]["truncated"])
        self.assertTrue(report["chunk_issues"])
        self.assertIn("claims", report["chunk_issues"][0])

    def test_trailing_bytes_are_flagged(self) -> None:
        report = self._parse_bytes(build_rgp_file([_asic_stub()]) + b"junk")
        self.assertTrue(any("trailing bytes" in issue for issue in report["chunk_issues"]))

    def test_present_event_has_no_negative_duration(self) -> None:
        chunk = build_queue_event_chunk(
            [
                {
                    "event_type": 0,
                    "frame_index": 300,
                    "gpu_timestamp_0": 100,
                    "gpu_timestamp_1": 200,
                },
                {
                    "event_type": 3,
                    "gpu_timestamp_0": 300,
                    "gpu_timestamp_1": 0,
                },
            ]
        )
        report = self._parse_bytes(build_rgp_file([chunk]))
        events = report["queue_event_chunks"][0]["queue_events"]
        submit = next(event for event in events if event["event_name"] == "CMDBUF_SUBMIT")
        present = next(event for event in events if event["event_name"] == "PRESENT")
        self.assertEqual(submit["gpu_duration"], 100)
        self.assertTrue(submit["gpu_duration_available"])
        self.assertEqual(present["gpu_duration"], 0)
        self.assertFalse(present["gpu_duration_available"])


if __name__ == "__main__":
    unittest.main()
