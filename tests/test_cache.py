from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rgp_analyzer_cli.cache import cache_key


class CacheKeyTests(unittest.TestCase):
    def test_signature_change_invalidates_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / "capture.rgp"
            capture.write_bytes(b"rgp")
            options = {"hotspot_limit": 8}
            first = cache_key(command="decode-sqtt", capture=capture, options=options, signature={"v": 1})
            second = cache_key(command="decode-sqtt", capture=capture, options=options, signature={"v": 2})
            self.assertNotEqual(first, second)

    def test_same_inputs_and_signature_are_stable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / "capture.rgp"
            capture.write_bytes(b"rgp")
            options = {"hotspot_limit": 8}
            signature = {"pal_adapter_version": 2, "decoder_lib": {"size": 10}}
            self.assertEqual(
                cache_key(command="decode-sqtt", capture=capture, options=options, signature=signature),
                cache_key(command="decode-sqtt", capture=capture, options=options, signature=signature),
            )


if __name__ == "__main__":
    unittest.main()
