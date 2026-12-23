from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rgp_analyzer_cli.native_decode import default_decoder_lib_dir


class DecoderPathTests(unittest.TestCase):
    def test_env_override_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lib = Path(tmpdir) / "librocprof-trace-decoder.so"
            lib.write_bytes(b"stub")
            with mock.patch.dict(os.environ, {"RGP_ANALYZER_DECODER_LIB_DIR": tmpdir}):
                self.assertEqual(default_decoder_lib_dir(), Path(tmpdir))

    def test_missing_env_does_not_crash(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            # The project cache may or may not exist on a given machine; the
            # function must return a Path or None, never raise.
            result = default_decoder_lib_dir()
            self.assertTrue(result is None or isinstance(result, Path))


if __name__ == "__main__":
    unittest.main()
