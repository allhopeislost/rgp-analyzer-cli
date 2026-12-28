"""Maximum fill from the registers of the shaders that ran, without a capture of a game."""

from __future__ import annotations

import unittest
from unittest import mock

from rgp_analyzer_cli import occupancy

_VGPRS_PER_SIMD = 1536
_VGPR_ALLOC_GRANULARITY = 24
_WAVEFRONTS_PER_SIMD = 16
_WAVE64 = 64
_WAVE32 = 32
_PIXEL_STAGE, _GEOMETRY_STAGE, _COMPUTE_STAGE = 0, 1, 2
_PIXEL_KEY, _GEOMETRY_KEY, _COMPUTE_KEY = "ps", "gs", "cs"
_PROGRAM = 0x1000
_OTHER_PROGRAM = 0x2000
_PASS = "tight"
_TOTAL_US = 100.0
_KNOWN_STAGE_US = 95.0
_SMALL_STAGE_US = 5.0
_ABOVE_FIVE_PERCENT_STAGE_US = 5.1
_KNOWN_STAGE_SHARE = 0.95
_SMALL_STAGE_SHARE = 0.05
_FULL_FILL_INVERSE = 1.0
_PIXEL_WAVES = 7
_WAVE64_CASES = ((108, 7), (84, 9), (72, 10), (96, 8), (12, 16))
_WAVE32_LIMITED_VGPR = 64
_WAVE32_LIMITED_WAVES = 16
_WAVE32_ROUNDED_VGPR = 100
_WAVE32_ROUNDED_WAVES = 12
_PIXEL_VGPR = 108
_GEOMETRY_VGPR = 60
_MIXED_PIXEL_US = 98.2
_MIXED_GEOMETRY_US = 1.8
_MIXED_MAX_FILL = 0.441
_FOLLOWED_US = 5.0
_NOT_FOLLOWED_US = 95.0


def _asic(**missing: None) -> dict:
    values = {
        "vgprs_per_simd": _VGPRS_PER_SIMD,
        "vgpr_alloc_granularity": _VGPR_ALLOC_GRANULARITY,
        "wavefronts_per_simd": _WAVEFRONTS_PER_SIMD,
    }
    for key in missing:
        values.pop(key, None)
    return {"asic_info": values}


def _metadata(
    *,
    index: int = 0,
    stage: str = _PIXEL_KEY,
    vgpr_count: int | None,
    wavefront_size: int | None,
) -> list[dict]:
    return [
        {
            "index": index,
            "stage_resources": {
                stage: {"vgpr_count": vgpr_count, "wavefront_size": wavefront_size},
            },
        }
    ]


def _single_pass(
    *,
    vgpr_count: int,
    wavefront_size: int = _WAVE64,
    report: dict | None = None,
) -> dict:
    metadata = _metadata(vgpr_count=vgpr_count, wavefront_size=wavefront_size)
    with mock.patch.object(occupancy, "extract_resource_metadata", return_value=metadata):
        return occupancy.pass_max_fill(
            report or _asic(),
            {_PROGRAM: (0, _PIXEL_STAGE)},
            {(_PASS, _PIXEL_STAGE): {_PROGRAM: _TOTAL_US}},
        )


class WaveCountTests(unittest.TestCase):
    def test_wave64_register_counts_set_the_waves_per_simd(self) -> None:
        # 108 registers give 7 waves of 16 slots, 84 gives 9, 72 gives 10, 96 gives 8, 12 gives 16.
        for vgpr, waves in _WAVE64_CASES:
            with self.subTest(vgpr=vgpr):
                fill = _single_pass(vgpr_count=vgpr)[_PASS]
                self.assertAlmostEqual(fill, waves / _WAVEFRONTS_PER_SIMD)

    def test_wave32_registers_count_double_and_round_up_to_the_granularity(self) -> None:
        # 64 registers of 32 threads is 72 after rounding to 24; 1536 // 72 allows more, capped at 16.
        self.assertAlmostEqual(
            _single_pass(vgpr_count=_WAVE32_LIMITED_VGPR, wavefront_size=_WAVE32)[_PASS],
            _WAVE32_LIMITED_WAVES / _WAVEFRONTS_PER_SIMD,
        )
        # 100 registers of 32 threads is 120 after rounding; 1536 // 120 = 12.
        self.assertAlmostEqual(
            _single_pass(vgpr_count=_WAVE32_ROUNDED_VGPR, wavefront_size=_WAVE32)[_PASS],
            _WAVE32_ROUNDED_WAVES / _WAVEFRONTS_PER_SIMD,
        )


class PassFillTests(unittest.TestCase):
    def test_mixed_stages_weight_the_inverse_of_their_fill(self) -> None:
        # 98.2 % pixel waves at 7 of 16 slots and 1.8 % geometry at 12 of 16 give 0.441.
        metadata = [
            {
                "index": 0,
                "stage_resources": {
                    _PIXEL_KEY: {"vgpr_count": _PIXEL_VGPR, "wavefront_size": _WAVE64},
                    _GEOMETRY_KEY: {"vgpr_count": _GEOMETRY_VGPR, "wavefront_size": _WAVE64},
                },
            }
        ]
        entries = {_PROGRAM: (0, _PIXEL_STAGE), _OTHER_PROGRAM: (0, _GEOMETRY_STAGE)}
        program_us = {
            (_PASS, _PIXEL_STAGE): {_PROGRAM: _MIXED_PIXEL_US},
            (_PASS, _GEOMETRY_STAGE): {_OTHER_PROGRAM: _MIXED_GEOMETRY_US},
        }
        with mock.patch.object(occupancy, "extract_resource_metadata", return_value=metadata) as extract:
            result = occupancy.pass_max_fill(_asic(), entries, program_us)
        self.assertAlmostEqual(result[_PASS], _MIXED_MAX_FILL, places=3)
        extract.assert_called_once_with(_asic(), limit=occupancy._METADATA_LIMIT)

    def test_not_followed_waves_get_the_weight_of_their_stage(self) -> None:
        # All pixel wave time, including the not-followed program 0, gets the 7-wave weight.
        metadata = _metadata(vgpr_count=108, wavefront_size=_WAVE64)
        entries = {_PROGRAM: (0, _PIXEL_STAGE)}
        with mock.patch.object(occupancy, "extract_resource_metadata", return_value=metadata):
            result = occupancy.pass_max_fill(
                _asic(),
                entries,
                {(_PASS, _PIXEL_STAGE): {_PROGRAM: _FOLLOWED_US, 0: _NOT_FOLLOWED_US}},
            )
        self.assertAlmostEqual(result[_PASS], _PIXEL_WAVES / _WAVEFRONTS_PER_SIMD)

    def test_compute_stage_uses_the_cs_resource(self) -> None:
        metadata = _metadata(stage=_COMPUTE_KEY, vgpr_count=108, wavefront_size=_WAVE64)
        entries = {_PROGRAM: (0, _COMPUTE_STAGE)}
        with mock.patch.object(occupancy, "extract_resource_metadata", return_value=metadata):
            result = occupancy.pass_max_fill(
                _asic(),
                entries,
                {(_PASS, _COMPUTE_STAGE): {_PROGRAM: _TOTAL_US}},
            )
        self.assertAlmostEqual(result[_PASS], _PIXEL_WAVES / _WAVEFRONTS_PER_SIMD)

    def test_metadata_order_follows_code_objects_across_databases(self) -> None:
        # The parser repeats index 0 in a second database; hot numbers the records across both.
        first = _metadata(vgpr_count=12, wavefront_size=_WAVE64)[0]
        second = _metadata(vgpr_count=108, wavefront_size=_WAVE64)[0]
        entries = {_PROGRAM: (1, _PIXEL_STAGE)}
        with mock.patch.object(occupancy, "extract_resource_metadata", return_value=[first, second]):
            result = occupancy.pass_max_fill(
                _asic(),
                entries,
                {(_PASS, _PIXEL_STAGE): {_PROGRAM: _TOTAL_US}},
            )
        self.assertAlmostEqual(result[_PASS], _PIXEL_WAVES / _WAVEFRONTS_PER_SIMD)

    def test_stage_without_registers_at_five_percent_counts_and_above_is_left_out(self) -> None:
        metadata = _metadata(vgpr_count=108, wavefront_size=_WAVE64)
        entries = {_PROGRAM: (0, _PIXEL_STAGE)}
        with mock.patch.object(occupancy, "extract_resource_metadata", return_value=metadata):
            at_five = occupancy.pass_max_fill(
                _asic(),
                entries,
                {
                    (_PASS, _PIXEL_STAGE): {_PROGRAM: _KNOWN_STAGE_US},
                    (_PASS, _GEOMETRY_STAGE): {_OTHER_PROGRAM: _SMALL_STAGE_US},
                },
            )
            above_five = occupancy.pass_max_fill(
                _asic(),
                entries,
                {
                    (_PASS, _PIXEL_STAGE): {_PROGRAM: _TOTAL_US - _ABOVE_FIVE_PERCENT_STAGE_US},
                    (_PASS, _GEOMETRY_STAGE): {_OTHER_PROGRAM: _ABOVE_FIVE_PERCENT_STAGE_US},
                },
            )
        expected_at_five = _FULL_FILL_INVERSE / (
            _KNOWN_STAGE_SHARE * (_WAVEFRONTS_PER_SIMD / _PIXEL_WAVES)
            + _SMALL_STAGE_SHARE * _FULL_FILL_INVERSE
        )
        self.assertAlmostEqual(at_five[_PASS], expected_at_five)
        self.assertNotIn(_PASS, above_five)

    def test_passes_without_waves_or_without_followed_waves_have_no_answer(self) -> None:
        metadata = _metadata(vgpr_count=108, wavefront_size=_WAVE64)
        entries = {_PROGRAM: (0, _PIXEL_STAGE)}
        with mock.patch.object(occupancy, "extract_resource_metadata", return_value=metadata):
            empty = occupancy.pass_max_fill(_asic(), entries, {(_PASS, _PIXEL_STAGE): {}})
            unfollowed = occupancy.pass_max_fill(
                _asic(), entries, {(_PASS, _PIXEL_STAGE): {0: _TOTAL_US}}
            )
            no_waves = occupancy.pass_max_fill(_asic(), entries, {})
        self.assertEqual(empty, {})
        self.assertNotIn(_PASS, unfollowed)
        self.assertEqual(no_waves, {})

    def test_uncertain_and_unknown_program_entries_are_left_out(self) -> None:
        metadata = _metadata(vgpr_count=108, wavefront_size=_WAVE64)
        with mock.patch.object(occupancy, "extract_resource_metadata", return_value=metadata):
            uncertain = occupancy.pass_max_fill(
                _asic(),
                {_PROGRAM: (0, _PIXEL_STAGE)},
                {(None, _PIXEL_STAGE): {_PROGRAM: _TOTAL_US}},
            )
            missing_entry = occupancy.pass_max_fill(
                _asic(),
                {},
                {(_PASS, _PIXEL_STAGE): {_PROGRAM: _TOTAL_US}},
            )
        with mock.patch.object(occupancy, "extract_resource_metadata", return_value=[]):
            missing_registers = occupancy.pass_max_fill(
                _asic(),
                {_PROGRAM: (0, _PIXEL_STAGE)},
                {(_PASS, _PIXEL_STAGE): {_PROGRAM: _TOTAL_US}},
            )
        self.assertEqual(uncertain, {})
        self.assertNotIn(_PASS, missing_entry)
        self.assertNotIn(_PASS, missing_registers)

    def test_missing_asic_fields_give_no_answer_and_skip_the_metadata(self) -> None:
        for field in (
            "vgprs_per_simd",
            "vgpr_alloc_granularity",
            "wavefronts_per_simd",
        ):
            with self.subTest(field=field):
                with mock.patch.object(occupancy, "extract_resource_metadata") as extract:
                    result = occupancy.pass_max_fill(
                        _asic(**{field: None}),
                        {_PROGRAM: (0, _PIXEL_STAGE)},
                        {(_PASS, _PIXEL_STAGE): {_PROGRAM: _TOTAL_US}},
                    )
                self.assertEqual(result, {})
                extract.assert_not_called()


if __name__ == "__main__":
    unittest.main()
