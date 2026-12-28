"""Loops of a shader on made-up code and totals. No capture of a game is needed or used."""

from __future__ import annotations

import unittest
from collections import Counter

from rgp_analyzer_cli import hot, loops
from rgp_analyzer_cli.models import HotOptions

BASE = 0x800000010000
WAVES = 4


def jump_word(offset: int, target: int) -> int:
    """The branch word for a branch at ``BASE + offset`` that goes to ``BASE + target``."""
    address = BASE + offset
    return ((BASE + target - address - 4) // 4) & 0xFFFF


def make_code(rows: list[tuple[int, str, int]]) -> hot.Code:
    code = hot.Code()
    for offset, text, word in rows:
        code.add(hot.Instruction(BASE + offset, 4, word, text, (0, 0)))
    code.entries = {BASE: (0, 0)}
    return code


def make_totals(costs: dict[int, tuple[int, int]], cycles: int) -> hot.Totals:
    totals = hot.Totals()
    totals.programs[BASE].update(waves=WAVES, cycles=cycles, packets=0, threads=64)
    for offset, (hits, spent) in costs.items():
        totals.instructions[BASE, BASE + offset].update(hits=hits, cycles=spent, vector=0, taken=0, empty=0)
    return totals


def shader_text(code: hot.Code, totals: hot.Totals) -> tuple[dict, str]:
    shader = hot._describe_shader(code, totals, BASE, totals.programs[BASE]["cycles"], Counter(), HotOptions())
    payload = {
        "file": "made.rgp",
        "waves": WAVES,
        "engines": 1,
        "fit": 1.0,
        "packets": 1,
        "fit_worst_engine": 1.0,
        "notes": [],
        "shaders": [shader],
    }
    return shader, hot.render_hot(payload)


class LoopTests(unittest.TestCase):
    def test_rounds_share_and_a_skipped_block(self) -> None:
        guard = 0x08
        code = make_code(
            [
                (0x00, "s_mov_b32 s0, 4", 0),
                (0x04, "v_add_f32_e32 v0, v0, v1", 0),
                (0x08, "s_cbranch_execz 2", jump_word(guard, 0x10)),
                (0x0C, "v_add_f32_e32 v1, v1, v2", 0),
                (0x10, "s_waitcnt vmcnt(0)", 0),
                (0x14, "s_cbranch_scc1 65532", jump_word(0x14, 0x04)),
            ]
        )
        totals = make_totals(
            {
                0x00: (40, 100),
                0x04: (40, 100),
                0x08: (40, 10),
                0x0C: (8, 50),
                0x10: (40, 100),
                0x14: (40, 20),
            },
            cycles=1000,
        )
        result = loops.shader_loops(code, totals, BASE)
        self.assertEqual(len(result), 1)
        loop = result[0]
        self.assertEqual(loop["start"], f"{BASE + 0x04:x}")
        self.assertEqual(loop["end"], f"{BASE + 0x14:x}")
        self.assertEqual(loop["rounds"], 10.0)  # 40 hits over 4 waves
        self.assertAlmostEqual(loop["share"], 280 / 1000)
        self.assertAlmostEqual(loop["wait_share"], 100 / 280)
        self.assertEqual(loop["guarded"], [{"address": f"{BASE + guard:x}", "rounds": 2.0, "share": 0.05}])

        shader, text = shader_text(code, totals)
        self.assertEqual(shader["loops"], result)
        self.assertGreater(text.index("loops:"), text.index("share    each"))
        self.assertIn(
            f"behind s_cbranch_execz at {f'{BASE + guard:x}'[-6:]}: ran in 2.0 of 10.0 rounds (some thread took part)",
            text,
        )

    def test_only_loops_of_one_and_a_half_rounds_or_more(self) -> None:
        code = make_code(
            [
                (0x00, "v_add_f32_e32 v0, v0, v1", 0),
                (0x04, "s_cbranch_scc1 65534", jump_word(0x04, 0x00)),
                (0x10, "v_add_f32_e32 v0, v0, v1", 0),
                (0x14, "s_cbranch_scc1 65534", jump_word(0x14, 0x10)),
            ]
        )
        totals = make_totals(
            {0x00: (6, 100), 0x04: (6, 10), 0x10: (5, 100), 0x14: (5, 10)},
            cycles=1000,
        )
        result = loops.shader_loops(code, totals, BASE)
        self.assertEqual([loop["start"] for loop in result], [f"{BASE:x}"])
        self.assertEqual(result[0]["rounds"], 1.5)

    def test_a_delay_at_the_head_is_skipped(self) -> None:
        code = make_code(
            [
                (0x00, "s_delay_alu instid0(VALU_DEP_1)", 0),
                (0x04, "v_add_f32_e32 v0, v0, v1", 0),
                (0x08, "s_cbranch_scc1 65533", jump_word(0x08, 0x00)),
            ]
        )
        totals = make_totals({0x00: (40, 5), 0x04: (20, 100), 0x08: (20, 10)}, cycles=200)
        result = loops.shader_loops(code, totals, BASE)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["rounds"], 5.0)  # 20 hits over 4 waves, not the 40 of the delay

    def test_nested_loops_are_listed_one_by_one(self) -> None:
        code = make_code(
            [
                (0x00, "v_add_f32_e32 v0, v0, v1", 0),
                (0x04, "v_add_f32_e32 v0, v0, v1", 0),
                (0x08, "v_add_f32_e32 v0, v0, v1", 0),
                (0x0C, "s_cbranch_scc1 65533", jump_word(0x0C, 0x08)),
                (0x10, "s_cbranch_scc1 65531", jump_word(0x10, 0x00)),
            ]
        )
        totals = make_totals(
            {
                0x00: (40, 100),
                0x04: (40, 10),
                0x08: (20, 100),
                0x0C: (20, 10),
                0x10: (40, 10),
            },
            cycles=1000,
        )
        result = loops.shader_loops(code, totals, BASE)
        self.assertEqual(
            [(loop["start"], loop["end"], loop["rounds"]) for loop in result],
            [
                (f"{BASE + 0x00:x}", f"{BASE + 0x10:x}", 10.0),
                (f"{BASE + 0x08:x}", f"{BASE + 0x0C:x}", 5.0),
            ],
        )
        self.assertGreater(result[0]["share"], result[1]["share"])

    def test_a_skipped_block_is_hidden_when_small_or_almost_always_run(self) -> None:
        code = make_code(
            [
                (0x00, "v_add_f32_e32 v0, v0, v1", 0),
                (0x04, "s_cbranch_execz 2", jump_word(0x04, 0x0C)),
                (0x08, "v_add_f32_e32 v0, v0, v1", 0),
                (0x0C, "s_cbranch_execz 2", jump_word(0x0C, 0x18)),
                (0x10, "s_delay_alu instid0(VALU_DEP_1)", 0),
                (0x14, "v_add_f32_e32 v0, v0, v1", 0),
                (0x18, "s_cbranch_scc1 65528", jump_word(0x18, 0x00)),
            ]
        )
        totals = make_totals(
            {
                0x00: (40, 100),
                0x04: (40, 10),
                0x08: (8, 5),  # 0.5 % of the shader cycles: too little to show
                0x0C: (40, 10),
                0x10: (39, 1),
                0x14: (39, 400),  # 9.75 of 10 rounds: almost always run
                0x18: (40, 10),
            },
            cycles=1000,
        )
        result = loops.shader_loops(code, totals, BASE)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["guarded"], [])

    def test_a_skipped_block_is_shown_at_its_innermost_loop_only(self) -> None:
        guard = 0x0C
        code = make_code(
            [
                (0x00, "v_add_f32_e32 v0, v0, v1", 0),
                (0x08, "v_add_f32_e32 v0, v0, v1", 0),
                (0x0C, "s_cbranch_execz 2", jump_word(guard, 0x14)),
                (0x10, "v_add_f32_e32 v0, v0, v1", 0),
                (0x14, "s_cbranch_scc1 65532", jump_word(0x14, 0x08)),
                (0x18, "s_cbranch_scc1 65528", jump_word(0x18, 0x00)),
            ]
        )
        totals = make_totals(
            {
                0x00: (40, 100),
                0x08: (20, 100),
                0x0C: (20, 10),
                0x10: (8, 50),
                0x14: (20, 10),
                0x18: (40, 10),
            },
            cycles=1000,
        )
        result = loops.shader_loops(code, totals, BASE)
        self.assertEqual(len(result), 2)
        outer, inner = result
        self.assertEqual(outer["guarded"], [])
        self.assertEqual(inner["guarded"], [{"address": f"{BASE + guard:x}", "rounds": 2.0, "share": 0.05}])

    def test_a_skipped_block_of_one_percent_of_cycles_is_shown(self) -> None:
        code = make_code(
            [
                (0x00, "v_add_f32_e32 v0, v0, v1", 0),
                (0x04, "s_cbranch_execz 2", jump_word(0x04, 0x0C)),
                (0x08, "v_add_f32_e32 v0, v0, v1", 0),
                (0x0C, "s_cbranch_execz 2", jump_word(0x0C, 0x14)),
                (0x10, "v_add_f32_e32 v0, v0, v1", 0),
                (0x14, "s_cbranch_scc1 65528", jump_word(0x14, 0x00)),
            ]
        )
        totals = make_totals(
            {
                0x00: (40, 100),
                0x04: (40, 10),
                0x08: (8, 10),  # 1.0 % of the shader cycles: shown
                0x0C: (40, 10),
                0x10: (8, 9),  # 0.9 %: hidden
                0x14: (40, 10),
            },
            cycles=1000,
        )
        result = loops.shader_loops(code, totals, BASE)
        self.assertEqual(len(result), 1)
        self.assertEqual(
            result[0]["guarded"],
            [{"address": f"{BASE + 0x04:x}", "rounds": 2.0, "share": 0.01}],
        )

    def test_a_skipped_block_of_ninety_five_percent_of_rounds_is_hidden(self) -> None:
        code = make_code(
            [
                (0x00, "v_add_f32_e32 v0, v0, v1", 0),
                (0x04, "s_cbranch_execz 2", jump_word(0x04, 0x0C)),
                (0x08, "v_add_f32_e32 v0, v0, v1", 0),
                (0x0C, "s_cbranch_execz 2", jump_word(0x0C, 0x14)),
                (0x10, "v_add_f32_e32 v0, v0, v1", 0),
                (0x14, "s_cbranch_scc1 65528", jump_word(0x14, 0x00)),
            ]
        )
        totals = make_totals(
            {
                0x00: (40, 100),
                0x04: (40, 10),
                0x08: (38, 100),  # 9.5 of 10 rounds: hidden
                0x0C: (40, 10),
                0x10: (37, 100),  # 9.25 of 10 rounds: shown
                0x14: (40, 10),
            },
            cycles=1000,
        )
        result = loops.shader_loops(code, totals, BASE)
        self.assertEqual(len(result), 1)
        self.assertEqual(
            result[0]["guarded"],
            [{"address": f"{BASE + 0x0C:x}", "rounds": 9.25, "share": 0.1}],
        )

    def test_a_shader_without_a_loop_shows_no_loops(self) -> None:
        code = make_code([(0x00, "v_add_f32_e32 v0, v0, v1", 0), (0x04, "s_endpgm", 0)])
        totals = make_totals({0x00: (40, 100), 0x04: (40, 10)}, cycles=110)
        shader, text = shader_text(code, totals)
        self.assertEqual(shader["loops"], [])
        self.assertNotIn("loops:", text)
        self.assertNotIn("s_cbranch_execz", text)


if __name__ == "__main__":
    unittest.main()
