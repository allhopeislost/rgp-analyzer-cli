"""`rgp-analyzer passes` tests on streams and jumps made here. No capture of a game is needed or used."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest import mock

from rgp_analyzer_cli import hot, passes, wave_timeline
from rgp_analyzer_cli.models import CaptureSession, PassesOptions
from tests.test_hot import BASE, LOOP_SHADER, make_code
from tests.test_idle import ClockStream, make_report

EARLY_BASE = 0x800000004000
IF_BASE = 0x800000005000
EARLY_SHADER = """
0000000000000000 <_amdgpu_ps_main>:
\ts_mov_b32 s0, 4                       // 000000000000: BE800084
\ts_cbranch_scc1 3                      // 000000000004: BFA20003
\tv_add_f32_e32 v0, v0, v1              // 000000000008: 06000300
\texp mrt0, v0, v0, v0, v0 done         // 00000000000C: F800080F 00000000
\ts_endpgm                              // 000000000014: BFB00000
"""
IF_SHADER = """
0000000000000000 <_amdgpu_ps_main>:
\ts_mov_b32 s0, 4                       // 000000000000: BE800084
\ts_cbranch_scc1 1                      // 000000000004: BFA20001
\tv_add_f32_e32 v0, v0, v1              // 000000000008: 06000300
\tv_add_f32_e32 v0, v0, v1              // 00000000000C: 06000300
\tv_add_f32_e32 v0, v0, v1              // 000000000010: 06000300
\texp mrt0, v0, v0, v0, v0 done         // 000000000014: F800080F 00000000
\ts_endpgm                              // 00000000001C: BFB00000
"""


def make_extra_code() -> hot.Code:
    code = make_code()
    hot.add_disassembly(code, EARLY_SHADER, 3, EARLY_BASE)
    hot.add_disassembly(code, IF_SHADER, 4, IF_BASE)
    code.entries[EARLY_BASE] = (3, 0)
    code.entries[IF_BASE] = (4, 0)
    return code


def synthetic_code(base: int, items: list[tuple[str, int | None]]) -> hot.Code:
    """Four-byte instructions from ``(text, target item)``; a branch target is relative to its next one."""
    code = hot.Code()
    for index, (text, target) in enumerate(items):
        word = 0 if target is None else (target - (index + 1)) & 0xFFFF
        code.add(hot.Instruction(base + 4 * index, 4, word, text, (0, 0)))
    code.entries[base] = (0, 0)
    return code


SELECTION_ITEMS: list[tuple[str, int | None]] = [
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_cbranch_scc1 3", 8),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_endpgm", None),
]
NOT_TAKEN_SHORT_ITEMS: list[tuple[str, int | None]] = [
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_cbranch_scc1 3", 8),
    ("s_mov_b32 s0, 0", None),
    ("s_endpgm", None),
    ("s_nop 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_endpgm", None),
]
NESTED_ITEMS: list[tuple[str, int | None]] = [
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_cbranch_scc1 9", 14),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_cbranch_scc1 4", 13),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_mov_b32 s0, 0", None),
    ("s_nop 0", None),
    ("s_endpgm", None),
]


class PassStream(ClockStream):
    """`ClockStream` from test_idle with scissor writes, labels, draws and paths of the test shaders."""

    def scissor(self, width: int, height: int, left: int = 0, top: int = 0) -> None:
        self.register(0xA082, (height << 16) | width)
        self.register(0xA094, 0x80000000 | (top << 16) | left)
        self.register(0xA095, ((top + height) << 16) | (left + width))

    def pop_label(self) -> None:
        self.words(0x1005)

    def begin_render_pass(self) -> None:
        self.words(0x0F86)

    def loop_wave(
        self, rounds: int = 1, wait: int = 1, slot: int = 0, threads: int = 64, wave_type: int = 0
    ) -> None:
        self.start(slot, threads=threads, wave_type=wave_type)
        self.instruction(0x00, slot)
        for turn in range(rounds):
            self.instruction(0x20, slot)
            self.gap(wait)
            self.immediate(slot)
            self.vector(slot)
            self.instruction(0x03 if turn + 1 < rounds else 0x04, slot)
        self.instruction(0x14, slot)
        self.end(slot)

    def early_wave(self, taken: bool, slot: int = 0, threads: int = 64) -> None:
        self.start(slot, threads=threads)
        self.instruction(0x00, slot)
        if taken:
            self.instruction(0x03, slot)
        else:
            self.instruction(0x04, slot)
            self.vector(slot)
            self.instruction(0x14, slot)
        self.end(slot)

    def if_wave(self, taken: bool, slot: int = 0, threads: int = 64) -> None:
        self.start(slot, threads=threads)
        self.instruction(0x00, slot)
        self.instruction(0x03 if taken else 0x04, slot)
        if not taken:
            self.vector(slot)
        self.vector(slot)
        self.vector(slot)
        self.instruction(0x14, slot)
        self.end(slot)


def clocked_pass_stream() -> PassStream:
    stream = PassStream()
    stream.clock(1000)
    return stream


def finished(stream: PassStream) -> bytes:
    stream.gap(10)
    stream.clock(2000)
    return stream.data()


def add_pass(
    stream: PassStream,
    name: str,
    width: int,
    height: int,
    waves: list[tuple[int, int]],
    *,
    draws: int = 1,
    begin_render_passes: int = 0,
) -> None:
    """Append one pass: draws with a scissor and label, then waves of LOOP_SHADER."""
    for _ in range(begin_render_passes):
        stream.gap(1)
        stream.begin_render_pass()
    for _ in range(draws):
        stream.gap(1)
        stream.scissor(width, height)
        stream.label(name)
        stream.draw()
        stream.pop_label()
    stream.gap(5)
    for threads, rounds in waves:
        stream.loop_wave(rounds=rounds, wait=1, threads=threads)


class SelectionTests(unittest.TestCase):
    PROGRAM = 0x1000
    BRANCH = 0x1010

    @staticmethod
    def groups_for(own: tuple[int, int, int], other: tuple[int, int, int], branch: int, taken: bool = True):
        return {
            ((branch, taken),): list(own),
            ((branch, not taken),): list(other),
        }

    @staticmethod
    def jumps_for(own_waves, own_rest, other_waves, other_rest, own_packets, other_packets, branch, taken=True):
        jumps = {
            (SelectionTests.PROGRAM, branch, taken): [
                own_waves,
                own_waves,
                own_packets,
                own_rest,
                0,
            ],
            (SelectionTests.PROGRAM, branch, not taken): [
                other_waves,
                other_waves,
                other_packets,
                other_rest,
                0,
            ],
        }
        return jumps

    def select(
        self,
        total_waves,
        own_waves,
        own_rest,
        other_rest,
        own_packets,
        other_packets,
        *,
        taken=True,
        items=None,
        hit_offset=0x04,
    ):
        other_waves = total_waves - own_waves
        groups = self.groups_for(
            (own_waves, own_waves, own_packets),
            (other_waves, other_waves, other_packets),
            self.BRANCH,
            taken,
        )
        jumps = self.jumps_for(
            own_waves, own_rest, other_waves, other_rest, own_packets, other_packets, self.BRANCH, taken
        )
        code = synthetic_code(self.PROGRAM, items or SELECTION_ITEMS)
        hits = {(self.PROGRAM, self.BRANCH + hit_offset): other_packets}
        return passes.select_early_exits(self.PROGRAM, groups, jumps, code, hits)

    def test_one_percent_boundary_both_sides(self) -> None:
        at_limit = self.select(1000, 10, 0, 9900, 10, 9900)
        self.assertEqual(len(at_limit["exits"]), 1)
        self.assertEqual(at_limit["exits"][0]["waves"], 10)
        below = self.select(1000, 9, 0, 9910, 9, 9910)
        self.assertEqual(below["exits"], [])

    def test_one_third_rest_boundary_both_sides(self) -> None:
        at_limit = self.select(100, 50, 100, 300, 500, 1500)
        self.assertEqual(len(at_limit["exits"]), 1)
        above = self.select(100, 50, 101, 300, 500, 1500)
        self.assertEqual(above["exits"], [])

    def test_ten_percent_of_the_other_wave_length_boundary_both_sides(self) -> None:
        at_limit = self.select(100, 50, 50, 150, 500, 1000)
        self.assertEqual(len(at_limit["exits"]), 1)
        below = self.select(100, 50, 50, 150, 500, 1050)
        self.assertEqual(below["exits"], [])

    def test_not_taken_can_be_the_short_path(self) -> None:
        result = self.select(
            100, 50, 0, 300, 50, 1500, taken=False, items=NOT_TAKEN_SHORT_ITEMS, hit_offset=0x10
        )
        self.assertEqual(len(result["exits"]), 1)
        self.assertFalse(result["exits"][0]["taken"])

    def test_nested_exits_exclude_each_other_and_add_up_to_one_hundred_percent(self) -> None:
        b1, b2 = 0x1010, 0x1020
        groups = {
            ((b1, True),): [2, 20, 10],
            ((b1, False), (b2, True)): [2, 30, 20],
            ((b1, False), (b2, False)): [1, 50, 60],
        }
        jumps = {
            (self.PROGRAM, b1, True): [2, 20, 10, 0, 0],
            (self.PROGRAM, b1, False): [3, 80, 80, 30, 0],
            (self.PROGRAM, b2, True): [2, 30, 20, 4, 0],
            (self.PROGRAM, b2, False): [1, 50, 60, 40, 0],
        }
        code = synthetic_code(self.PROGRAM, NESTED_ITEMS)
        hits = {(self.PROGRAM, 0x1014): 20, (self.PROGRAM, 0x1024): 20}
        result = passes.select_early_exits(self.PROGRAM, groups, jumps, code, hits)
        self.assertEqual(len(result["exits"]), 2)
        self.assertEqual([item["branch"] for item in result["exits"]], [b1, b2])
        waves = sum(item["waves"] for item in result["exits"]) + result["ran_on"]["waves"]
        cycles = sum(item["cycles"] for item in result["exits"]) + result["ran_on"]["cycles"]
        self.assertEqual(waves, 5)
        self.assertEqual(cycles, 100)
        self.assertAlmostEqual(
            sum(item["share_waves"] for item in result["exits"]) + result["ran_on"]["share_waves"], 1.0
        )
        self.assertAlmostEqual(
            sum(item["share_cycles"] for item in result["exits"]) + result["ran_on"]["share_cycles"], 1.0
        )
        self.assertEqual(result["exits"][0]["waves"], 2)
        self.assertEqual(result["exits"][1]["waves"], 2)
        self.assertEqual(result["ran_on"]["waves"], 1)


class StaticExitTests(unittest.TestCase):
    PROGRAM = 0x1000

    def test_a_branch_that_rejoins_is_not_an_exit_while_the_second_branch_is(self) -> None:
        items: list[tuple[str, int | None]] = [
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_cbranch_scc1 5", 6),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_cbranch_scc1 5", 13),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_nop 0", None),
            ("s_endpgm", None),
        ]
        b1, b2 = self.PROGRAM + 0x10, self.PROGRAM + 0x20
        groups = {
            ((b1, True), (b2, True)): [2500, 2500, 25000],
            ((b1, True), (b2, False)): [500, 500, 10000],
            ((b1, False), (b2, True)): [5000, 5000, 50000],
            ((b1, False), (b2, False)): [2000, 2000, 60000],
        }
        jumps = {
            (self.PROGRAM, b1, True): [3000, 3000, 35000, 6000, 0],
            (self.PROGRAM, b1, False): [7000, 7000, 110000, 70000, 0],
            (self.PROGRAM, b2, True): [7500, 7500, 75000, 7500, 0],
            (self.PROGRAM, b2, False): [2500, 2500, 70000, 50000, 0],
        }
        code = synthetic_code(self.PROGRAM, items)
        hits = {(self.PROGRAM, 0x1014): 1000, (self.PROGRAM, 0x1024): 70000}
        result = passes.select_early_exits(self.PROGRAM, groups, jumps, code, hits)
        self.assertEqual(len(result["exits"]), 1)
        self.assertEqual(result["exits"][0]["branch"], b2)
        self.assertTrue(result["exits"][0]["taken"])
        self.assertEqual(result["exits"][0]["waves"], 7500)

    def test_a_jump_to_the_end_is_an_exit_and_skips_only_the_block_before_it(self) -> None:
        code = synthetic_code(self.PROGRAM, SELECTION_ITEMS)
        skipped = passes.skipped_instructions(code, self.PROGRAM, self.PROGRAM + 0x10, True)
        self.assertEqual(skipped, {self.PROGRAM + 0x14, self.PROGRAM + 0x18, self.PROGRAM + 0x1C})
        self.assertNotIn(self.PROGRAM + 0x20, skipped)

    def test_a_break_out_of_a_loop_does_not_skip_the_code_after_the_loop(self) -> None:
        items: list[tuple[str, int | None]] = [
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_cbranch_scc1 4", 9),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_branch -9", 0),
            ("s_mov_b32 s0, 0", None),
            ("s_endpgm", None),
        ]
        code = synthetic_code(self.PROGRAM, items)
        skipped = passes.skipped_instructions(code, self.PROGRAM, self.PROGRAM + 0x10, True)
        self.assertIn(self.PROGRAM + 0x14, skipped)
        self.assertNotIn(self.PROGRAM + 0x24, skipped)
        self.assertNotIn(self.PROGRAM + 0x28, skipped)

    def test_a_jump_to_a_register_leaves_no_exit(self) -> None:
        items: list[tuple[str, int | None]] = [
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_cbranch_scc1 3", 8),
            ("s_mov_b32 s0, 0", None),
            ("s_setpc_b64 s[0:1]", None),
            ("s_nop 0", None),
            ("s_endpgm", None),
        ]
        branch = self.PROGRAM + 0x10
        groups = {((branch, True),): [50, 50, 50], ((branch, False),): [50, 50, 1500]}
        jumps = {
            (self.PROGRAM, branch, True): [50, 50, 50, 0, 0],
            (self.PROGRAM, branch, False): [50, 50, 1500, 300, 0],
        }
        code = synthetic_code(self.PROGRAM, items)
        hits = {(self.PROGRAM, 0x1014): 1500}
        self.assertEqual(passes.skipped_instructions(code, self.PROGRAM, branch, True), set())
        result = passes.select_early_exits(self.PROGRAM, groups, jumps, code, hits)
        self.assertEqual(result["exits"], [])

    def test_exits_under_one_percent_after_attribution_become_other_exits(self) -> None:
        items: list[tuple[str, int | None]] = [
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_cbranch_scc1 5", 10),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_cbranch_scc1 5", 16),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_mov_b32 s0, 0", None),
            ("s_nop 0", None),
            ("s_endpgm", None),
        ]
        b1, b2 = self.PROGRAM + 0x10, self.PROGRAM + 0x28
        groups = {
            ((b1, True), (b2, True)): [10, 10, 30],
            ((b1, True), (b2, False)): [90, 90, 270],
            ((b1, False), (b2, True)): [5, 5, 25],
            ((b1, False), (b2, False)): [895, 895, 5000],
        }
        jumps = {
            (self.PROGRAM, b1, True): [100, 100, 300, 100, 0],
            (self.PROGRAM, b1, False): [900, 900, 5025, 4000, 0],
            (self.PROGRAM, b2, True): [15, 15, 55, 5, 0],
            (self.PROGRAM, b2, False): [985, 985, 5270, 5000, 0],
        }
        code = synthetic_code(self.PROGRAM, items)
        hits = {(self.PROGRAM, 0x1014): 1000, (self.PROGRAM, 0x102C): 1000}
        result = passes.select_early_exits(self.PROGRAM, groups, jumps, code, hits)
        self.assertEqual(len(result["exits"]), 1)
        self.assertEqual(result["exits"][0]["branch"], b1)
        self.assertEqual(result["exits"][0]["waves"], 100)
        self.assertEqual(result["other_exits"]["waves"], 5)
        self.assertEqual(result["other_exits"]["cycles"], 5)
        total_waves = (
            sum(item["waves"] for item in result["exits"]) + result["other_exits"]["waves"] + result["ran_on"]["waves"]
        )
        total_cycles = (
            sum(item["cycles"] for item in result["exits"])
            + result["other_exits"]["cycles"]
            + result["ran_on"]["cycles"]
        )
        self.assertEqual(total_waves, 1000)
        self.assertEqual(total_cycles, 1000)
        result["exits"][0]["jump"] = {"address": f"{b1:x}", "text": "s_cbranch_scc1 5"}
        result["exits"][0]["wording"] = "leaves early"
        result["note"] = "note"
        text = "\n".join(passes._render_early(result))
        self.assertIn("other exits (each under 1%): 0.5% of waves, 0.5% of cycles", text)


class TargetSizeTests(unittest.TestCase):
    def test_window_scissor_decodes_like_the_plan(self) -> None:
        self.assertEqual(passes.target_size({0xA082: 0x8050F00}), (3840, 2053))

    def test_viewport_scissor_uses_tl_and_br(self) -> None:
        self.assertEqual(
            passes.target_size({0xA094: 0x80000000, 0xA095: 0x8050780}),
            (1920, 2053),
        )
        self.assertEqual(
            passes.target_size({0xA094: 0x80000000 | (5 << 16) | 7, 0xA095: (25 << 16) | 17}),
            (10, 20),
        )


class LayerUnitTests(unittest.TestCase):
    @staticmethod
    def facts(**items: int):
        return passes._PassFacts(defaultdict(set), Counter(), defaultdict(set))

    def test_no_reference_or_outside_ten_percent_withholds_layers(self) -> None:
        facts = self.facts()
        for name in ("A", "B"):
            facts.sizes[name].add((10, 10))
            facts.pixel_draws[name] = 1
        facts.sizes["C"].add((10, 10))
        facts.pixel_draws["C"] = 2
        layers, reference = passes._layer_payloads(facts, Counter({"A": 120, "B": 120, "C": 300}))
        self.assertFalse(reference["valid"])
        self.assertAlmostEqual(reference["median"], 1.2)
        self.assertIsNone(layers["A"]["layers"])
        self.assertEqual(reference["largest_full_screen_pass"], "A")
        self.assertAlmostEqual(layers["C"]["ratio_to_largest_fullscreen"], 2.5)

        empty = self.facts()
        layers, reference = passes._layer_payloads(empty, Counter())
        self.assertIsNone(reference["median"])
        self.assertFalse(reference["valid"])
        self.assertIsNone(reference["largest_full_screen_pass"])

        facts = self.facts()
        facts.sizes["D"].add((10, 10))
        facts.pixel_draws["D"] = 2
        layers, reference = passes._layer_payloads(facts, Counter({"D": 300}))
        self.assertFalse(reference["valid"])
        self.assertIsNone(layers["D"]["layers"])
        self.assertNotIn("ratio_to_largest_fullscreen", layers["D"])

    def test_layers_are_threads_per_pixel_even_when_the_reference_is_not_one(self) -> None:
        facts = self.facts()
        for name in ("A", "B"):
            facts.sizes[name].add((20, 20))
            facts.pixel_draws[name] = 1
        facts.sizes["C"].add((20, 20))
        facts.pixel_draws["C"] = 2
        layers, reference = passes._layer_payloads(facts, Counter({"A": 420, "B": 420, "C": 840}))
        self.assertTrue(reference["valid"])
        self.assertAlmostEqual(reference["median"], 1.05)
        self.assertAlmostEqual(layers["A"]["threads_per_pixel"], 1.05)
        self.assertAlmostEqual(layers["A"]["layers"], 1.05)
        self.assertAlmostEqual(layers["C"]["layers"], 2.1)


class CompilerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not shutil.which("g++"):
            raise unittest.SkipTest("needs a C++ compiler")
        cls.folder = tempfile.TemporaryDirectory(prefix="rgp-analyzer-test-passes-")
        cls.addClassCleanup(cls.folder.cleanup)
        cls.walker = Path(cls.folder.name) / "sqtt-hot"
        source = hot.repo_root() / "native" / "sqtt_hot" / "main.cpp"
        subprocess.run(["g++", "-std=c++17", "-O1", str(source), "-o", str(cls.walker)], check=True)
        cls.counter = 0

    def run_walker_paths(self, *streams: bytes) -> list[tuple[str, bytes]]:
        type(self).counter += 1
        capture = Path(self.folder.name) / f"capture-{type(self).counter}"
        capture.write_bytes(b"".join(streams))
        places, offset = [], 0
        for data in streams:
            places.append((offset, len(data)))
            offset += len(data)
        return wave_timeline.run_walker_waves(
            capture, places, make_extra_code().table(), self.walker, extra_arguments=["--paths"]
        )

    def passes_for(self, data_list: list[bytes], code: hot.Code | None = None) -> dict:
        type(self).counter += 1
        capture = Path(self.folder.name) / f"capture-{type(self).counter}"
        capture.write_bytes(b"".join(data_list))
        report = make_report(data_list)
        session = CaptureSession(path=capture, report=report)
        with mock.patch.object(hot, "read_code", return_value=code or make_extra_code()):
            return passes.passes_payload(session, PassesOptions(helper=self.walker))


class PathTests(CompilerCase):
    def test_three_of_four_waves_leave_early_with_cycle_share(self) -> None:
        stream = clocked_pass_stream()
        stream.gap(10)
        stream.program(EARLY_BASE)
        stream.label("far")
        stream.draw()
        stream.pop_label()
        stream.gap(5)
        for taken in (True, True, True, False):
            stream.early_wave(taken)
        payload = self.passes_for([finished(stream)])
        self.assertEqual(len(payload["rows"]), 1)
        row = payload["rows"][0]
        self.assertEqual(row["pass"], "far")
        early = row["early_exits"]
        self.assertEqual(len(early["exits"]), 1)
        exit_item = early["exits"][0]
        self.assertTrue(exit_item["taken"])
        self.assertAlmostEqual(exit_item["share_waves"], 0.75)
        self.assertAlmostEqual(exit_item["share_cycles"], 0.60)
        self.assertEqual(exit_item["wording"], "leaves early")
        self.assertAlmostEqual(early["ran_on"]["share_waves"], 0.25)
        self.assertAlmostEqual(early["ran_on"]["share_cycles"], 0.40)
        self.assertEqual(exit_item["jump"]["address"], f"{EARLY_BASE + 4:x}")
        self.assertIn("s_cbranch_scc1", exit_item["jump"]["text"])
        self.assertAlmostEqual(exit_item["average_instructions"], 2.0)
        self.assertAlmostEqual(exit_item["other_side_average_instructions"], 4.0)
        self.assertIn("source code", early["note"])
        text = passes.render_passes(payload)
        self.assertIn("75.0% of waves, 60.0% of cycles", text)
        self.assertIn("leaves early", text)
        self.assertIn("ran on: 25.0% of waves, 40.0% of cycles", text)
        self.assertNotIn("useless", text.lower())

    def test_if_without_a_big_difference_gives_no_exit(self) -> None:
        stream = clocked_pass_stream()
        stream.program(IF_BASE)
        stream.label("if pass")
        stream.draw()
        stream.pop_label()
        stream.gap(5)
        for taken in (True, True, False, False):
            stream.if_wave(taken)
        payload = self.passes_for([finished(stream)])
        early = payload["rows"][0]["early_exits"]
        self.assertEqual(early["exits"], [])
        self.assertAlmostEqual(early["ran_on"]["share_waves"], 1.0)
        text = passes.render_passes(payload)
        self.assertIn("none found", text)

    def test_a_loop_branch_is_counted_at_its_first_visit(self) -> None:
        stream = clocked_pass_stream()
        stream.program(BASE)
        stream.loop_wave(rounds=3, wait=1)
        stream.gap(2)
        stream.loop_wave(rounds=1, wait=1)
        outputs = self.run_walker_paths(finished(stream))
        groups, jumps = passes.parse_path_lines(outputs[0][0])
        branch = BASE + 0x14
        by_signature = {signature: (waves, packets) for _program, signature, waves, _cycles, packets in groups}
        self.assertIn(((branch, True),), by_signature)
        self.assertIn(((branch, False),), by_signature)
        self.assertEqual(by_signature[((branch, True),)][0], 1)
        self.assertEqual(by_signature[((branch, False),)][0], 1)
        outcomes = {(address, taken): (waves, rest_packets) for _p, address, taken, waves, _c, _pk, rest_packets, _rc in jumps}
        self.assertEqual(outcomes[(branch, True)][0], 1)
        self.assertEqual(outcomes[(branch, False)][0], 1)
        self.assertEqual(outcomes[(branch, True)][1], 9)
        self.assertEqual(outcomes[(branch, False)][1], 1)


class LayerTests(CompilerCase):
    @staticmethod
    def row(payload: dict, pass_name: str) -> dict:
        return next(row for row in payload["rows"] if row["pass"] == pass_name)

    def test_layers_one_and_three(self) -> None:
        stream = clocked_pass_stream()
        stream.gap(10)
        stream.program(BASE)
        add_pass(stream, "base", 16, 16, [(64, 1)] * 4)
        add_pass(stream, "base2", 16, 16, [(64, 1)] * 4)
        add_pass(stream, "triple", 16, 16, [(64, 1)] * 12, draws=2)
        payload = self.passes_for([finished(stream)])
        self.assertTrue(payload["layers_reference"]["valid"])
        self.assertAlmostEqual(payload["layers_reference"]["median"], 1.0)
        base = self.row(payload, "base")["layers"]
        triple = self.row(payload, "triple")["layers"]
        self.assertAlmostEqual(base["threads_per_pixel"], 1.0)
        self.assertAlmostEqual(base["layers"], 1.0)
        self.assertAlmostEqual(triple["threads_per_pixel"], 3.0)
        self.assertAlmostEqual(triple["layers"], 3.0)
        self.assertNotIn("triple", [item["pass"] for item in payload["layers_reference"]["passes"]])
        text = passes.render_passes(payload)
        self.assertIn("layers: 1.00", text)
        self.assertIn("layers: 3.00", text)
        self.assertIn("estimate; threads include helper pixels, small triangles raise it", text)
        self.assertIn("MSAA", text)

    def test_half_width_doubles_the_ratio(self) -> None:
        stream = clocked_pass_stream()
        stream.gap(10)
        stream.program(BASE)
        add_pass(stream, "full", 16, 16, [(64, 1)] * 4)
        add_pass(stream, "half", 8, 16, [(64, 1)] * 4, draws=2)
        payload = self.passes_for([finished(stream)])
        self.assertAlmostEqual(self.row(payload, "full")["layers"]["layers"], 1.0)
        self.assertAlmostEqual(self.row(payload, "half")["layers"]["threads_per_pixel"], 2.0)
        self.assertAlmostEqual(self.row(payload, "half")["layers"]["layers"], 2.0)

    def test_thirty_two_and_sixty_four_thread_waves_count_together(self) -> None:
        stream = clocked_pass_stream()
        stream.gap(10)
        stream.program(BASE)
        add_pass(stream, "mixed", 16, 16, [(64, 1), (64, 1), (32, 1), (32, 1), (32, 1), (32, 1)])
        payload = self.passes_for([finished(stream)])
        layers = self.row(payload, "mixed")["layers"]
        self.assertEqual(layers["threads"], 256)
        self.assertAlmostEqual(layers["threads_per_pixel"], 1.0)
        self.assertAlmostEqual(layers["layers"], 1.0)

    def test_two_target_sizes_show_no_ratio(self) -> None:
        stream = clocked_pass_stream()
        stream.gap(10)
        stream.program(BASE)
        stream.gap(1)
        stream.begin_render_pass()
        stream.gap(1)
        stream.scissor(16, 16)
        stream.label("two")
        stream.draw()
        stream.pop_label()
        stream.gap(1)
        stream.begin_render_pass()
        stream.gap(1)
        stream.scissor(8, 16)
        stream.label("two")
        stream.draw()
        stream.pop_label()
        stream.gap(5)
        for _ in range(4):
            stream.loop_wave(rounds=1, wait=1)
        payload = self.passes_for([finished(stream)])
        layers = self.row(payload, "two")["layers"]
        self.assertEqual(layers["sizes"], [[8, 16], [16, 16]])
        self.assertIsNone(layers["layers"])
        self.assertNotIn("threads_per_pixel", layers)
        self.assertEqual(layers["render_passes"], 2)
        text = passes.render_passes(payload)
        self.assertIn("more than one size, so no single ratio or layer count", text)
        self.assertIn("renderings in this pass: 2", text)

    def test_renderings_also_show_layers_per_rendering(self) -> None:
        stream = clocked_pass_stream()
        stream.gap(10)
        stream.program(BASE)
        add_pass(stream, "full", 16, 16, [(64, 1)] * 4)
        stream.gap(1)
        stream.begin_render_pass()
        stream.gap(1)
        stream.scissor(16, 16)
        stream.label("multi")
        stream.draw()
        stream.pop_label()
        stream.gap(1)
        stream.begin_render_pass()
        stream.gap(1)
        stream.scissor(16, 16)
        stream.label("multi")
        stream.draw()
        stream.pop_label()
        stream.gap(5)
        for _ in range(8):
            stream.loop_wave(rounds=1, wait=1)
        payload = self.passes_for([finished(stream)])
        layers = self.row(payload, "multi")["layers"]
        self.assertEqual(layers["render_passes"], 2)
        self.assertAlmostEqual(layers["layers"], 2.0)
        self.assertAlmostEqual(layers["layers_per_rendering"], 1.0)
        text = passes.render_passes(payload)
        self.assertIn("renderings in this pass: 2", text)
        self.assertIn("about 1.00 per rendering, if each has its own target", text)

    def test_geometry_shows_no_threads_or_layers(self) -> None:
        stream = clocked_pass_stream()
        stream.gap(10)
        stream.register(0x2CC8, BASE >> 8)
        stream.label("geo")
        stream.draw()
        stream.pop_label()
        stream.gap(5)
        stream.loop_wave(rounds=1, wait=1, wave_type=2)
        code = make_extra_code()
        code.entries[BASE] = (0, 1)
        payload = self.passes_for([finished(stream)], code=code)
        row = self.row(payload, "geo")
        self.assertEqual(row["shader"]["stage"], "geometry")
        self.assertIsNone(row["layers"])


class RefusalTests(CompilerCase):
    def test_a_capture_without_instruction_packets_is_refused(self) -> None:
        stream = clocked_pass_stream()
        with self.assertRaisesRegex(passes.PassesError, "instruction timing"):
            self.passes_for([finished(stream)])


if __name__ == "__main__":
    unittest.main()
