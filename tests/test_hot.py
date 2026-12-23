"""`rgp-analyzer hot` on a stream of a few waves made here. No capture of a game is needed or used."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from rgp_analyzer_cli import hot
from rgp_analyzer_cli.models import CaptureSession, HotOptions
from rgp_analyzer_cli.pass_markers import MarkerReader, passes_by_program
from tests.fixtures import msgpack_encode

BASE = 0x800000001000
OTHER_BASE = 0x800000002000
LOAD, WAIT, ADD, BRANCH, EXPORT = (BASE + offset for offset in (0x04, 0x0C, 0x10, 0x14, 0x18))

LOOP_SHADER = """
0000000000000000 <_amdgpu_ps_main>:
\ts_mov_b32 s0, 4                       // 000000000000: BE800084
\timage_load v0, v[1:2], s[0:7] dmask:0x1 // 000000000004: F0000100 00000001
\ts_waitcnt vmcnt(0)                    // 00000000000C: BF8903F7
\tv_add_f32_e32 v0, v0, v1              // 000000000010: 06000300
\ts_cbranch_scc1 65531                  // 000000000014: BFA2FFFB
\texp mrt0, v0, v0, v0, v0 done         // 000000000018: F800080F 00000000
\ts_endpgm                              // 000000000020: BFB00000
"""
OTHER_SHADER = """
0000000000000000 <_amdgpu_ps_main>:
\ts_mov_b32 s0, 4                       // 000000000000: BE800084
\tv_add_f32_e32 v0, v0, v1              // 000000000004: 06000300
\texp mrt0, v0, v0, v0, v0 done         // 000000000008: F800080F 00000000
\ts_endpgm                              // 000000000010: BFB00000
"""


WAITS_BASE = 0x800000003000
FIRST_LOAD, CONSTANT, SECOND_LOAD = (WAITS_BASE + offset for offset in (0x00, 0x08, 0x10))
WAIT_TWO, WAIT_ALL = WAITS_BASE + 0x18, WAITS_BASE + 0x1C
WAITS_SHADER = """
0000000000000000 <_amdgpu_ps_main>:
\timage_load v0, v[1:2], s[0:7] dmask:0x1 // 000000000000: F0000100 00000001
\ts_buffer_load_b32 s0, s[0:3], null     // 000000000008: F4200000 F8000000
\timage_load v1, v[1:2], s[0:7] dmask:0x1 // 000000000010: F0000100 00000101
\ts_waitcnt vmcnt(1) lgkmcnt(0)          // 000000000018: BF890407
\ts_waitcnt vmcnt(0)                    // 00000000001C: BF8903F7
\ts_endpgm                              // 000000000020: BFB00000
"""


class Stream:
    """Writes packets; an instruction comes one cycle after the packet before it, unless a gap stands between."""

    def __init__(self) -> None:
        self.value = 0
        self.length = 0
        self.put(0x11, 64)  # header: the first SIMD is traced

    def put(self, raw: int, bits: int) -> None:
        self.value |= raw << self.length
        self.length += bits

    def gap(self, cycles: int) -> None:
        self.put(0x01 | cycles << 12, 48)

    def register(self, number: int, value: int) -> None:
        self.put(0x09 | number << 16 | value << 32, 64)

    def program(self, base: int) -> None:
        self.register(0x2C08, base >> 8 & 0xFFFFFFFF)

    def start(self, slot: int = 0, threads: int = 64) -> None:
        self.put(0x0C | slot << 13 | threads << 25, 32)

    def end(self, slot: int = 0) -> None:
        self.put(0x15 | slot << 15, 20)

    def instruction(self, code: int, slot: int = 0) -> None:
        self.put(0x02 | 1 << 4 | slot << 8 | code << 13, 20)

    def vector(self, slot: int = 0) -> None:
        self.put(0x03 | 1 << 3 | slot << 7, 12)

    def immediate(self, slot: int = 0) -> None:
        self.put(0x0D | 1 << 4 | slot << 7, 12)

    def immediate_of(self, *slots: int) -> None:
        """One packet for several waves at once."""
        self.put(0x04 | 1 << 5 | sum(1 << slot for slot in slots) << 8, 24)

    def loop_wave(self, rounds: int, wait: int, slot: int = 0) -> None:
        """A wave of LOOP_SHADER."""
        self.start(slot)
        self.instruction(0x00, slot)
        for turn in range(rounds):
            self.instruction(0x20, slot)
            self.gap(wait)
            self.immediate(slot)
            self.vector(slot)
            self.instruction(0x03 if turn + 1 < rounds else 0x04, slot)
        self.instruction(0x14, slot)
        self.end(slot)

    def words(self, *values: int) -> None:
        for index, value in enumerate(values):
            self.register(0xC342 + index % 2, value)

    def label(self, text: str) -> None:
        raw = text.encode()
        padded = raw.ljust((len(raw) + 3) // 4 * 4, b"\0")
        self.words(0x2005, len(raw), *(int.from_bytes(padded[i : i + 4], "little") for i in range(0, len(padded), 4)))

    def draw(self) -> None:
        self.words(0x80, 0, 0)

    def data(self) -> bytes:
        return self.value.to_bytes((self.length + 7) // 8, "little")


def make_code() -> hot.Code:
    code = hot.Code()
    hot.add_disassembly(code, LOOP_SHADER, 0, BASE)
    hot.add_disassembly(code, OTHER_SHADER, 1, OTHER_BASE)
    hot.add_disassembly(code, WAITS_SHADER, 2, WAITS_BASE)
    code.entries = {BASE: (0, 0), OTHER_BASE: (1, 0), WAITS_BASE: (2, 0)}
    return code


class InstructionTests(unittest.TestCase):
    def test_kinds(self) -> None:
        kinds = {
            "s_delay_alu instid0(VALU_DEP_1)": "-",
            "s_waitcnt vmcnt(0)": "i",
            "s_buffer_load_b32 s0, s[0:3], null": "c",
            "s_set_inst_prefetch_distance 0x3": "i",
            "v_rcp_f32_e32 v0, v0": "v",
            "lds_param_load v0, attr0.x": "p",
            "image_sample v0, v0, s[0:7], s[0:3]": "t",
            "brand_new_thing": "?",
        }
        for text, letter in kinds.items():
            self.assertEqual(hot.classify(text), letter, text)

    def test_wait_limits(self) -> None:
        self.assertEqual(hot.wait_limits("s_waitcnt vmcnt(3) lgkmcnt(0)"), [3, -1, 0, -1])
        self.assertEqual(hot.wait_limits("s_waitcnt_vscnt null, 0x0"), [-1, 0, -1, -1])
        self.assertEqual(hot.wait_limits("s_waitcnt_depctr 0xfff"), [-1] * 4)

    def test_stores_have_a_counter_of_their_own(self) -> None:
        self.assertEqual(hot.raised_counter("buffer_store_b32 v0, v1, s[0:3], 0", "g"), hot.VECTOR_STORES)
        self.assertEqual(hot.raised_counter("buffer_atomic_add_u32 v0, v1, s[0:3], 0", "g"), hot.VECTOR_STORES)
        self.assertEqual(hot.raised_counter("buffer_atomic_add_u32 v0, v1, s[0:3], 0 glc", "g"), hot.VECTOR_LOADS)
        self.assertEqual(hot.raised_counter("v_mov_b32_e32 v0, v1", "v"), -1)

    def test_a_jump_back_finds_its_target(self) -> None:
        self.assertEqual(make_code().instructions[BRANCH].jump, LOAD)


class LoadAddressTests(unittest.TestCase):
    """The hash in the metadata of a code object stands with its highest byte first."""

    def addresses(self, objects: list[int], loads: list[int]) -> dict[int, int]:
        report = {
            "loader_events": [
                {
                    "records": [
                        {"loader_event_type": 0, "code_object_hash": [name, name], "base_address": 0x1000 * (place + 1)}
                        for place, name in enumerate(loads)
                    ]
                }
            ]
        }
        payloads = [b"note" + msgpack_encode({".internal_pipeline_hash": [name, name]}) for name in objects]
        with mock.patch.object(hot, "materialize_code_object_payload", side_effect=payloads):
            return hot._load_addresses(report, [{} for _ in objects])

    def test_objects_are_found_in_any_order(self) -> None:
        first, second = 0xA51EF38ED52096FC, 0xCCE1AA07C85C216D
        self.assertEqual(self.addresses([first, second], [second, first]), {1: 0x1000, 0: 0x2000})

    def test_two_objects_with_one_hash_keep_their_order(self) -> None:
        name = 0xA51EF38ED52096FC
        self.assertEqual(self.addresses([name, name], [name, name]), {0: 0x1000, 1: 0x2000})

    def test_an_unknown_hash_gives_no_address(self) -> None:
        self.assertEqual(self.addresses([0xA51EF38ED52096FC], [0xCCE1AA07C85C216D]), {})


class MarkerTests(unittest.TestCase):
    PIXEL, COMPUTE = 0, 2
    BIND, BIND_COMPUTE, DRAW, COPY = [0x0C, 7, 1], [0x8C, 7, 1], [0x80, 0, 0], [0x480, 0, 0]
    DISPATCH = [0x300 | 1 << 31, 0, 0, 8, 8, 1]
    POP = [0x1005]

    @staticmethod
    def writes(*items: list[int] | tuple[int, int]) -> list[tuple[str, int, int]]:
        """A list is a marker, a pair a program (stage, address)."""
        result = []
        for item in items:
            if isinstance(item, tuple):
                result.append(("program", *item))
            else:
                result += [("marker", 2 + index % 2, word) for index, word in enumerate(item)]
        return result

    def test_labels_inside_each_other_and_after_the_end(self) -> None:
        outer, inner = [0x2005, 5, 0x6B6F6F6C, 0x73], [0x2005, 3, 0x6E7573]
        writes = self.writes(
            self.BIND, (self.PIXEL, 100), outer, self.DRAW, inner, self.DRAW, self.DRAW, self.POP, self.POP, self.DRAW
        )
        self.assertEqual(passes_by_program(writes), {100: Counter({"looks": 1, "looks / sun": 2, "": 1})})

    def test_a_dispatch_uses_the_compute_program(self) -> None:
        writes = self.writes(
            self.BIND, (self.PIXEL, 100), self.BIND_COMPUTE, (self.COMPUTE, 200), self.DISPATCH, self.DRAW, self.DRAW
        )
        self.assertEqual(passes_by_program(writes), {200: Counter({"": 1}), 100: Counter({"": 2})})

    def test_a_copy_by_a_shader_of_the_driver(self) -> None:
        writes = self.writes(self.BIND, (self.PIXEL, 100), self.DRAW, (self.PIXEL, 300), self.COPY, self.COPY)
        self.assertEqual(passes_by_program(writes), {100: Counter({"": 1}), 300: Counter({"[driver: CopyImage]": 2})})

    def test_a_clear_by_a_shader_of_the_driver(self) -> None:
        writes = self.writes((self.COMPUTE, 300), [23 << 7, 0, 0])
        self.assertEqual(passes_by_program(writes), {300: Counter({"[driver: RenderPassColorClear]": 1})})

    def test_a_copy_without_a_shader_names_nobody(self) -> None:
        writes = self.writes(
            self.BIND, (self.PIXEL, 100), self.DRAW, self.COPY, self.BIND, (self.PIXEL, 200), self.COPY
        )
        self.assertEqual(passes_by_program(writes), {100: Counter({"": 1})})

    def test_a_shader_that_is_not_in_the_capture_names_nobody(self) -> None:
        writes = self.writes(self.BIND, (self.PIXEL, 100), self.DRAW, self.BIND, (self.PIXEL, 0), self.DRAW)
        self.assertEqual(passes_by_program(writes), {100: Counter({"": 1})})

    def test_a_lost_write_spoils_one_marker_only(self) -> None:
        reader = MarkerReader()
        writes = [(2, 0x0C), (2, 1), (2, 0x0C), (3, 8), (2, 0)]
        self.assertEqual([words for write in writes if (words := reader.feed(*write))], [[0x0C, 8, 0]])


@unittest.skipUnless(shutil.which("g++"), "needs a C++ compiler")
class WalkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory(prefix="rgp-analyzer-test-hot-")
        cls.addClassCleanup(cls.folder.cleanup)
        cls.walker = Path(cls.folder.name) / "sqtt-hot"
        source = hot.repo_root() / "native" / "sqtt_hot" / "main.cpp"
        subprocess.run(["g++", "-std=c++17", "-O1", str(source), "-o", str(cls.walker)], check=True)

    def walk(self, *streams: Stream) -> hot.Totals:
        path = Path(self.folder.name) / "capture"
        path.write_bytes(b"".join(stream.data() for stream in streams))
        places, offset = [], 0
        for stream in streams:
            places.append((offset, len(stream.data())))
            offset += len(stream.data())
        self.places = places
        return hot.walk(path, places, make_code(), self.walker)

    def test_a_geometry_shader_shows_no_threads(self) -> None:
        stream = Stream()
        stream.program(BASE)
        stream.loop_wave(rounds=1, wait=10)
        self.assertIn(" 64 threads, ", hot.render_hot(self.payload(stream)))
        code = make_code()
        code.entries[BASE] = (0, 1)
        code.order[0, 1] = code.order[0, 0]
        totals = hot.Totals()
        totals.programs[BASE].update(waves=1, threads=1, cycles=10)
        shader = hot._describe_shader(code, totals, BASE, 10, Counter(), HotOptions())
        self.assertIsNone(shader["cycles_per_thread"])
        self.assertIsNone(shader["threads"])
        payload = self.payload(stream)
        payload["shaders"] = [shader]
        self.assertNotIn("cycles a thread", hot.render_hot(payload))

    def payload(self, stream: Stream, **options: object) -> dict:
        self.walk(stream)
        report = {
            "asic_info": {"gfxip_name": "GFXIP_11_0"},
            "sqtt_data_chunks": [{"payload_offset": offset, "size": size} for offset, size in self.places],
        }
        session = CaptureSession(path=Path(self.folder.name) / "capture", report=report)
        with mock.patch.object(hot, "read_code", return_value=make_code()):
            return hot.hot_payload(session, HotOptions(helper=self.walker, **options))

    def test_a_loop_is_followed_and_its_wait_named(self) -> None:
        stream = Stream()
        stream.program(BASE)
        stream.loop_wave(rounds=3, wait=500)
        totals = self.walk(stream)
        self.assertEqual(totals.engine_fit, [1.0])
        self.assertEqual(totals.programs[BASE]["waves"], 1)
        self.assertEqual(totals.programs[BASE]["threads"], 64)
        self.assertEqual(totals.instructions[BASE, WAIT], Counter(hits=3, cycles=1503))
        self.assertEqual(totals.waits[BASE, WAIT], {LOAD: Counter(hits=3, cycles=1503)})
        self.assertEqual(totals.instructions[BASE, BRANCH]["taken"], 2)

    def test_the_engines_are_added_up(self) -> None:
        streams = []
        for _ in range(2):
            streams.append(Stream())
            streams[-1].program(BASE)
            streams[-1].loop_wave(rounds=1, wait=100)
        totals = self.walk(*streams)
        self.assertEqual(totals.programs[BASE]["waves"], 2)
        self.assertEqual(totals.instructions[BASE, EXPORT]["hits"], 2)

    def test_an_older_program_is_found_when_the_latest_does_not_fit(self) -> None:
        stream = Stream()
        stream.program(BASE)
        stream.program(OTHER_BASE)
        stream.loop_wave(rounds=2, wait=10)
        self.assertEqual(list(self.walk(stream).programs), [BASE])

    def test_vector_work_of_other_waves_counts_as_busy(self) -> None:
        stream = Stream()
        stream.program(BASE)
        stream.start(slot=0)
        stream.instruction(0x00, slot=0)
        stream.instruction(0x20, slot=0)
        stream.loop_wave(rounds=4, wait=2, slot=1)
        stream.immediate(slot=0)
        stream.vector(slot=0)
        stream.instruction(0x04, slot=0)
        stream.instruction(0x14, slot=0)
        stream.end(slot=0)
        totals = self.walk(stream)
        self.assertEqual(totals.programs[BASE]["waves"], 2)
        self.assertEqual(totals.instructions[BASE, WAIT]["vector"], 4)

    def test_a_wait_on_two_counters_goes_to_the_last_issued(self) -> None:
        stream = Stream()
        stream.program(WAITS_BASE)
        stream.start()
        stream.instruction(0x20)
        stream.instruction(0x01)
        stream.instruction(0x20)
        stream.immediate()
        stream.immediate()
        stream.end()
        totals = self.walk(stream)
        self.assertEqual(list(totals.waits[WAITS_BASE, WAIT_TWO]), [CONSTANT])
        self.assertEqual(list(totals.waits[WAITS_BASE, WAIT_ALL]), [SECOND_LOAD])

    def test_a_skipped_load_is_not_waited_for(self) -> None:
        stream = Stream()
        stream.program(WAITS_BASE)
        stream.start()
        stream.instruction(0x20)
        stream.instruction(0x01)
        stream.immediate()  # the second load, with no thread left
        stream.immediate()
        stream.immediate()
        stream.end()
        totals = self.walk(stream)
        self.assertEqual(totals.instructions[WAITS_BASE, SECOND_LOAD]["empty"], 1)
        self.assertEqual(list(totals.waits[WAITS_BASE, WAIT_ALL]), [FIRST_LOAD])

    def test_one_packet_can_serve_two_waves(self) -> None:
        stream = Stream()
        stream.program(WAITS_BASE)
        for slot in (0, 3):
            stream.start(slot)
            for code in (0x20, 0x01, 0x20):
                stream.instruction(code, slot)
        stream.immediate_of(0, 3)
        stream.immediate_of(0, 3)
        stream.end(0)
        stream.end(3)
        self.assertEqual(self.walk(stream).stats["placed_waves"], 2)

    def test_a_vector_compare_counts_as_busy(self) -> None:
        stream = Stream()
        stream.program(BASE)
        stream.start()
        stream.instruction(0x00)
        stream.instruction(0x20)
        stream.immediate()
        stream.instruction(0x73)
        stream.instruction(0x04)
        stream.instruction(0x14)
        stream.end()
        self.assertEqual(self.walk(stream).stats["vector"], 1)

    def test_an_unknown_shader_is_passed_on_as_address_0(self) -> None:
        stream = Stream()
        stream.program(0x800000009000)
        self.assertEqual(self.walk(stream).markers, [("program", 0, 0)])

    def test_a_wrong_shader_does_not_fit(self) -> None:
        stream = Stream()
        stream.program(OTHER_BASE)
        stream.loop_wave(rounds=2, wait=10)
        totals = self.walk(stream)
        self.assertEqual(totals.programs, {})
        with self.assertRaisesRegex(hot.HotError, "not to be trusted: only 0.0%"):
            hot.check_trust(totals)

    def test_a_wave_that_stops_early_does_not_fit(self) -> None:
        stream = Stream()
        stream.program(BASE)
        stream.start()
        stream.instruction(0x00)
        stream.end()
        self.assertEqual(self.walk(stream).stats["placed_waves"], 0)

    def test_the_whole_answer(self) -> None:
        stream = Stream()
        stream.program(BASE)
        stream.label("zone")
        stream.draw()
        stream.words(0x1005)
        stream.loop_wave(rounds=3, wait=500)
        payload = self.payload(stream, shader=0)
        shader = payload["shaders"][0]
        self.assertEqual(shader["passes"], [{"name": "zone", "draws": 1}])
        self.assertAlmostEqual(sum(shader["kinds"].values()), 1.0, delta=0.01)
        self.assertGreater(shader["kinds"]["texture wait"], 0.9)
        self.assertEqual(shader["instructions"][0]["address"], f"{WAIT:x}")
        self.assertTrue(shader["branches"][0]["backwards"])
        text = hot.render_hot(payload, branches=True)
        self.assertIn("pass (draws): zone (1)", text)
        self.assertIn("<- 001004 image_load", text)
        self.assertIn("no milliseconds", text)

    def test_a_shader_without_a_name_says_so(self) -> None:
        stream = Stream()
        stream.program(BASE)
        stream.loop_wave(rounds=1, wait=10)
        self.assertIn("no name", hot.render_hot(self.payload(stream)))


class RefusalTests(unittest.TestCase):
    def test_a_program_that_hangs_is_an_error(self) -> None:
        with mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("x", 1)):
            with self.assertRaisesRegex(hot.HotError, "not done after 5 seconds"):
                hot._run(["x"], 5)

    def test_another_chip_is_refused(self) -> None:
        for chip in ("GFXIP_12", "GFXIP_10_3"):
            session = CaptureSession(path=Path("x"), report={"asic_info": {"gfxip_name": chip}, "sqtt_data_chunks": []})
            with self.assertRaisesRegex(hot.HotError, chip):
                hot.hot_payload(session, HotOptions())

    def test_one_bad_engine_is_enough(self) -> None:
        with self.assertRaisesRegex(hot.HotError, "not to be trusted"):
            hot.check_trust(hot.Totals(engine_fit=[1.0, 0.94]))
        hot.check_trust(hot.Totals(engine_fit=[1.0, 0.95]))

    def test_no_packets(self) -> None:
        with self.assertRaisesRegex(hot.HotError, "instruction timing"):
            hot.check_trust(hot.Totals())


if __name__ == "__main__":
    unittest.main()
