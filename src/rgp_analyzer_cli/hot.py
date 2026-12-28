"""``rgp-analyzer hot``: which instructions of which shader the waves of a RADV capture stood before.

The walk itself is done by ``native/sqtt_hot``. This module makes the table of instructions it needs, adds up the
shader engines, puts the names of the passes beside the shaders and prints the result.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .loops import shader_loops
from .models import CaptureSession, HotOptions
from .native_decode import repo_root
from .pal_elf import PalElfError, adapt_pal_elf
from .parser import materialize_code_object_payload
from .pass_markers import passes_by_program

#: Below this share of packets that landed on an instruction the figures are refused.
TRUSTED_SHARE = 0.95
SUPPORTED_CHIP = "GFXIP_11_0"
STAGES = ("pixel", "geometry", "compute")  # the numbers of the walker
_STAGE_SYMBOLS = {"_amdgpu_ps_main": 0, "_amdgpu_gs_main": 1, "_amdgpu_cs_main": 2}
_MOST_THREADS = 8
_DISASSEMBLY_SECONDS = 60
_BUILD_SECONDS = 180
_WALK_SECONDS = 120

NOTES = (
    "Cycles are the time a wave stood before an instruction, from its packet before to this one.",
    "They are added up over waves that run side by side, on one SIMD of each shader engine: no milliseconds, "
    "and no share of the frame.",
    "busy = vector instructions the other waves of that SIMD issued per cycle meanwhile. About 0.5 or more "
    "(waves of 64 threads; near 1 with 32): the unit was full and the wave queued for its turn. "
    "Near 0: the SIMD stood still, so this wait is lost time.",
)


class HotError(RuntimeError):
    """The capture cannot be answered from; the text says why."""


def _run(command: list[str], seconds: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=seconds)
    except subprocess.TimeoutExpired as error:
        raise HotError(f"{Path(command[0]).name} was not done after {seconds} seconds") from error
    except OSError as error:
        raise HotError(f"{command[0]} cannot be run: {error}") from error


# ---- instructions -----------------------------------------------------------------------------------------------

# First match counts. The letters are those of native/sqtt_hot/main.cpp.
_KINDS = (
    ("s_delay_alu", "-"),
    ("s_code_end", "E"),
    ("s_endpgm", "X"),
    ("s_load", "c"),
    ("s_buffer_load", "c"),
    ("s_cbranch", "b"),
    ("s_branch", "b"),
    ("s_setpc", "j"),
    ("s_swappc", "j"),
    ("s_sendmsg", "m"),
    ("s_barrier", "r"),
    ("s_wait", "i"),
    ("s_clause", "i"),
    ("s_nop", "i"),
    ("s_setprio", "i"),
    ("s_sleep", "i"),
    ("s_set_inst_prefetch", "i"),
    ("s_round_mode", "i"),
    ("s_denorm_mode", "i"),
    ("s_", "s"),
    ("v_", "v"),
    ("exp", "e"),
    ("lds_", "p"),
    ("ds_", "d"),
    ("image_", "t"),
    ("buffer_", "g"),
    ("tbuffer_", "g"),
    ("global_", "g"),
    ("flat_", "g"),
    ("scratch_", "g"),
)

VECTOR_LOADS, VECTOR_STORES, SCALAR_LOADS, EXPORTS = range(4)
_NO_COUNTER = -1
_WAIT_FIELDS = ((VECTOR_LOADS, "vmcnt"), (SCALAR_LOADS, "lgkmcnt"), (EXPORTS, "expcnt"))

_WAIT_NAMES = {
    "t": "texture wait",
    "g": "buffer wait",
    "c": "constant wait",
    "d": "shared memory wait",
    "m": "message wait",
    "p": "attribute wait",
    "e": "export wait",
}
_KIND_NAMES = {
    "v": "arithmetic",
    "s": "scalar",
    "b": "branch",
    "j": "branch",
    "e": "export",
    "t": "memory issue",
    "g": "memory issue",
    "c": "memory issue",
    "d": "memory issue",
    "p": "memory issue",
}


def classify(text: str) -> str:
    """The letter of an instruction; ``?`` for one the walker does not know, on which no packet fits."""
    return next((letter for prefix, letter in _KINDS if text.startswith(prefix)), "?")


def raised_counter(text: str, kind: str) -> int:
    """The wait counter an instruction raises."""
    if kind in "tg":
        writes = "_store" in text or ("_atomic" in text and not re.search(r"\bglc\b", text))
        return VECTOR_STORES if writes else VECTOR_LOADS
    if kind in "cdm":
        return SCALAR_LOADS
    return EXPORTS if kind in "ep" else _NO_COUNTER


def wait_limits(text: str) -> list[int]:
    """How many operations of each counter a wait may leave open; -1 where it does not wait."""
    limits = [_NO_COUNTER] * 4
    if text.startswith("s_waitcnt_vscnt"):
        limits[VECTOR_STORES] = int(text.rsplit(",", 1)[1], 0)
    elif text.startswith("s_waitcnt "):
        for counter, name in _WAIT_FIELDS:
            if found := re.search(rf"{name}\((\d+)\)", text):
                limits[counter] = int(found[1])
    return limits


@dataclass(frozen=True)
class Instruction:
    address: int
    size: int
    word: int
    text: str
    shader: tuple[int, int]  # code object and stage

    @property
    def kind(self) -> str:
        return classify(self.text)

    @property
    def jump(self) -> int:
        if self.kind != "b":
            return 0
        offset = self.word & 0xFFFF
        return self.address + 4 + 4 * (offset - 0x10000 if offset & 0x8000 else offset)


@dataclass
class Code:
    """All shaders of a capture, by address in the memory of the card."""

    instructions: dict[int, Instruction] = field(default_factory=dict)
    entries: dict[int, tuple[int, int]] = field(default_factory=dict)  # address: code object and stage
    order: dict[tuple[int, int], list[int]] = field(default_factory=dict)

    def add(self, instruction: Instruction) -> None:
        self.instructions[instruction.address] = instruction
        self.order.setdefault(instruction.shader, []).append(instruction.address)

    def table(self) -> str:
        lines = []
        for item in self.instructions.values():
            kind = item.kind
            limits = " ".join(map(str, wait_limits(item.text)))
            lines.append(
                f"I {item.address:x} {item.address + item.size:x} {item.jump:x} {kind} "
                f"{raised_counter(item.text, kind)} {limits}"
            )
        known = {address: stage for address, (_, stage) in self.entries.items() if address in self.instructions}
        lines += [f"P {address:x} {stage}" for address, stage in known.items()]
        return "\n".join(lines) + "\n"


_SYMBOL_LINE = re.compile(r"^[0-9a-f]+ <(.*)>:")
_INSTRUCTION_LINE = re.compile(r"^\t(.*?)\s*// ([0-9A-Fa-f]+): ([0-9A-Fa-f ]+)")


def add_disassembly(code: Code, listing: str, index: int, base: int) -> None:
    """Add the output of ``llvm-objdump -d`` for code object ``index``, loaded at ``base``."""
    stage = None
    for line in listing.splitlines():
        if symbol := _SYMBOL_LINE.match(line):
            stage = _STAGE_SYMBOLS.get(symbol[1], stage)
        elif stage is not None and (found := _INSTRUCTION_LINE.match(line)):
            words = found[3].split()
            address = base + int(found[2], 16)
            code.add(Instruction(address, 4 * len(words), int(words[0], 16), found[1].strip(), (index, stage)))


def _objdump(tool: str | None) -> str:
    for name in (tool, "llvm-objdump-18", "llvm-objdump"):
        if name and (path := shutil.which(name)):
            return path
    raise HotError("llvm-objdump not found")


def _hash_in_metadata(value: int) -> bytes:
    """How a hash stands in the msgpack metadata of a code object: a 64-bit unsigned number, highest byte first."""
    return b"\xcf" + value.to_bytes(8, "big")


def _load_addresses(report: dict[str, Any], records: list[dict[str, Any]]) -> dict[int, int]:
    """Where each code object was loaded: the loader names it by a hash that stands in the object itself."""
    addresses: dict[int, int] = {}
    events = [event for chunk in report["loader_events"] for event in chunk["records"]]
    events = [event for event in events if event["loader_event_type"] == 0]
    payloads = [materialize_code_object_payload(report, record) for record in records]
    for position, event in enumerate(events):
        name = _hash_in_metadata(event["code_object_hash"][0])
        near = [position] if position < len(payloads) else []  # both lists normally have the same order
        for index in [*near, *range(len(payloads))]:
            if index not in addresses and name in payloads[index]:
                addresses[index] = event["base_address"]
                break
    return addresses


def read_code(report: dict[str, Any], tool: str | None = None) -> Code:
    """Disassemble every loaded code object of the capture."""
    objdump = _objdump(tool)
    records = [record for database in report["code_object_databases"] for record in database["records"]]
    addresses = _load_addresses(report, records)

    def disassemble(index: int, folder: Path) -> str:
        try:
            payload, info = adapt_pal_elf(materialize_code_object_payload(report, records[index]))
        except PalElfError as error:
            raise HotError(f"code object {index} cannot be read: {error}") from error
        path = folder / f"{index}.elf"
        path.write_bytes(payload)
        command = [objdump, "-d", f"--mcpu={info['gfx_target']}", str(path)]
        run = _run(command, _DISASSEMBLY_SECONDS)
        if run.returncode:
            raise HotError(f"llvm-objdump failed on code object {index}: {run.stderr.strip()}")
        return run.stdout

    code = Code()
    with tempfile.TemporaryDirectory(prefix="rgp-analyzer-hot-") as folder, ThreadPoolExecutor(_threads()) as pool:
        listings = pool.map(lambda index: disassemble(index, Path(folder)), addresses)
        for (index, base), listing in zip(addresses.items(), listings):
            add_disassembly(code, listing, index, base)
            for symbol in records[index]["elf"].get("symbols", []):
                if symbol["name"] in _STAGE_SYMBOLS:
                    code.entries[base + symbol["value"]] = (index, _STAGE_SYMBOLS[symbol["name"]])
    if not code.entries:
        raise HotError("the capture holds no shader with a load address")
    return code


def _threads() -> int:
    return min(_MOST_THREADS, os.cpu_count() or 1)


# ---- the walker ------------------------------------------------------------------------------------------------


def walker_path(helper: Path | None = None, build: bool = False) -> Path:
    """The walker, built first when it is missing or older than its source."""
    if helper is not None:
        return helper
    folder = repo_root() / "native" / "sqtt_hot"
    path = folder / "build" / "sqtt-hot"
    if build or not path.exists() or path.stat().st_mtime < (folder / "main.cpp").stat().st_mtime:
        run = _run([str(folder / "build.sh")], _BUILD_SECONDS)
        if run.returncode:
            raise HotError(f"the walker cannot be built:\n{run.stdout}{run.stderr}")
    return path


@dataclass
class Totals:
    """The result of the walker, added up over the shader engines."""

    stats: Counter[str] = field(default_factory=Counter)
    engine_fit: list[float] = field(default_factory=list)
    programs: dict[int, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    instructions: dict[tuple[int, int], Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    #: By shader and wait: the instructions waited for, 0 when nothing was open.
    waits: dict[tuple[int, int], dict[int, Counter[str]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(Counter))
    )
    markers: list[tuple[str, int, int]] = field(default_factory=list)

    def add(self, output: str) -> None:
        stats: Counter[str] = Counter()
        for line in output.splitlines():
            kind, *fields = line.split("\t")
            if kind == "S":
                stats[fields[0]] = int(fields[1])
            elif kind == "M":
                self.markers.append((fields[0], int(fields[1]), int(fields[2], 16)))
            elif kind == "P":
                names = ("waves", "threads", "cycles", "packets", "ambiguous", "vector")
                self._sum(self.programs[int(fields[0], 16)], names, fields[1:])
            elif kind == "I":
                key = (int(fields[0], 16), int(fields[1], 16))
                self._sum(self.instructions[key], ("hits", "cycles", "vector", "taken", "empty"), fields[2:])
            elif kind == "W":
                wait = (int(fields[0], 16), int(fields[1], 16))
                self._sum(self.waits[wait][int(fields[2], 16)], ("hits", "cycles"), fields[3:])
        if every := stats["packets"] + stats["orphans"]:
            self.engine_fit.append(stats["placed_packets"] / every)
        self.stats.update(stats)

    @staticmethod
    def _sum(into: Counter[str], names: tuple[str, ...], values: list[str]) -> None:
        for name, value in zip(names, values, strict=True):
            into[name] += int(value)


def walk(capture: Path, streams: list[tuple[int, int]], code: Code, walker: Path) -> Totals:
    """Run the walker on every stream, given as offset and size in the file."""
    totals = Totals()
    with tempfile.TemporaryDirectory(prefix="rgp-analyzer-hot-") as folder:
        table = Path(folder) / "table"
        table.write_text(code.table())

        def run(number: int) -> str:
            offset, size = streams[number]
            command = [str(walker), str(table), str(capture), str(offset), str(size)]
            if number == 0:
                command.append("--markers")  # every engine carries the same ones
            result = _run(command, _WALK_SECONDS)
            if result.returncode:
                raise HotError(f"the walker failed on stream {number}: {result.stderr.strip()}")
            return result.stdout

        with ThreadPoolExecutor(_threads()) as pool:
            for output in pool.map(run, range(len(streams))):
                totals.add(output)
    return totals


def check_trust(totals: Totals) -> None:
    if not totals.engine_fit:
        raise HotError("no instruction packets in the capture: was it made with instruction timing on?")
    worst = min(totals.engine_fit)
    if worst < TRUSTED_SHARE:
        raise HotError(
            f"not to be trusted: only {worst:.1%} of the packets of the worst engine fit an instruction of a shader "
            f"(at least {TRUSTED_SHARE:.0%} needed)"
        )


# ---- the answer ------------------------------------------------------------------------------------------------


def _ratio(part: float, whole: float) -> float:
    return part / whole if whole else 0.0


def _time_kind(code: Code, totals: Totals, program: int, address: int) -> Counter[str]:
    """The cycles before one instruction, by what they were spent on."""
    instruction = code.instructions[address]
    cycles = totals.instructions[program, address]["cycles"]
    if not instruction.text.startswith("s_wait"):
        return Counter({_KIND_NAMES.get(instruction.kind, "other"): cycles})
    kinds: Counter[str] = Counter()
    for target, cost in _targets(totals, program, address):
        name = _WAIT_NAMES.get(code.instructions[target].kind, "other wait") if target else "other wait"
        kinds[name] += cost["cycles"]
        cycles -= cost["cycles"]
    if cycles:
        kinds["other wait"] += cycles
    return kinds


def _targets(totals: Totals, program: int, address: int) -> list[tuple[int, Counter[str]]]:
    return sorted(totals.waits.get((program, address), {}).items(), key=lambda item: -item[1]["cycles"])


def _surroundings(code: Code, address: int, context: int) -> list[dict[str, Any]]:
    order = code.order[code.instructions[address].shader]
    place = order.index(address)
    around = order[max(0, place - context) : place + context + 1]
    return [{"address": f"{item:x}", "text": code.instructions[item].text, "this": item == address} for item in around]


def _describe_instruction(code: Code, totals: Totals, program: int, address: int, context: int) -> dict[str, Any]:
    cost = totals.instructions[program, address]
    whole = totals.programs[program]
    item: dict[str, Any] = {
        "address": f"{address:x}",
        "text": code.instructions[address].text,
        "share": _ratio(cost["cycles"], whole["cycles"]),
        "cycles": cost["cycles"],
        "hits": cost["hits"],
        "hits_per_wave": _ratio(cost["hits"], whole["waves"]),
        "cycles_each": _ratio(cost["cycles"], cost["hits"]),
        "busy": _ratio(cost["vector"], cost["cycles"]),
        "empty_share": _ratio(cost["empty"], cost["hits"]),
        "waits_for": [
            {
                "address": f"{target:x}",
                "text": code.instructions[target].text,
                "share": _ratio(part["hits"], cost["hits"]),
            }
            for target, part in _targets(totals, program, address)
            if target
        ],
    }
    if context:
        item["surroundings"] = _surroundings(code, address, context)
    return item


def _describe_shader(
    code: Code, totals: Totals, program: int, all_cycles: int, passes: Counter[str], options: HotOptions
) -> dict[str, Any]:
    index, stage = code.entries[program]
    counted = STAGES[stage] != "geometry"  # there the wave start does not hold the number of threads
    whole = totals.programs[program]
    hit = {address: cost for (owner, address), cost in totals.instructions.items() if owner == program}
    kinds: Counter[str] = Counter()
    for address in hit:
        kinds.update(_time_kind(code, totals, program, address))
    dearest = sorted(hit, key=lambda address: (-hit[address]["cycles"], address))[: options.top]
    context = options.context if options.context is not None else 3 if options.shader is not None else 0
    return {
        "code_object": index,
        "stage": STAGES[stage],
        "entry": f"{program:x}",
        "passes": [{"name": name, "draws": draws} for name, draws in passes.most_common()],
        "waves": whole["waves"],
        "threads": whole["threads"] if counted else None,
        "cycles": whole["cycles"],
        "share": _ratio(whole["cycles"], all_cycles),
        "cycles_per_thread": _ratio(whole["cycles"], whole["threads"]) if counted else None,
        "busy": _ratio(whole["vector"], whole["cycles"]),
        "ambiguous_share": _ratio(whole["ambiguous"], whole["waves"]),
        "instructions_in_code": len(code.order[index, stage]),
        "instructions_per_wave": _ratio(whole["packets"], whole["waves"]),
        "kinds": {name: _ratio(cycles, whole["cycles"]) for name, cycles in kinds.most_common() if cycles},
        "instructions": [_describe_instruction(code, totals, program, address, context) for address in dearest],
        "branches": [
            {
                "address": f"{address:x}",
                "text": code.instructions[address].text,
                "hits": hit[address]["hits"],
                "taken_share": _ratio(hit[address]["taken"], hit[address]["hits"]),
                "backwards": code.instructions[address].jump <= address,
            }
            for address in sorted(hit)
            if code.instructions[address].kind == "b"
        ],
        "loops": shader_loops(code, totals, program),
    }


def _check_capture(report: dict[str, Any]) -> list[tuple[int, int]]:
    """The streams of the capture as offset and size, or an error when this chip or file is not for us."""
    chip = (report.get("asic_info") or {}).get("gfxip_name", "unknown")
    if chip != SUPPORTED_CHIP:
        raise HotError(f"the capture is of a {chip} chip; only {SUPPORTED_CHIP} (gfx1100 and its family) is known")
    streams = [(chunk["payload_offset"], chunk["size"]) for chunk in report["sqtt_data_chunks"] if chunk["size"] > 0]
    if not streams:
        raise HotError("the capture holds no thread trace")
    return streams


def hot_payload(session: CaptureSession, options: HotOptions) -> dict[str, Any]:
    report = session.report
    streams = _check_capture(report)
    code = read_code(report, options.isa_tool)
    totals = walk(session.path, streams, code, walker_path(options.helper, options.build_helper))
    check_trust(totals)

    known = {index for index, _ in code.entries.values()}
    if options.shader is not None and options.shader not in known:
        raise HotError(f"the capture has no code object {options.shader}")
    passes = passes_by_program(totals.markers)
    all_cycles = sum(cost["cycles"] for cost in totals.programs.values()) + totals.stats["unplaced_cycles"]
    programs = [
        program
        for program in sorted(totals.programs, key=lambda item: (-totals.programs[item]["cycles"], item))
        if (options.shader is None or code.entries[program][0] == options.shader)
        and (options.stage is None or STAGES[code.entries[program][1]] == options.stage)
    ]
    shown = programs if options.shader is not None else programs[: options.shaders]
    return {
        "file": str(session.path),
        "chip": SUPPORTED_CHIP,
        "engines": len(streams),
        "waves": totals.stats["waves"],
        "packets": totals.stats["packets"] + totals.stats["orphans"],
        "fit": _ratio(totals.stats["placed_packets"], totals.stats["packets"] + totals.stats["orphans"]),
        "fit_worst_engine": min(totals.engine_fit),
        "unknown_packets": totals.stats["unknown"],
        "wave_cycles": all_cycles,
        "shaders_that_ran": len(programs),
        "notes": list(NOTES),
        "shaders": [
            _describe_shader(code, totals, program, all_cycles, passes.get(program, Counter()), options)
            for program in shown
        ],
    }


# ---- text -----------------------------------------------------------------------------------------------------

_PASSES_SHOWN = 4


def _pass_names(shader: dict[str, Any]) -> str:
    names = [f"{item['name'] or '(outside any label)'} ({item['draws']})" for item in shader["passes"]]
    if not names:
        return "no name: no draw or dispatch with this shader in the stream"
    more = len(names) - _PASSES_SHOWN
    return ", ".join(names[:_PASSES_SHOWN]) + (f" and {more} more" if more > 0 else "")


def _render_instruction(item: dict[str, Any]) -> list[str]:
    line = (
        f"  {item['share']:6.1%} {item['cycles_each']:7.0f} cycles x{item['hits_per_wave']:<6.1f} "
        f"busy {item['busy']:.2f}  {item['address'][-6:]}  {item['text']}"
    )
    if item["waits_for"]:
        target = item["waits_for"][0]
        line += f"  <- {target['address'][-6:]} {target['text']}"
        if target["share"] < 0.995:
            line += f" ({target['share']:.0%} of the times)"
    if item["empty_share"] >= 0.005:
        line += f"  [no thread left: {item['empty_share']:.0%}]"
    around = [
        f"        {'>' if near['this'] else ' '} {near['address'][-6:]}  {near['text']}"
        for near in item.get("surroundings", [])
    ]
    return [line, *around]


def render_hot(payload: dict[str, Any], *, branches: bool = False) -> str:
    lines = [
        f"{Path(payload['file']).name}: {payload['waves']} waves on one SIMD of {payload['engines']} engines, "
        f"{payload['fit']:.2%} of {payload['packets']} packets on an instruction "
        f"(worst engine {payload['fit_worst_engine']:.2%})",
        *(f"- {note}" for note in payload["notes"]),
    ]
    for shader in payload["shaders"]:
        kinds = ", ".join(f"{name} {share:.0%}" for name, share in shader["kinds"].items() if share >= 0.005)
        threads = (
            f"{shader['threads']} threads, {shader['cycles_per_thread']:.0f} cycles a thread, "
            if shader["threads"] is not None
            else ""
        )
        lines += [
            "",
            f"object {shader['code_object']} {shader['stage']}: {shader['share']:.1%} of all wave cycles; "
            f"pass (draws): {_pass_names(shader)}",
            f"  {shader['waves']} waves, {threads}"
            f"{shader['instructions_per_wave']:.0f} instructions a wave (code {shader['instructions_in_code']}), "
            f"busy {shader['busy']:.2f}",
            f"  {kinds}",
        ]
        if shader["ambiguous_share"] >= 0.005:
            lines.append(f"  {shader['ambiguous_share']:.0%} of its waves also fit another shader bound shortly before")
        lines.append("   share    each        a wave")
        for item in shader["instructions"]:
            lines += _render_instruction(item)
        if shader.get("loops"):
            lines.append("  loops: rounds a wave, share of its wave cycles and of that in s_wait")
            for loop in shader["loops"]:
                lines.append(
                    f"    {loop['start'][-6:]}-{loop['end'][-6:]}  {loop['rounds']:5.1f} rounds  "
                    f"{loop['share']:5.1%} of wave cycles, {loop['wait_share']:4.0%} in s_wait"
                )
                lines += [
                    f"      behind s_cbranch_execz at {guard['address'][-6:]}: ran in "
                    f"{guard['rounds']:.1f} of {loop['rounds']:.1f} rounds (some thread took part)"
                    for guard in loop["guarded"]
                ]
        if branches and shader["branches"]:
            lines.append("  branches: times, taken")
            lines += [
                f"    {item['hits']:8d} {item['taken_share']:6.1%}  {item['address'][-6:]}  {item['text']}"
                f"{'  (back: a loop)' if item['backwards'] else ''}"
                for item in shader["branches"]
            ]
    if not payload["shaders"]:
        lines += ["", "no wave of this shader or stage ran on the traced SIMDs"]
    return "\n".join(lines)
