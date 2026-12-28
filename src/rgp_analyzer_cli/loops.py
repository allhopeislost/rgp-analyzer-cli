"""Loops in a shader, as the waves of a capture ran them.

A loop is a branch that jumps backwards: it starts at the address jumped to and ends at the last branch that jumps
back to that address. A loop with several back jumps to its start is one loop; a loop inside another is a loop of its
own. The rounds of a loop are the hits of its first instruction that does work (an ``s_delay_alu`` is skipped) divided
by the number of waves of the shader: the average over all waves, not the count of one wave.

A forward ``s_cbranch_execz`` in a loop with its target inside the loop skips a block when no thread of the wave is
active. The rounds of the skipped block are counted the same way: the hits of its first instruction that does work,
divided by all waves of the shader. That is "some thread took part": the block ran in that many rounds of the loop.
"""

from __future__ import annotations

from typing import Any

#: Loops that ran fewer rounds a wave are left out.
MIN_ROUNDS = 1.5
#: A skipped block is shown when it holds at least this share of the wave cycles of the shader ...
GUARDED_MIN_SHARE = 0.01
#: ... and runs in fewer than this share of the rounds of its loop.
GUARDED_MAX_ROUNDS_SHARE = 0.95


def _first_working(code: Any, addresses: list[int]) -> int | None:
    """The first address in the list whose instruction is not an ``s_delay_alu``."""
    return next((address for address in addresses if code.instructions[address].kind != "-"), None)


def _hits(totals: Any, program: int, address: int) -> int:
    return totals.instructions.get((program, address), {}).get("hits", 0)


def _cycles(totals: Any, program: int, address: int) -> int:
    return totals.instructions.get((program, address), {}).get("cycles", 0)


def shader_loops(code: Any, totals: Any, program: int) -> list[dict[str, Any]]:
    """The loops of one shader that ran at least ``MIN_ROUNDS`` rounds a wave, in address order."""
    index, stage = code.entries[program]
    order = code.order.get((index, stage), [])
    place = {address: position for position, address in enumerate(order)}
    ends: dict[int, int] = {}
    for address in order:
        branch = code.instructions[address]
        if branch.kind == "b" and branch.jump and branch.jump <= address and branch.jump in place:
            ends[branch.jump] = max(ends.get(branch.jump, address), address)

    whole = totals.programs.get(program, {})
    waves, whole_cycles = whole.get("waves", 0), whole.get("cycles", 0)
    if not waves or not whole_cycles:
        return []

    found: list[dict[str, Any]] = []
    for head in sorted(ends):
        end = ends[head]
        members = order[place[head] : place[end] + 1]
        working = _first_working(code, members)
        if working is None:
            continue
        rounds = _hits(totals, program, working) / waves
        if rounds < MIN_ROUNDS:
            continue
        cycles = sum(_cycles(totals, program, address) for address in members)
        waits = sum(
            _cycles(totals, program, address)
            for address in members
            if code.instructions[address].text.startswith("s_wait")
        )
        inner = [(other, stop) for other, stop in ends.items() if head <= other and stop <= end and other != head]
        guarded: list[dict[str, Any]] = []
        for address in members:
            branch = code.instructions[address]
            if not branch.text.startswith("s_cbranch_execz") or not branch.jump:
                continue
            if any(other <= address <= stop for other, stop in inner):
                continue  # shown with the inner loop that holds this branch
            target = branch.jump
            if not address < target <= end or target not in place:
                continue
            block = order[place[address] + 1 : place[target]]
            working = _first_working(code, block)
            if working is None:
                continue
            block_rounds = _hits(totals, program, working) / waves
            block_share = sum(_cycles(totals, program, item) for item in block) / whole_cycles
            if block_share >= GUARDED_MIN_SHARE and block_rounds < GUARDED_MAX_ROUNDS_SHARE * rounds:
                guarded.append({"address": f"{address:x}", "rounds": block_rounds, "share": block_share})
        found.append(
            {
                "start": f"{head:x}",
                "end": f"{end:x}",
                "rounds": rounds,
                "share": cycles / whole_cycles,
                "wait_share": waits / cycles if cycles else 0.0,
                "guarded": guarded,
            }
        )
    return found
