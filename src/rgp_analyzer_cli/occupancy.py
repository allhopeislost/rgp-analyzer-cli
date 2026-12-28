"""How full the card can get with the waves of a pass, from the registers their shaders need."""

from __future__ import annotations

from typing import Any, Mapping

__all__ = ["pass_max_fill"]


def pass_max_fill(
    report: dict[str, Any],
    entries: Mapping[int, tuple[int, int]],
    program_us: Mapping[tuple[str | None, int], Mapping[int, float]],
) -> dict[str | None, float]:
    """Highest reachable share of the wave slots by pass name; a pass without an answer is left out.

    ``entries`` maps a program address to ``(code object, stage)``; ``program_us`` is ``TimelineData.program_us``.
    """
    return {}
