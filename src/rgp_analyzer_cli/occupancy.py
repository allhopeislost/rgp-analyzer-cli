"""How full the card can get with the waves of a pass, from the registers their shaders need."""

from __future__ import annotations

from typing import Any, Mapping

from .resource_metadata import extract_resource_metadata

__all__ = ["pass_max_fill"]

#: The wave slots per SIMD at full occupancy (16 on gfx1100).
_WAVE_SLOTS = 16
#: Inverse of full fill when no shader register count is known for a small stage.
_FULL_FILL_INVERSE = 1.0
#: Stage keys of the code-object metadata, in the stage numbers of ``hot.STAGES``.
_STAGE_KEYS = ("ps", "gs", "cs")
#: A pass may use at most this share of time in stages without a known shader register count.
_UNKNOWN_SHARE = 0.05
#: Enough for every code object of a capture; the default of ten misses most shaders.
_METADATA_LIMIT = 100000


def waves_per_simd(
    vgpr_count: int,
    wavefront_size: int,
    *,
    vgprs_per_simd: int,
    vgpr_alloc_granularity: int,
    wavefronts_per_simd: int,
) -> int:
    """Waves of a shader that fit in one SIMD at once from its vector registers."""
    block = vgpr_count * (wavefront_size // 32)
    block = (block + vgpr_alloc_granularity - 1) // vgpr_alloc_granularity * vgpr_alloc_granularity
    return min(wavefronts_per_simd, vgprs_per_simd // block)


def pass_max_fill(
    report: dict[str, Any],
    entries: Mapping[int, tuple[int, int]],
    program_us: Mapping[tuple[str | None, int], Mapping[int, float]],
) -> dict[str | None, float]:
    """Highest reachable share of the wave slots by pass name; a pass without an answer is left out.

    ``entries`` maps a program address to ``(code object, stage)``; ``program_us`` is ``TimelineData.program_us``.
    """
    asic = report.get("asic_info") or {}
    vgprs_per_simd = int(asic.get("vgprs_per_simd") or 0)
    granularity = int(asic.get("vgpr_alloc_granularity") or 0)
    slots = int(asic.get("wavefronts_per_simd") or 0)
    if vgprs_per_simd <= 0 or granularity <= 0 or slots <= 0:
        return {}
    if not any(program_us.values()):
        return {}

    resources: dict[int, dict[str, Any]] = {}
    for index, item in enumerate(extract_resource_metadata(report, limit=_METADATA_LIMIT)):
        # hot.read_code numbers records across all code object databases; the parser restarts per database.
        resources[index] = item.get("stage_resources") or {}

    passes: dict[str | None, dict[int, dict[int, float]]] = {}
    for (name, stage), programs in program_us.items():
        if name is None:
            continue
        passes.setdefault(name, {})[stage] = programs

    result: dict[str | None, float] = {}
    for name, stages in passes.items():
        total_us = sum(time for programs in stages.values() for time in programs.values())
        if total_us <= 0:
            continue
        unknown_stage_us = 0.0
        weighted_sum = 0.0
        for stage, programs in stages.items():
            stage_us = sum(programs.values())
            known_us = 0.0
            known_inverse = 0.0
            for program, time in programs.items():
                if time <= 0 or program == 0:
                    continue
                entry = entries.get(program)
                if entry is None:
                    continue
                code_object, entry_stage = entry
                if not 0 <= entry_stage < len(_STAGE_KEYS):
                    continue
                stage_resource = resources.get(code_object, {}).get(_STAGE_KEYS[entry_stage])
                if not stage_resource:
                    continue
                vgpr_count = stage_resource.get("vgpr_count")
                wavefront_size = stage_resource.get("wavefront_size")
                if not isinstance(vgpr_count, int) or not isinstance(wavefront_size, int):
                    continue
                if vgpr_count <= 0 or wavefront_size <= 0 or wavefront_size % 32:
                    continue
                waves = waves_per_simd(
                    vgpr_count,
                    wavefront_size,
                    vgprs_per_simd=vgprs_per_simd,
                    vgpr_alloc_granularity=granularity,
                    wavefronts_per_simd=slots,
                )
                known_us += time
                known_inverse += time * (_WAVE_SLOTS / waves)
            if known_us > 0:
                # All wave time of the stage, also of programs whose address was not followed, gets this weight.
                weighted_sum += stage_us * (known_inverse / known_us)
            else:
                # A stage with no known shader counts as filling all slots; it may only be small.
                unknown_stage_us += stage_us
                weighted_sum += stage_us * _FULL_FILL_INVERSE
        if unknown_stage_us > _UNKNOWN_SHARE * total_us:
            continue
        result[name] = total_us / weighted_sum
    return result
