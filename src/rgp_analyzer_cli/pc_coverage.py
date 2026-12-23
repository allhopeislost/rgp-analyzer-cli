"""Honest PC-coverage accounting for native SQTT decode results.

Address semantics
-----------------
The decoder reports instruction records with a ``pc`` of
``(code_object_id, address)``.  The SDK header documents the address domain:

* ``code_object_id != 0``: ``address`` is an **ELF virtual address** (offset
  from the code object's load base), not an absolute GPU VA.
* ``code_object_id == 0``: ``address`` is a **raw absolute GPU VA** when the
  decoder could not attribute it to a code object.

A hotspot is only *address-resolved* when the id names a code object we
actually registered **and** the address is inside that object's executable
``.text`` range.  Everything else is reported as unresolved with a reason;
nothing is snapped to a nearest symbol or entry point, because that would
invent attribution the trace does not contain.

Address resolution is not instruction validation
------------------------------------------------
An address inside ``.text`` is *not* proof that it is the start of a decoded
instruction.  Four-byte alignment is a necessary condition on GCN/RDNA (no
instruction or literal is smaller than a dword), but it is **not** sufficient:
64-bit and 96-bit encodings and inline literals mean a dword-aligned address
can still land in the middle of an instruction.  This module therefore emits
``dword_aligned`` (never ``instruction_aligned``), always reports
``instruction_boundary_validated = False`` and
``validated_executable_instruction = False``, and keeps
``address_resolved`` as a separate field.  ``coverage_complete`` is
consequently always ``False``; the strongest true statement is
``address_coverage_complete``.

Absolute addresses and load-range ambiguity
-------------------------------------------
An absolute VA is mapped to a code object only when **exactly one** registered
load range covers it.  Overlapping or duplicate load ranges make the mapping
ambiguous (``ambiguous_absolute_loadrange``) and are never resolved by taking
the first match.  The current hotspot record carries no event timestamp, so
there is no time-based tie-breaker; a duplicate is always ambiguous.

``load_size`` is **not** an executable-range proof.  When a code object has no
validated ``.text`` bounds the result is ``range_match_only``: the address was
inside a load range, but no executable bounds were verified.  Such a record is
never cost-eligible and never reported as resolved.

Hotspot limits
--------------
``decode-sqtt`` truncates the hotspot list (``--hotspot-limit``, default 8).
Coverage over that list is therefore **observed-hotspot coverage**, not full
stream coverage.  The summary reports both the observed fraction and how much
of the decoded instruction stream those hotspots represent, plus the omitted
instruction count.  It never calls the observed count "all instructions".
"""

from __future__ import annotations

import math
from typing import Any, Iterable

PC_SENTINEL = 0x800000000000

#: Bump when the address-domain rules or the emitted schema change, so a
#: decode cache cannot reuse a summary produced by older semantics.
#: v3: strict integer input handling, unique-absolute-loadrange rule,
#: no ``load_size`` executable fallback, ``dword_aligned`` naming,
#: ``address_resolved`` vs ``validated_executable_instruction`` split.
PC_COVERAGE_SCHEMA_VERSION = 3

_REASON_LABELS = {
    "resolved": "PC falls inside a registered code object's executable range",
    "unattributed_sentinel": "decoder reported its no-attribution sentinel address",
    "zero_address_ambiguous": (
        "code_object_id 0 with address 0; cannot distinguish an unattributed "
        "code start at base 0 from missing attribution"
    ),
    "unknown_absolute_address": "absolute address is outside every registered load range",
    "ambiguous_absolute_loadrange": (
        "more than one registered load range covers this absolute address; "
        "no event timestamp is available to disambiguate"
    ),
    "range_match_only": (
        "address is inside a load range but the code object has no validated "
        ".text bounds, so no executable range was verified"
    ),
    "unknown_code_object": "code_object_id 0 with a non-sentinel address",
    "unknown_load_id": "code_object_id does not match any registered load id",
    "ambiguous_load_id": "more than one registered code object uses this load id",
    "out_of_text_range": "ELF vaddr is outside the code object's executable .text range",
    "outside_text": "absolute address maps past the code object's executable .text range",
    "unaligned_pc": "PC is not 4-byte aligned, so it cannot be an instruction boundary",
    "invalid_counts": "hitcount or total_duration is negative",
    "invalid_input": "hotspot field is not a usable integer (NaN, fractional, or non-numeric)",
    "zero_address": "address 0 with a non-zero code_object_id (legacy reason)",
}


def _strict_int(value: Any) -> tuple[int | None, str | None]:
    """Convert to ``int`` without silently truncating or coercing.

    Returns ``(number, error)``.  ``None`` means the field was absent and is
    treated as 0.  Booleans, NaN, infinities, fractional floats and
    non-numeric strings are rejected instead of being coerced, because a
    silently truncated address or count would misrepresent the trace.
    """
    if value is None:
        return 0, None
    if isinstance(value, bool):
        return None, "boolean is not an integer field"
    if isinstance(value, int):
        return value, None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None, "non-finite float"
        if not value.is_integer():
            return None, "fractional float"
        return int(value), None
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text, 10), None
        except ValueError:
            return None, "non-numeric string"
    return None, f"unsupported type {type(value).__name__}"


def _text_bounds(entry: dict[str, Any]) -> tuple[int, int, str] | None:
    """Return ``(vaddr, size, source)`` for a **validated** executable range.

    Only a real ``.text`` section qualifies.  ``load_size`` is deliberately not
    used as a fallback: a load range is not an executable range, and treating
    it as one would let a data address resolve as code.
    """
    if "text_size" not in entry and "text_vaddr" not in entry:
        return None
    size, size_error = _strict_int(entry.get("text_size"))
    if size_error or size is None or size <= 0:
        return None
    if "text_vaddr" not in entry:
        # Missing metadata is not the same as vaddr 0; do not assume either.
        return None
    vaddr, vaddr_error = _strict_int(entry.get("text_vaddr"))
    if vaddr_error or vaddr is None:
        return None
    return vaddr, size, "text_section"


def _absolute_candidates(
    address: int, entries: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Every registered load range that covers ``address``.

    All matches are collected.  Picking the first one would silently resolve
    an ambiguous mapping, which is exactly the RGP static-loader ambiguity this
    module must not paper over.
    """
    candidates: list[dict[str, Any]] = []
    for entry in entries:
        load_addr, addr_error = _strict_int(entry.get("load_addr"))
        load_size, size_error = _strict_int(entry.get("load_size"))
        if addr_error or size_error or load_addr is None or load_size is None:
            continue
        if load_size > 0 and load_addr <= address < load_addr + load_size:
            candidates.append(entry)
    return candidates


def classify_hotspot(
    hotspot: dict[str, Any],
    entries_by_load_id: dict[int, dict[str, Any]],
    *,
    ambiguous_load_ids: set[int] | frozenset[int] = frozenset(),
    all_entries: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Classify one decoder hotspot as address-resolved or unresolved.

    ``entries_by_load_id`` maps load ids to registered code objects.  The
    address domain is derived from ``code_object_id`` as documented by the SDK
    header; it is never guessed from the value alone.
    """
    input_errors: list[str] = []

    code_object_id, id_error = _strict_int(hotspot.get("code_object_id"))
    address, address_error = _strict_int(hotspot.get("address"))
    raw_hitcount, hit_error = _strict_int(hotspot.get("hitcount"))
    raw_duration, duration_error = _strict_int(hotspot.get("total_duration"))
    for name, error in (
        ("code_object_id", id_error),
        ("address", address_error),
        ("hitcount", hit_error),
        ("total_duration", duration_error),
    ):
        if error:
            input_errors.append(f"{name}: {error}")

    code_object_id = code_object_id or 0
    address = address or 0
    hitcount = raw_hitcount or 0
    duration = raw_duration or 0
    entries = list(all_entries) if all_entries is not None else list(entries_by_load_id.values())

    entry: dict[str, Any] | None = None
    relative_vaddr: int | None = None
    address_domain = "elf_vaddr" if code_object_id else "absolute"
    normalized_via_load_base = False
    bounds_source: str | None = None
    dword_aligned: bool | None = None
    load_range_matched = False

    if input_errors:
        reason = "invalid_input"
    elif hitcount < 0 or duration < 0:
        reason = "invalid_counts"
        hitcount = max(hitcount, 0)
        duration = max(duration, 0)
    elif code_object_id == 0:
        if address == PC_SENTINEL:
            reason = "unattributed_sentinel"
        elif address == 0:
            reason = "zero_address_ambiguous"
        else:
            candidates = _absolute_candidates(address, entries)
            if not candidates:
                reason = "unknown_absolute_address"
            elif len(candidates) > 1:
                reason = "ambiguous_absolute_loadrange"
            else:
                entry = candidates[0]
                load_addr, _ = _strict_int(entry.get("load_addr"))
                relative_vaddr = address - (load_addr or 0)
                normalized_via_load_base = True
                load_range_matched = True
                bounds = _text_bounds(entry)
                dword_aligned = address % 4 == 0
                if bounds is None:
                    reason = "range_match_only"
                else:
                    text_vaddr, text_size, bounds_source = bounds
                    if relative_vaddr < text_vaddr or relative_vaddr >= text_vaddr + text_size:
                        reason = "outside_text"
                    elif not dword_aligned:
                        reason = "unaligned_pc"
                    else:
                        reason = "resolved"
    else:
        if code_object_id in ambiguous_load_ids:
            reason = "ambiguous_load_id"
        else:
            entry = entries_by_load_id.get(code_object_id)
            if entry is None:
                reason = "unknown_load_id"
            else:
                bounds = _text_bounds(entry)
                if bounds is None:
                    reason = "out_of_text_range"
                else:
                    text_vaddr, text_size, bounds_source = bounds
                    relative_vaddr = address
                    dword_aligned = address % 4 == 0
                    if text_vaddr <= address < text_vaddr + text_size:
                        if not dword_aligned:
                            reason = "unaligned_pc"
                        else:
                            reason = "resolved"
                    else:
                        reason = "out_of_text_range"

    address_resolved = reason == "resolved"
    return {
        "code_object_id": code_object_id,
        "address": address,
        "address_domain": address_domain,
        "hitcount": hitcount,
        "total_duration": duration,
        "status": "resolved" if address_resolved else "unresolved",
        "reason": reason,
        "reason_label": _REASON_LABELS[reason],
        "code_object_index": int(entry["code_object_index"]) if entry and address_resolved else None,
        "relative_vaddr": relative_vaddr if address_resolved else None,
        "normalized_via_load_base": normalized_via_load_base,
        "load_range_matched": load_range_matched,
        "bounds_source": bounds_source,
        # Necessary but not sufficient for an instruction start.
        "dword_aligned": dword_aligned,
        "instruction_boundary_validated": False,
        "address_resolved": address_resolved,
        "validated_executable_instruction": False,
        "cost_eligible": address_resolved,
        "input_errors": input_errors,
    }


def summarize_pc_coverage(
    decode_json: dict[str, Any] | None,
    entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarise how much of the decoded instruction stream has a real PC.

    The returned fractions distinguish observed-hotspot coverage from
    full-stream representation.  See the module docstring.
    """
    if not decode_json:
        return {
            "schema_version": PC_COVERAGE_SCHEMA_VERSION,
            "available": False,
            "reason": "no decode result",
            "observed_hotspot_instructions": 0,
            "address_resolved_instructions": 0,
            "resolved_observed_instructions": 0,
            "unresolved_observed_instructions": 0,
            "validated_instruction_count": 0,
            "instruction_validation_performed": False,
            "decoded_instructions": 0,
            "omitted_instructions": 0,
            "coverage_fraction": None,
            "observed_hotspot_coverage_fraction": None,
            "resolved_fraction_of_decoded": None,
            "represented_instruction_fraction": None,
            "hotspot_representation_complete": False,
            "address_coverage_complete": False,
            "coverage_complete": False,
            "streams": [],
        }

    entries_by_load_id: dict[int, dict[str, Any]] = {}
    ambiguous_load_ids: set[int] = set()
    for entry in entries:
        load_id = entry.get("load_id")
        if load_id is None:
            continue
        key, key_error = _strict_int(load_id)
        if key_error or key is None:
            continue
        if key in entries_by_load_id:
            ambiguous_load_ids.add(key)
        else:
            entries_by_load_id[key] = entry

    stream_reports: list[dict[str, Any]] = []
    total_resolved = 0
    total_unresolved = 0
    total_observed = 0
    total_instructions = 0
    total_duration = 0
    resolved_duration = 0
    reason_hits: dict[str, int] = {}
    resolved_ids: set[int] = set()
    invalid_record_count = 0

    for stream in decode_json.get("streams") or []:
        resolved = 0
        unresolved = 0
        observed = 0
        stream_duration = 0
        stream_resolved_duration = 0
        stream_reasons: dict[str, int] = {}
        stream_invalid = 0
        classified = []
        for hotspot in stream.get("hotspots") or []:
            item = classify_hotspot(
                hotspot,
                entries_by_load_id,
                ambiguous_load_ids=ambiguous_load_ids,
                all_entries=entries,
            )
            classified.append(item)
            hits = item["hitcount"]
            observed += hits
            stream_duration += item["total_duration"]
            if item["reason"] in ("invalid_counts", "invalid_input"):
                stream_invalid += 1
            if item["address_resolved"]:
                resolved += hits
                stream_resolved_duration += item["total_duration"]
                resolved_ids.add(item["code_object_id"])
            else:
                unresolved += hits
            if hits > 0:
                stream_reasons[item["reason"]] = stream_reasons.get(item["reason"], 0) + hits
                reason_hits[item["reason"]] = reason_hits.get(item["reason"], 0) + hits

        stream_decoded = int(stream.get("instructions", 0) or 0)
        stream_omitted = max(stream_decoded - observed, 0)
        stream_reports.append(
            {
                "stream_index": int(stream.get("index", -1)),
                "shader_engine_index": stream.get("shader_engine_index"),
                "observed_hotspot_instructions": observed,
                "address_resolved_instructions": resolved,
                "resolved_observed_instructions": resolved,
                "unresolved_observed_instructions": unresolved,
                "decoded_instructions": stream_decoded,
                "omitted_instructions": stream_omitted,
                "observed_hotspot_coverage_fraction": (resolved / observed) if observed else None,
                "resolved_fraction_of_decoded": (resolved / stream_decoded) if stream_decoded else None,
                "represented_instruction_fraction": (observed / stream_decoded) if stream_decoded else None,
                "hotspot_representation_complete": (
                    observed == stream_decoded and stream_omitted == 0 and stream_invalid == 0
                ),
                "address_coverage_complete": stream_decoded > 0 and resolved == stream_decoded,
                "coverage_complete": False,
                "resolved_duration_fraction": (
                    stream_resolved_duration / stream_duration if stream_duration else None
                ),
                "invalid_record_count": stream_invalid,
                "reasons": stream_reasons,
                "hotspots": classified,
            }
        )
        total_resolved += resolved
        total_unresolved += unresolved
        total_observed += observed
        total_duration += stream_duration
        resolved_duration += stream_resolved_duration
        total_instructions += stream_decoded
        invalid_record_count += stream_invalid

    omitted = max(total_instructions - total_observed, 0)
    return {
        "schema_version": PC_COVERAGE_SCHEMA_VERSION,
        "available": total_observed > 0,
        "reason": None if total_observed > 0 else "decoder returned no hotspots",
        "address_domain_semantics": {
            "code_object_id_zero": "address is an absolute GPU VA",
            "code_object_id_nonzero": "address is an ELF virtual address (offset from load base)",
            "normalization": (
                "absolute addresses are normalized by subtracting the single matching "
                "load base (normalized_via_load_base=true); ELF vaddrs are never adjusted"
            ),
            "absolute_ambiguity": (
                "an absolute address that falls in more than one load range is reported "
                "as ambiguous_absolute_loadrange, never resolved by first match"
            ),
        },
        "instruction_validation": {
            "performed": False,
            "boundary_rule": (
                "4-byte alignment is checked and reported as dword_aligned; it is "
                "necessary but not sufficient for an instruction start on 64/96-bit "
                "encodings and inline literals"
            ),
            "address_resolved_is_not_validated": True,
            "stage_or_opcode_validation": "not performed",
        },
        "observed_hotspot_instructions": total_observed,
        "address_resolved_instructions": total_resolved,
        "resolved_observed_instructions": total_resolved,
        "unresolved_observed_instructions": total_unresolved,
        "validated_instruction_count": 0,
        "instruction_validation_performed": False,
        "decoded_instructions": total_instructions,
        "omitted_instructions": omitted,
        "observed_hotspot_coverage_fraction": (total_resolved / total_observed) if total_observed else None,
        "resolved_fraction_of_decoded": (total_resolved / total_instructions) if total_instructions else None,
        "represented_instruction_fraction": (total_observed / total_instructions) if total_instructions else None,
        "hotspot_representation_complete": (
            total_observed == total_instructions and omitted == 0 and invalid_record_count == 0
        ),
        "address_coverage_complete": total_instructions > 0 and total_resolved == total_instructions,
        # Kept for compatibility. Always false: no instruction-boundary or opcode
        # validation is performed, so range coverage alone cannot complete it.
        "coverage_complete": False,
        "hotspot_limit": decode_json.get("hotspot_limit"),
        "hotspot_truncated": omitted > 0,
        # Backwards-compatible aliases; these are observed-hotspot counts, not
        # full-stream counts.
        "resolved_instructions": total_resolved,
        "unresolved_instructions": total_unresolved,
        "coverage_fraction": (total_resolved / total_observed) if total_observed else None,
        "resolved_duration_fraction": (resolved_duration / total_duration) if total_duration else None,
        "resolved_code_object_ids": sorted(resolved_ids),
        "ambiguous_load_ids": sorted(ambiguous_load_ids),
        "invalid_record_count": invalid_record_count,
        "unresolved_reasons": reason_hits,
        "streams": stream_reports,
        "notes": [
            "address_resolved means the address falls inside a registered code object's "
            "validated .text range; it does not prove the address is an instruction "
            "boundary, and it does not prove which pipeline stage executed.",
            "validated_executable_instruction is always false: no instruction-boundary "
            "or opcode validation is performed, so coverage_complete is always false.",
            "coverage_fraction is over the observed hotspot list only. Use "
            "represented_instruction_fraction and omitted_instructions to see how much "
            "of the decoded stream that list covers.",
            "Unresolved hotspots are reported as-is; no nearest-symbol or entry-point "
            "guessing is applied, and no load-range fallback is treated as executable.",
        ],
    }


__all__ = [
    "PC_COVERAGE_SCHEMA_VERSION",
    "PC_SENTINEL",
    "classify_hotspot",
    "summarize_pc_coverage",
]
