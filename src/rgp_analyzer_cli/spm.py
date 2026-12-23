"""SPM chunk parsing and trace-quality summarisation for RADV `.rgp` captures.

The file format is defined by Mesa's RADV writer:

* ``src/amd/common/ac_rgp.c`` (chunk layouts, derived SPM dump)
* ``src/amd/common/ac_spm.c`` (counter definitions and derived values)

Two SPM chunk kinds exist:

``SPM_DB`` (type 8, major 2)
    Raw 16-bit hardware counter samples plus a counter descriptor table.
    RADV only writes this for gfx9 and older.

``DERIVED_SPM_DB`` (type 128, tools chunk)
    Mesa-computed counter and component values as ``double`` arrays, plus
    names, descriptions, units and group membership. RADV writes this for
    gfx10 and newer (``ac_use_derived_spm_trace``), so it is the normal form
    on NAVI31.

Everything in this module is pure CPU parsing. No GPU replay is involved.

Scope warning: SPM counters are GPU-global samples taken at a fixed interval.
They are *not* per-draw, per-pipeline or per-shader measurements. The derived
percentages are computed by Mesa from block-level event counts aggregated over
the whole GPU (all active shader engines). Do not attribute a sample to a draw.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Iterable


USAGE_TYPE_NAMES = {
    1: "percent",
    2: "cycles",
    4: "bytes",
    5: "items",
}

SCOPE_GPU_GLOBAL = "gpu_global"
SCOPE_RAW_BLOCK = "gpu_block_instance"

DERIVED_HEADER_SIZE = 44
RAW_HEADER_SIZE = 40
DERIVED_GROUP_INFO_SIZE = 20
DERIVED_COUNTER_INFO_SIZE = 24
DERIVED_COMPONENT_INFO_SIZE = 20
RAW_COUNTER_INFO_SIZE = 20


class SpmParseError(ValueError):
    """Raised when an SPM chunk cannot be parsed safely."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SpmParseError(message)


def _check_range(blob_len: int, offset: int, size: int, what: str) -> None:
    if offset < 0 or size < 0 or offset + size > blob_len:
        raise SpmParseError(
            f"{what} out of bounds: offset={offset} size={size} blob_len={blob_len}"
        )


def _read_u32(blob: bytes, offset: int, end: int, what: str) -> int:
    _require(offset + 4 <= end, f"{what} truncated at offset {offset}")
    return struct.unpack_from("<I", blob, offset)[0]


def _read_u64(blob: bytes, offset: int, end: int, what: str) -> int:
    _require(offset + 8 <= end, f"{what} truncated at offset {offset}")
    return struct.unpack_from("<Q", blob, offset)[0]


def _read_text(blob: bytes, offset: int, length: int, end: int, what: str) -> str:
    _require(length >= 0, f"{what} has negative length")
    _require(offset + length <= end, f"{what} string out of bounds")
    return blob[offset : offset + length].decode("utf-8", errors="replace")


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def summarize_values(values: Iterable[float]) -> dict[str, Any]:
    """Return descriptive statistics for one counter/component sample series.

    The SPM format carries no "collected" flag. A zero sample is therefore a
    valid sample value, not proof that the counter was absent. This function
    reports sample presence, finiteness, zero-ness and constancy separately;
    callers must not collapse them into a single "measured" boolean.
    """

    series = list(values)
    finite = [float(value) for value in series if math.isfinite(float(value))]
    non_finite = len(series) - len(finite)
    ordered = sorted(finite)
    count = len(finite)
    if count == 0:
        return {
            "sample_count": len(series),
            "finite_count": 0,
            "non_finite_count": non_finite,
            "nonzero_count": 0,
            "zero_count": 0,
            "all_zero": False,
            "constant": False,
            "has_finite_samples": False,
            "collection_status": "unknown",
            "min": None,
            "max": None,
            "mean": None,
            "mean_kind": "arithmetic_sample_mean",
            "trimmed_mean": None,
            "trimmed_from_index": None,
            "trimmed_count": 0,
            "median": None,
            "p05": None,
            "p95": None,
            "stddev": None,
            "first_nonzero_index": None,
            "leading_zero_count": None,
        }

    mean = sum(ordered) / count
    variance = sum((value - mean) ** 2 for value in ordered) / count
    first_nonzero = None
    for index, value in enumerate(series):
        if math.isfinite(float(value)) and float(value) != 0.0:
            first_nonzero = index
            break
    nonzero_count = sum(1 for value in ordered if value != 0.0)
    zero_count = count - nonzero_count
    trimmed: list[float] = []
    if first_nonzero is not None:
        trimmed = [
            float(value)
            for value in series[first_nonzero:]
            if math.isfinite(float(value))
        ]
    trimmed_mean = (sum(trimmed) / len(trimmed)) if trimmed else None
    return {
        "sample_count": len(series),
        "finite_count": count,
        "non_finite_count": non_finite,
        "nonzero_count": nonzero_count,
        "zero_count": zero_count,
        "all_zero": nonzero_count == 0,
        "constant": ordered[0] == ordered[-1],
        "has_finite_samples": True,
        "collection_status": "unknown",
        "min": ordered[0],
        "max": ordered[-1],
        "mean": mean,
        "mean_kind": "arithmetic_sample_mean",
        "trimmed_mean": trimmed_mean,
        "trimmed_from_index": first_nonzero,
        "trimmed_count": len(trimmed),
        "median": _percentile(ordered, 0.5),
        "p05": _percentile(ordered, 0.05),
        "p95": _percentile(ordered, 0.95),
        "stddev": math.sqrt(variance),
        "first_nonzero_index": first_nonzero,
        "leading_zero_count": first_nonzero if first_nonzero is not None else None,
    }


def _parse_timestamps(
    blob: bytes,
    start: int,
    end: int,
    count: int,
    *,
    timestamp_frequency_hz: int | None,
    issues: list[str],
) -> dict[str, Any]:
    _require(count >= 0, "negative timestamp count")
    _require(start + count * 8 <= end, "timestamp table truncated")
    timestamps = list(struct.unpack_from(f"<{count}Q", blob, start)) if count else []
    monotonic = all(timestamps[i] <= timestamps[i + 1] for i in range(len(timestamps) - 1))
    strictly_increasing = all(
        timestamps[i] < timestamps[i + 1] for i in range(len(timestamps) - 1)
    )
    if not monotonic:
        issues.append("SPM timestamps are not monotonically non-decreasing.")
    deltas = [timestamps[i + 1] - timestamps[i] for i in range(len(timestamps) - 1)]
    duplicate_count = sum(1 for delta in deltas if delta == 0)
    non_positive_delta_count = sum(1 for delta in deltas if delta <= 0)
    if duplicate_count:
        issues.append(f"SPM timestamps contain {duplicate_count} duplicate sample timestamps.")
    positive = [delta for delta in deltas if delta > 0]
    median_delta = _percentile(sorted(float(delta) for delta in positive), 0.5) if positive else None
    frequency = timestamp_frequency_hz if timestamp_frequency_hz else None
    delta_ns = (median_delta / frequency * 1e9) if (median_delta is not None and frequency) else None
    valid_for_rates = bool(count >= 2 and monotonic and strictly_increasing and frequency)
    return {
        "count": count,
        "first": timestamps[0] if timestamps else None,
        "last": timestamps[-1] if timestamps else None,
        "samples": timestamps,
        "span_ticks": (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0,
        "span_ns": ((timestamps[-1] - timestamps[0]) / frequency * 1e9)
        if (len(timestamps) > 1 and frequency)
        else None,
        "monotonic": monotonic,
        "strictly_increasing": strictly_increasing,
        "duplicate_count": duplicate_count,
        "non_positive_delta_count": non_positive_delta_count,
        "valid_for_rates": valid_for_rates,
        "median_delta_ticks": median_delta,
        "median_delta_ns": delta_ns,
        "timestamp_frequency_hz": frequency,
        "unit": "gpu_timestamp_ticks" if frequency else "unknown_ticks",
    }


def parse_derived_spm_db_chunk(
    blob: bytes,
    chunk: dict[str, Any],
    *,
    timestamp_frequency_hz: int | None = None,
    trace_shader_core_clock_hz: int | None = None,
) -> dict[str, Any]:
    """Parse one ``DERIVED_SPM_DB`` chunk.

    The parser is deliberately strict: every offset, length and record size is
    checked against the chunk and file bounds. A malformed chunk returns a
    structured error instead of raising, so a report can distinguish
    "missing", "truncated" and "valid but empty" traces.
    """

    chunk_start = int(chunk["offset"])
    chunk_size = int(chunk["size_in_bytes"])
    file_end = len(blob)
    issues: list[str] = []

    result: dict[str, Any] = {
        "kind": "derived",
        "chunk_type": "DERIVED_SPM_DB",
        "chunk_offset": chunk_start,
        "chunk_size": chunk_size,
        "status": "invalid",
        "truncated": False,
        "issues": issues,
        "scope": SCOPE_GPU_GLOBAL,
        "sampling_interval_sclk": None,
        "timestamps": None,
        "groups": [],
        "counters": [],
        "components": [],
        "trailing_bytes": None,
    }

    if chunk_start < 0 or chunk_size < 0:
        issues.append(
            f"DERIVED_SPM_DB has invalid chunk bounds: offset={chunk_start} size={chunk_size}."
        )
        return result
    if chunk_start > file_end:
        issues.append(
            f"DERIVED_SPM_DB chunk offset {chunk_start} is beyond the file size {file_end}."
        )
        return result

    truncated = chunk_start + chunk_size > file_end
    chunk_end = min(chunk_start + chunk_size, file_end)
    result["truncated"] = truncated
    if truncated:
        issues.append(
            f"DERIVED_SPM_DB chunk claims {chunk_size} bytes but the file ends "
            f"{chunk_start + chunk_size - file_end} bytes early."
        )

    major_version = int(chunk.get("major_version", 0))
    if major_version != 0:
        issues.append(
            f"DERIVED_SPM_DB major version {major_version} is not supported by this "
            "v0 parser; refusing to interpret fields as v0."
        )
        result["status"] = "unsupported_version"
        return result

    if chunk_end - chunk_start < DERIVED_HEADER_SIZE:
        issues.append("DERIVED_SPM_DB header is truncated.")
        result["status"] = "truncated" if truncated else "invalid"
        return result

    (
        data_offset,
        flags,
        num_timestamps,
        num_groups,
        num_counters,
        num_components,
        sampling_interval,
    ) = struct.unpack_from("<IIIIIII", blob, chunk_start + 16)

    result.update(
        {
            "data_offset": data_offset,
            "flags": flags,
            "num_timestamps": num_timestamps,
            "num_groups": num_groups,
            "num_counters": num_counters,
            "num_components": num_components,
            "sampling_interval_sclk": sampling_interval,
            "sampling_interval_ns": (sampling_interval / trace_shader_core_clock_hz * 1e9)
            if trace_shader_core_clock_hz
            else None,
        }
    )

    if data_offset < DERIVED_HEADER_SIZE:
        issues.append(
            f"DERIVED_SPM_DB data_offset={data_offset} overlaps the {DERIVED_HEADER_SIZE}-byte header."
        )
        return result
    if data_offset > chunk_end - chunk_start:
        issues.append(
            f"DERIVED_SPM_DB data_offset={data_offset} exceeds chunk size {chunk_size}."
        )
        return result
    if num_timestamps <= 0:
        issues.append("DERIVED_SPM_DB contains no timestamp samples.")
        return result

    cursor = chunk_start + data_offset
    try:
        timestamps = _parse_timestamps(
            blob,
            cursor,
            chunk_end,
            num_timestamps,
            timestamp_frequency_hz=timestamp_frequency_hz,
            issues=issues,
        )
    except SpmParseError as exc:
        issues.append(str(exc))
        return result
    cursor += num_timestamps * 8
    result["timestamps"] = timestamps

    groups: list[dict[str, Any]] = []
    malformed_refs = False
    try:
        for group_index in range(num_groups):
            _require(cursor + DERIVED_GROUP_INFO_SIZE <= chunk_end, "group descriptor truncated")
            size, name_offset, name_length, description_length, group_counters = struct.unpack_from(
                "<IIIII", blob, cursor
            )
            _require(size >= DERIVED_GROUP_INFO_SIZE, f"group {group_index} size {size} too small")
            _require(cursor + size <= chunk_end, f"group {group_index} exceeds chunk")
            _require(
                name_offset >= DERIVED_GROUP_INFO_SIZE,
                f"group {group_index} name_offset {name_offset} points into its descriptor header",
            )
            _require(
                name_offset + name_length <= size,
                f"group {group_index} name exceeds record",
            )
            name = _read_text(
                blob,
                cursor + name_offset,
                name_length,
                cursor + size,
                f"group {group_index} name",
            )
            counter_ids_offset = name_offset + name_length
            _require(
                counter_ids_offset + group_counters * 4 <= size,
                f"group {group_index} counter id table exceeds record",
            )
            counter_ids = (
                list(struct.unpack_from(f"<{group_counters}I", blob, cursor + counter_ids_offset))
                if group_counters
                else []
            )
            for counter_id in counter_ids:
                if counter_id >= num_counters:
                    malformed_refs = True
                    issues.append(
                        f"group {group_index} references counter id {counter_id}, "
                        f"but only {num_counters} counters exist."
                    )
            groups.append(
                {
                    "index": group_index,
                    "name": name,
                    "description_length": description_length,
                    "counter_ids": counter_ids,
                    "size_in_bytes": size,
                }
            )
            cursor += size
    except SpmParseError as exc:
        issues.append(str(exc))
        result["groups"] = groups
        result["status"] = "truncated" if truncated else "invalid"
        return result

    result["groups"] = groups

    counters: list[dict[str, Any]] = []
    try:
        for counter_index in range(num_counters):
            _require(
                cursor + DERIVED_COUNTER_INFO_SIZE <= chunk_end,
                f"counter {counter_index} descriptor truncated",
            )
            (
                size,
                name_offset,
                name_length,
                description_length,
                component_count,
                usage_type,
            ) = struct.unpack_from("<IIIIIB", blob, cursor)
            _require(
                size >= DERIVED_COUNTER_INFO_SIZE,
                f"counter {counter_index} size {size} too small",
            )
            _require(cursor + size <= chunk_end, f"counter {counter_index} exceeds chunk")
            _require(
                name_offset >= DERIVED_COUNTER_INFO_SIZE,
                f"counter {counter_index} name_offset {name_offset} points into its descriptor header",
            )
            _require(
                name_offset + name_length + description_length + component_count * 4 <= size,
                f"counter {counter_index} strings/components exceed record",
            )
            name = _read_text(
                blob,
                cursor + name_offset,
                name_length,
                cursor + size,
                f"counter {counter_index} name",
            )
            description = _read_text(
                blob,
                cursor + name_offset + name_length,
                description_length,
                cursor + size,
                f"counter {counter_index} description",
            )
            component_ids_offset = name_offset + name_length + description_length
            component_ids = (
                list(struct.unpack_from(f"<{component_count}I", blob, cursor + component_ids_offset))
                if component_count
                else []
            )
            for component_id in component_ids:
                if component_id >= num_components:
                    malformed_refs = True
                    issues.append(
                        f"counter {counter_index} references component id {component_id}, "
                        f"but only {num_components} components exist."
                    )
            counters.append(
                {
                    "index": counter_index,
                    "name": name,
                    "description": description,
                    "usage_type": usage_type,
                    "unit": USAGE_TYPE_NAMES.get(usage_type, f"unknown_{usage_type}"),
                    "component_ids": component_ids,
                    "size_in_bytes": size,
                    "scope": SCOPE_GPU_GLOBAL,
                    "group": None,
                }
            )
            cursor += size
    except SpmParseError as exc:
        issues.append(str(exc))
        result["counters"] = counters
        result["status"] = "truncated" if truncated else "invalid"
        return result

    components: list[dict[str, Any]] = []
    try:
        for component_index in range(num_components):
            _require(
                cursor + DERIVED_COMPONENT_INFO_SIZE <= chunk_end,
                f"component {component_index} descriptor truncated",
            )
            size, name_offset, name_length, description_length, usage_type = struct.unpack_from(
                "<IIIII", blob, cursor
            )
            _require(
                size >= DERIVED_COMPONENT_INFO_SIZE,
                f"component {component_index} size {size} too small",
            )
            _require(cursor + size <= chunk_end, f"component {component_index} exceeds chunk")
            _require(
                name_offset >= DERIVED_COMPONENT_INFO_SIZE,
                f"component {component_index} name_offset {name_offset} points into its descriptor header",
            )
            _require(
                name_offset + name_length <= size,
                f"component {component_index} name exceeds record",
            )
            name = _read_text(
                blob,
                cursor + name_offset,
                name_length,
                cursor + size,
                f"component {component_index} name",
            )
            components.append(
                {
                    "index": component_index,
                    "name": name,
                    "description_length": description_length,
                    "usage_type": usage_type,
                    "unit": USAGE_TYPE_NAMES.get(usage_type, f"unknown_{usage_type}"),
                    "size_in_bytes": size,
                    "scope": SCOPE_GPU_GLOBAL,
                }
            )
            cursor += size
    except SpmParseError as exc:
        issues.append(str(exc))
        result["components"] = components
        result["status"] = "truncated" if truncated else "invalid"
        return result

    # Counter values: one double per timestamp, in counter order.
    try:
        for counter in counters:
            _require(
                cursor + num_timestamps * 8 <= chunk_end,
                f"values for counter {counter['index']} truncated",
            )
            values = struct.unpack_from(f"<{num_timestamps}d", blob, cursor)
            counter["values"] = list(values)
            counter["stats"] = summarize_values(values)
            cursor += num_timestamps * 8
    except SpmParseError as exc:
        issues.append(str(exc))
        result["counters"] = counters
        result["components"] = components
        result["status"] = "truncated" if truncated else "invalid"
        return result

    # Component values: one double per timestamp, in component order.
    try:
        for component in components:
            _require(
                cursor + num_timestamps * 8 <= chunk_end,
                f"values for component {component['index']} truncated",
            )
            values = struct.unpack_from(f"<{num_timestamps}d", blob, cursor)
            component["values"] = list(values)
            component["stats"] = summarize_values(values)
            cursor += num_timestamps * 8
    except SpmParseError as exc:
        issues.append(str(exc))
        result["counters"] = counters
        result["components"] = components
        result["status"] = "truncated" if truncated else "invalid"
        return result

    trailing = chunk_end - cursor
    result["trailing_bytes"] = trailing
    if trailing != 0:
        issues.append(f"DERIVED_SPM_DB has {trailing} trailing bytes after the value tables.")

    # Attach group names and component relationships.
    counter_to_group: dict[int, str] = {}
    for group in groups:
        for counter_id in group["counter_ids"]:
            counter_to_group.setdefault(counter_id, group["name"])
    component_by_id = {component["index"]: component for component in components}
    for counter in counters:
        counter["group"] = counter_to_group.get(counter["index"])
        counter["components"] = [
            component_by_id[component_id]
            for component_id in counter["component_ids"]
            if component_id in component_by_id
        ]
        if len(counter["components"]) != len(counter["component_ids"]):
            malformed_refs = True
            issues.append(
                f"counter {counter['index']} references {len(counter['component_ids'])} components "
                f"but only {len(counter['components'])} exist."
            )
    for component in components:
        component["used_by_counters"] = [
            counter["index"]
            for counter in counters
            if component["index"] in counter["component_ids"]
        ]

    result["counters"] = counters
    result["components"] = components
    if malformed_refs:
        result["status"] = "invalid"
    elif truncated:
        result["status"] = "truncated"
    else:
        result["status"] = "ok"
    return result


def parse_spm_db_chunk(
    blob: bytes,
    chunk: dict[str, Any],
    *,
    timestamp_frequency_hz: int | None = None,
    trace_shader_core_clock_hz: int | None = None,
) -> dict[str, Any]:
    """Parse one raw ``SPM_DB`` chunk (Mesa major version 2).

    Raw values are 16-bit hardware event counts. Their scale and meaning depend
    on the block/event id and the muxsel configuration, which is not repeated in
    this chunk. The parser therefore reports raw counts only; it does not invent
    percentages.
    """

    chunk_start = int(chunk["offset"])
    chunk_size = int(chunk["size_in_bytes"])
    file_end = len(blob)
    issues: list[str] = []

    result: dict[str, Any] = {
        "kind": "raw",
        "chunk_type": "SPM_DB",
        "chunk_offset": chunk_start,
        "chunk_size": chunk_size,
        "status": "invalid",
        "truncated": False,
        "issues": issues,
        "scope": SCOPE_RAW_BLOCK,
        "sampling_interval_sclk": None,
        "timestamps": None,
        "counters": [],
    }

    if chunk_start < 0 or chunk_size < 0:
        issues.append(f"SPM_DB has invalid chunk bounds: offset={chunk_start} size={chunk_size}.")
        return result
    if chunk_start > file_end:
        issues.append(f"SPM_DB chunk offset {chunk_start} is beyond the file size {file_end}.")
        return result

    truncated = chunk_start + chunk_size > file_end
    chunk_end = min(chunk_start + chunk_size, file_end)
    result["truncated"] = truncated
    if truncated:
        issues.append(
            f"SPM_DB chunk claims {chunk_size} bytes but the file ends "
            f"{chunk_start + chunk_size - file_end} bytes early."
        )

    major_version = int(chunk.get("major_version", 2))
    if major_version != 2:
        issues.append(
            f"SPM_DB major version {major_version} is not supported by this v2 parser; "
            "refusing to interpret fields as v2."
        )
        result["status"] = "unsupported_version"
        return result

    if chunk_end - chunk_start < RAW_HEADER_SIZE:
        issues.append("SPM_DB header is truncated.")
        result["status"] = "truncated" if truncated else "invalid"
        return result

    (
        flags,
        preamble_size,
        num_timestamps,
        num_counter_info,
        counter_info_size,
        sampling_interval,
    ) = struct.unpack_from("<IIIIII", blob, chunk_start + 16)

    result.update(
        {
            "flags": flags,
            "preamble_size": preamble_size,
            "num_timestamps": num_timestamps,
            "num_counters": num_counter_info,
            "counter_info_size": counter_info_size,
            "sampling_interval_sclk": sampling_interval,
            "sampling_interval_ns": (sampling_interval / trace_shader_core_clock_hz * 1e9)
            if trace_shader_core_clock_hz
            else None,
        }
    )

    if preamble_size < RAW_HEADER_SIZE:
        issues.append(f"SPM_DB preamble_size={preamble_size} is smaller than the header.")
        return result
    if preamble_size > chunk_end - chunk_start:
        issues.append(f"SPM_DB preamble_size={preamble_size} exceeds chunk size {chunk_size}.")
        return result
    if num_timestamps <= 0:
        issues.append("SPM_DB contains no timestamp samples.")
        return result
    if counter_info_size < RAW_COUNTER_INFO_SIZE:
        issues.append(
            f"SPM_DB counter_info_size={counter_info_size} is smaller than {RAW_COUNTER_INFO_SIZE}."
        )
        return result

    cursor = chunk_start + preamble_size
    try:
        timestamps = _parse_timestamps(
            blob,
            cursor,
            chunk_end,
            num_timestamps,
            timestamp_frequency_hz=timestamp_frequency_hz,
            issues=issues,
        )
    except SpmParseError as exc:
        issues.append(str(exc))
        return result
    cursor += num_timestamps * 8
    result["timestamps"] = timestamps

    counter_infos: list[dict[str, Any]] = []
    try:
        for index in range(num_counter_info):
            _require(cursor + counter_info_size <= chunk_end, f"counter info {index} truncated")
            block, instance, event_index, data_offset, data_size = struct.unpack_from(
                "<IIIII", blob, cursor
            )
            counter_infos.append(
                {
                    "index": index,
                    "gpu_block": block,
                    "instance": instance,
                    "event_index": event_index,
                    "data_offset": data_offset,
                    "data_size": data_size,
                    "unit": "raw_events",
                    "scope": SCOPE_RAW_BLOCK,
                }
            )
            cursor += counter_info_size
    except SpmParseError as exc:
        issues.append(str(exc))
        result["counters"] = counter_infos
        result["status"] = "truncated" if truncated else "invalid"
        return result

    # `data_offset` is relative to the end of the preamble (Mesa starts counting
    # at the first timestamp), not to the chunk start.
    value_base = chunk_start + preamble_size
    malformed_refs = False
    try:
        for counter in counter_infos:
            if counter["data_size"] != 2:
                malformed_refs = True
                issues.append(
                    f"counter {counter['index']} data_size={counter['data_size']} is not 16-bit."
                )
                counter["values"] = []
                counter["stats"] = summarize_values([])
                continue
            start = value_base + counter["data_offset"]
            _require(
                start >= cursor,
                f"raw values for counter {counter['index']} overlap the counter-info table",
            )
            _require(
                start + num_timestamps * 2 <= chunk_end,
                f"raw values for counter {counter['index']} truncated",
            )
            values = struct.unpack_from(f"<{num_timestamps}H", blob, start)
            counter["values"] = list(values)
            counter["stats"] = summarize_values(values)
    except SpmParseError as exc:
        issues.append(str(exc))
        result["counters"] = counter_infos
        result["status"] = "truncated" if truncated else "invalid"
        return result

    result["counters"] = counter_infos
    if malformed_refs:
        result["status"] = "invalid"
    elif truncated:
        result["status"] = "truncated"
    else:
        result["status"] = "ok"
    return result


def _coverage(
    spm_first: int | None,
    spm_last: int | None,
    submit_start: int | None,
    submit_end: int | None,
    *,
    timestamps_valid: bool,
) -> dict[str, Any]:
    if spm_first is None or spm_last is None or submit_start is None or submit_end is None:
        return {
            "available": False,
            "validity": "missing_timestamps_or_submit_window",
            "submit_overlap_fraction": None,
            "spm_inside_submit_fraction": None,
        }
    if not timestamps_valid:
        return {
            "available": False,
            "validity": "invalid_timestamps",
            "submit_start": submit_start,
            "submit_end": submit_end,
            "spm_start": spm_first,
            "spm_end": spm_last,
            "submit_overlap_fraction": None,
            "spm_inside_submit_fraction": None,
        }
    overlap = max(0, min(spm_last, submit_end) - max(spm_first, submit_start))
    submit_span = submit_end - submit_start
    spm_span = spm_last - spm_first
    return {
        "available": True,
        "validity": "valid",
        "submit_start": submit_start,
        "submit_end": submit_end,
        "submit_span_ticks": submit_span,
        "spm_start": spm_first,
        "spm_end": spm_last,
        "spm_span_ticks": spm_span,
        "overlap_ticks": overlap,
        "submit_overlap_fraction": (overlap / submit_span) if submit_span > 0 else None,
        "spm_inside_submit_fraction": (overlap / spm_span) if spm_span > 0 else None,
    }


def _static_lds_usage(report: dict[str, Any]) -> dict[str, Any] | None:
    """Summarise static LDS usage from code-object stage metadata.

    Used only to interpret an all-zero LDS SPM counter: if every stage declares
    ``lds_size == 0``, zero conflicts are plausible, but the derived SPM chunk
    still does not prove the counter was collected.
    """

    try:
        from .amdgpu_metadata import collect_stage_metadata

        metadata = collect_stage_metadata(report)
    except Exception:
        return None
    sizes: list[int] = []
    for item in metadata:
        for pipeline in item.get("pipelines", []):
            for stage in pipeline.get("stages", []):
                value = stage.get("lds_size")
                if isinstance(value, int):
                    sizes.append(value)
    if not sizes:
        return None
    return {
        "stage_count": len(sizes),
        "max_lds_size": max(sizes),
        "all_zero": all(value == 0 for value in sizes),
    }


def primary_submit_window(report: dict[str, Any]) -> tuple[int, int] | None:
    """Return the GPU timestamp window of the longest CMDBUF_SUBMIT event."""

    best: tuple[int, int, int] | None = None
    for chunk in report.get("queue_event_chunks", []):
        for event in chunk.get("queue_events", []):
            if event.get("event_name") != "CMDBUF_SUBMIT":
                continue
            start = event.get("gpu_timestamp_0")
            end = event.get("gpu_timestamp_1")
            if not start or not end or end <= start:
                continue
            duration = int(event.get("gpu_duration") or (end - start))
            if best is None or duration > best[2]:
                best = (int(start), int(end), duration)
    return (best[0], best[1]) if best else None


def _static_rt_usage(report: dict[str, Any]) -> dict[str, Any] | None:
    """Summarise ray-tracing stages from code-object metadata.

    This is only an indication. Vulkan ``rayQuery`` can be used inside fragment
    or compute shaders, so zero RT stages does not prove that no ray work ran.
    """

    try:
        from .amdgpu_metadata import collect_stage_metadata

        metadata = collect_stage_metadata(report)
    except Exception:
        return None
    rt_stages = {
        "raygen",
        "anyhit",
        "closesthit",
        "miss",
        "intersection",
        "callable",
    }
    stage_count = 0
    rt_stage_count = 0
    for item in metadata:
        for pipeline in item.get("pipelines", []):
            for stage in pipeline.get("stages", []):
                stage_count += 1
                if (stage.get("api_stage") or "").lower() in rt_stages:
                    rt_stage_count += 1
    if stage_count == 0:
        return None
    return {
        "stage_count": stage_count,
        "rt_stage_count": rt_stage_count,
        "has_rt_work": rt_stage_count > 0,
    }


def _rate_fields(
    values: list[float],
    timestamps: dict[str, Any],
    *,
    unit: str,
    sampling_interval_sclk: int | None,
    shader_clock_hz: int | None,
    non_finite_count: int,
) -> dict[str, Any]:
    """Derive per-interval rates, or an explicitly approximate fallback.

    SPM samples are interval aggregates. A mean(value)/mean(delta) rate assumes
    regular intervals; when timestamps are valid we instead compute each
    interval's value divided by that interval's actual elapsed time, and report
    both the arithmetic mean of those interval rates and the total-bytes /
    total-elapsed rate. The first sample has no preceding interval and is
    excluded.
    """

    result: dict[str, Any] = {
        "rate_unit": None,
        "rate_mean": None,
        "rate_median": None,
        "rate_total": None,
        "rate_interval_count": 0,
        "rate_method": "not_applicable",
        "rate_validity": "not_applicable",
        "rate_approximate": False,
        "rate_first_sample_excluded": True,
    }
    if unit not in {"bytes", "cycles"}:
        return result
    result["rate_unit"] = "bytes_per_second" if unit == "bytes" else "cycles_per_second"

    samples = timestamps.get("samples") or []
    frequency = timestamps.get("timestamp_frequency_hz")
    timestamps_valid = bool(timestamps.get("valid_for_rates")) and bool(frequency)
    if timestamps_valid and len(values) >= 2 and len(samples) == len(values):
        interval_rates: list[float] = []
        total_value = 0.0
        total_seconds = 0.0
        for index in range(1, len(values)):
            value = values[index]
            if not math.isfinite(float(value)):
                continue
            delta_ticks = samples[index] - samples[index - 1]
            if delta_ticks <= 0:
                continue
            seconds = delta_ticks / frequency
            interval_rates.append(float(value) / seconds)
            total_value += float(value)
            total_seconds += seconds
        if interval_rates:
            result.update(
                {
                    "rate_mean": sum(interval_rates) / len(interval_rates),
                    "rate_median": _percentile(sorted(interval_rates), 0.5),
                    "rate_total": (total_value / total_seconds) if total_seconds > 0 else None,
                    "rate_interval_count": len(interval_rates),
                    "rate_method": "per_interval_value_and_actual_timestamp_delta",
                    "rate_validity": "partial_non_finite"
                    if non_finite_count
                    else "valid",
                }
            )
            return result

    # No valid timestamp series: only an explicitly approximate fallback from
    # the programmed SPM interval is possible.
    if sampling_interval_sclk and shader_clock_hz:
        finite_values = [
            float(value) for value in values[1:] if math.isfinite(float(value))
        ]
        if not finite_values:
            finite_values = [float(value) for value in values if math.isfinite(float(value))]
        if finite_values:
            seconds = sampling_interval_sclk / shader_clock_hz
            mean_value = sum(finite_values) / len(finite_values)
            result.update(
                {
                    "rate_mean": mean_value / seconds,
                    "rate_median": None,
                    "rate_total": None,
                    "rate_interval_count": len(finite_values),
                    "rate_method": "programmed_interval_sclk",
                    "rate_validity": "approximate",
                    "rate_approximate": True,
                }
            )
            return result

    result["rate_validity"] = "unavailable"
    return result


def summarize_spm(
    report: dict[str, Any],
    *,
    submit_window: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Build the SPM section of a trace-quality report.

    ``submit_window`` is the ``(gpu_timestamp_0, gpu_timestamp_1)`` pair of the
    CMDBUF_SUBMIT event in the same capture. Both SPM timestamps and queue-event
    timestamps use the ASIC's GPU timestamp frequency, so the comparison is
    direct when that frequency is known.
    """

    spm = report.get("spm") or {}
    derived_chunks = spm.get("derived_chunks") or []
    raw_chunks = spm.get("raw_chunks") or []
    if submit_window is None:
        submit_window = primary_submit_window(report)
    asic = report.get("asic_info") or {}
    timestamp_frequency = asic.get("gpu_timestamp_frequency_hz") or None
    shader_clock = asic.get("trace_shader_core_clock_hz") or None

    derived = derived_chunks[0] if derived_chunks else None
    raw = raw_chunks[0] if raw_chunks else None

    notes: list[str] = []
    quality_flags: list[str] = []
    lds_usage = _static_lds_usage(report)

    if raw is None:
        notes.append(
            "Raw SPM_DB is absent. RADV writes DERIVED_SPM_DB instead for gfx10+ "
            "(Mesa ac_use_derived_spm_trace), so this is expected on NAVI31."
        )
    if derived is None:
        notes.append("No DERIVED_SPM_DB chunk is present; no SPM counters are available.")
        quality_flags.append("spm_missing")
    else:
        if derived.get("truncated"):
            quality_flags.append("spm_truncated")
        if derived.get("status") != "ok":
            quality_flags.append(f"spm_status_{derived.get('status')}")

    counters_out: list[dict[str, Any]] = []
    unusable: list[dict[str, Any]] = []
    timestamps = (
        (derived.get("timestamps") if derived else None)
        or ((raw or {}).get("timestamps"))
        or {}
    )
    timestamps_valid = bool(timestamps.get("valid_for_rates"))
    rt_usage = _static_rt_usage(report)
    if derived and derived.get("status") in {"ok", "truncated"}:
        for counter in derived.get("counters", []):
            stats = counter.get("stats") or summarize_values(counter.get("values", []))
            unit = counter.get("unit")
            entry: dict[str, Any] = {
                "name": counter.get("name"),
                "group": counter.get("group"),
                "unit": unit,
                "usage_type": counter.get("usage_type"),
                "scope": SCOPE_GPU_GLOBAL,
                "description": counter.get("description"),
                "stats": stats,
                "has_finite_samples": bool(stats.get("has_finite_samples")),
                "all_zero": bool(stats.get("all_zero")),
                "constant": bool(stats.get("constant")),
                "collection_status": "unknown",
            }
            entry.update(
                _rate_fields(
                    list(counter.get("values") or []),
                    timestamps,
                    unit=unit or "",
                    sampling_interval_sclk=derived.get("sampling_interval_sclk"),
                    shader_clock_hz=shader_clock,
                    non_finite_count=int(stats.get("non_finite_count") or 0),
                )
            )
            counters_out.append(entry)

            if not stats.get("has_finite_samples"):
                unusable.append(
                    {
                        "name": counter.get("name"),
                        "category": "no_finite_samples",
                        "reason": "the series contains no finite samples",
                        "scope": SCOPE_GPU_GLOBAL,
                    }
                )
            elif stats.get("all_zero"):
                group = (counter.get("group") or "").lower()
                if group == "ray tracing":
                    unusable.append(
                        {
                            "name": counter.get("name"),
                            "category": "ambiguous_zero",
                            "applicability": "unknown",
                            "reason": (
                                "all samples are zero; code-object metadata has no "
                                "ray-tracing stages, but Vulkan rayQuery can be used "
                                "inside fragment/compute shaders, so metadata alone is "
                                "not proof that no ray work occurred. No independent "
                                "feature/instruction/workload evidence is available."
                            ),
                            "scope": SCOPE_GPU_GLOBAL,
                        }
                    )
                elif group == "lds":
                    unusable.append(
                        {
                            "name": counter.get("name"),
                            "category": "ambiguous_zero",
                            "reason": (
                                "all samples are zero and the LDS busy-cycle component is "
                                "also zero; the format has no collected flag, so this cannot "
                                "distinguish 'no conflicts' from an uncollected source"
                            ),
                            "scope": SCOPE_GPU_GLOBAL,
                        }
                    )
                else:
                    unusable.append(
                        {
                            "name": counter.get("name"),
                            "category": "ambiguous_zero",
                            "reason": (
                                "all samples are zero; the format has no collected flag, so "
                                "zero is a valid sample value but not proof the counter was active"
                            ),
                            "scope": SCOPE_GPU_GLOBAL,
                        }
                    )
            if int(stats.get("non_finite_count") or 0) > 0:
                quality_flags.append("spm_non_finite_samples")

        if any(item.get("category") == "ambiguous_zero" for item in unusable):
            quality_flags.append("spm_ambiguous_zero_counters")
        if derived.get("trailing_bytes"):
            quality_flags.append("spm_trailing_bytes")
        if not timestamps.get("monotonic"):
            quality_flags.append("spm_timestamps_non_monotonic")
        if timestamps.get("duplicate_count"):
            quality_flags.append("spm_timestamps_duplicate")
        if not timestamps_valid:
            quality_flags.append("spm_timestamps_invalid_for_rates")

    components_out: list[dict[str, Any]] = []
    if derived and derived.get("status") in {"ok", "truncated"}:
        for component in derived.get("components", []):
            stats = component.get("stats") or summarize_values(component.get("values", []))
            components_out.append(
                {
                    "name": component.get("name"),
                    "unit": component.get("unit"),
                    "usage_type": component.get("usage_type"),
                    "scope": SCOPE_GPU_GLOBAL,
                    "used_by_counters": component.get("used_by_counters", []),
                    "stats": stats,
                    "has_finite_samples": bool(stats.get("has_finite_samples")),
                    "all_zero": bool(stats.get("all_zero")),
                    "constant": bool(stats.get("constant")),
                    "collection_status": "unknown",
                }
            )

    raw_counters_out: list[dict[str, Any]] = []
    if raw and raw.get("status") in {"ok", "truncated"}:
        for counter in raw.get("counters", []):
            raw_counters_out.append(
                {
                    "index": counter.get("index"),
                    "gpu_block": counter.get("gpu_block"),
                    "instance": counter.get("instance"),
                    "event_index": counter.get("event_index"),
                    "unit": "raw_events",
                    "scope": SCOPE_RAW_BLOCK,
                    "stats": counter.get("stats"),
                }
            )

    coverage = _coverage(
        timestamps.get("first"),
        timestamps.get("last"),
        submit_window[0] if submit_window else None,
        submit_window[1] if submit_window else None,
        timestamps_valid=timestamps_valid,
    )
    timestamps_out = {key: value for key, value in timestamps.items() if key != "samples"}

    notes.extend(
        [
            "Derived SPM values are GPU-global interval aggregates from Mesa's derived "
            "trace; they are not per-draw, per-pipeline or per-shader measurements. The "
            "SPM window can also contain other overlapping queue work.",
            "Means are arithmetic sample means over decoded SPM samples "
            "(mean_kind=arithmetic_sample_mean), not wall-time-weighted rates. "
            "trimmed_mean excludes leading zero samples by index and is not a proven "
            "steady state.",
            "Rate fields use each interval's value divided by that interval's actual "
            "timestamp delta when timestamps are valid; otherwise they are explicitly "
            "approximate or unavailable. Check rate_method and rate_validity. Mesa's "
            "byte counters include cache effects and are not DRAM bandwidth.",
            "SPM does not identify which draw or shader produced a sample. Use the "
            "SQTT stream and static code-object metadata for shader-level facts.",
        ]
    )
    if lds_usage:
        notes.append(
            f"Static stage metadata reports max lds_size={lds_usage['max_lds_size']} "
            f"across {lds_usage['stage_count']} stages. This does not prove that "
            "LDS-category instructions are absent (for example ds_bpermute/ds_swizzle), "
            "so an all-zero LDS bank-conflict counter is not a measured zero."
        )
    if derived:
        interval_sclk = derived.get("sampling_interval_sclk")
        median_delta_ns = (derived.get("timestamps") or {}).get("median_delta_ns")
        if interval_sclk and median_delta_ns and shader_clock:
            implied_clock = interval_sclk / (median_delta_ns / 1e9)
            notes.append(
                f"Programmed interval is {interval_sclk} sclk; measured median sample "
                f"spacing is {median_delta_ns:.0f} ns, implying an effective sclk of "
                f"~{implied_clock / 1e9:.3f} GHz (ASIC_INFO trace clock "
                f"{shader_clock / 1e9:.3f} GHz). Byte/second uses the measured spacing."
            )

    if derived:
        if derived.get("status") in {"ok", "truncated"}:
            spm_status = "derived_present"
        else:
            spm_status = f"derived_{derived.get('status')}"
    elif raw:
        if raw.get("status") in {"ok", "truncated"}:
            spm_status = "raw_present"
        else:
            spm_status = f"raw_{raw.get('status')}"
    else:
        spm_status = "missing"

    return {
        "status": spm_status,
        "raw_present": raw is not None,
        "derived_present": derived is not None,
        "raw_chunk_count": len(raw_chunks),
        "derived_chunk_count": len(derived_chunks),
        "source": "Mesa RADV ac_spm_get_derived_trace" if derived else None,
        "scope": SCOPE_GPU_GLOBAL,
        "timestamp_frequency_hz": timestamp_frequency,
        "trace_shader_core_clock_hz": shader_clock,
        "sampling_interval_sclk": (derived or raw or {}).get("sampling_interval_sclk"),
        "sampling_interval_ns": (derived or raw or {}).get("sampling_interval_ns"),
        "timestamps": timestamps_out,
        "timestamps_valid_for_rates": timestamps_valid,
        "coverage": coverage,
        "groups": (derived or {}).get("groups", []),
        "counters": counters_out,
        "components": components_out,
        "raw_counters": raw_counters_out,
        "unusable_counters": unusable,
        "static_lds_usage": lds_usage,
        "static_rt_usage": rt_usage,
        "quality_flags": quality_flags,
        "issues": (derived or raw or {}).get("issues", []),
        "notes": notes,
    }
