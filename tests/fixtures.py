"""Synthetic fixtures for the RGP analyzer unit tests.

These builders construct the exact on-disk layouts written by Mesa's RADV
capture code. They are intentionally small but structurally complete, so tests
exercise the real bounds checks instead of a mocked parser.
"""

from __future__ import annotations

import struct
from typing import Any


def msgpack_encode(value: Any) -> bytes:
    if value is None:
        return b"\xc0"
    if value is True:
        return b"\xc3"
    if value is False:
        return b"\xc2"
    if isinstance(value, int):
        if 0 <= value <= 0x7F:
            return bytes([value])
        if -32 <= value < 0:
            return struct.pack("b", value)
        if value >= 0:
            if value <= 0xFF:
                return b"\xcc" + struct.pack(">B", value)
            if value <= 0xFFFF:
                return b"\xcd" + struct.pack(">H", value)
            if value <= 0xFFFFFFFF:
                return b"\xce" + struct.pack(">I", value)
            return b"\xcf" + struct.pack(">Q", value)
        if value >= -0x80:
            return b"\xd0" + struct.pack(">b", value)
        if value >= -0x8000:
            return b"\xd1" + struct.pack(">h", value)
        if value >= -0x80000000:
            return b"\xd2" + struct.pack(">i", value)
        return b"\xd3" + struct.pack(">q", value)
    if isinstance(value, float):
        return b"\xcb" + struct.pack(">d", value)
    if isinstance(value, str):
        encoded = value.encode("utf-8")
        if len(encoded) <= 31:
            return bytes([0xA0 | len(encoded)]) + encoded
        if len(encoded) <= 0xFF:
            return b"\xd9" + bytes([len(encoded)]) + encoded
        return b"\xda" + struct.pack(">H", len(encoded)) + encoded
    if isinstance(value, list):
        if len(value) <= 15:
            prefix = bytes([0x90 | len(value)])
        else:
            prefix = b"\xdc" + struct.pack(">H", len(value))
        return prefix + b"".join(msgpack_encode(item) for item in value)
    if isinstance(value, dict):
        if len(value) <= 15:
            prefix = bytes([0x80 | len(value)])
        else:
            prefix = b"\xde" + struct.pack(">H", len(value))
        return prefix + b"".join(
            msgpack_encode(key) + msgpack_encode(item) for key, item in value.items()
        )
    raise TypeError(f"unsupported fixture type: {type(value)!r}")


def _chunk_header(type_id: int, size: int, major: int = 0, minor: int = 0) -> bytes:
    return struct.pack("<IHHii", type_id, minor, major, size, 0)


def build_derived_spm_chunk(
    *,
    timestamps: list[int],
    counters: list[dict[str, Any]],
    components: list[dict[str, Any]],
    groups: list[dict[str, Any]],
    sampling_interval: int = 4096,
    corrupt_offset: int | None = None,
    corrupt_group_size: int | None = None,
    corrupt_group_name_offset: int | None = None,
    major_version: int = 0,
) -> bytes:
    """Build a byte-exact DERIVED_SPM_DB chunk (Mesa ac_sqtt_dump_derived_spm)."""

    num_timestamps = len(timestamps)
    body = bytearray()
    body += struct.pack(
        "<IIIIIII",
        44,  # data_offset, relative to chunk start
        0,
        num_timestamps,
        len(groups),
        len(counters),
        len(components),
        sampling_interval,
    )
    if corrupt_offset is not None:
        body[0:4] = struct.pack("<I", corrupt_offset)
    body += b"".join(struct.pack("<Q", value) for value in timestamps)

    for group in groups:
        name = group["name"].encode()
        counter_ids = group.get("counter_ids", [])
        size = 20 + len(name) + 4 * len(counter_ids)
        if corrupt_group_size is not None:
            size = corrupt_group_size
        name_offset = 20 if corrupt_group_name_offset is None else corrupt_group_name_offset
        body += struct.pack("<IIIII", size, name_offset, len(name), 0, len(counter_ids))
        body += name
        body += b"".join(struct.pack("<I", value) for value in counter_ids)

    for counter in counters:
        name = counter["name"].encode()
        description = counter.get("description", "").encode()
        component_ids = counter.get("component_ids", [])
        size = 24 + len(name) + len(description) + 4 * len(component_ids)
        body += struct.pack(
            "<IIIIIB3x",
            size,
            24,
            len(name),
            len(description),
            len(component_ids),
            counter.get("usage_type", 1),
        )
        body += name + description
        body += b"".join(struct.pack("<I", value) for value in component_ids)

    for component in components:
        name = component["name"].encode()
        size = 20 + len(name)
        body += struct.pack("<IIIII", size, 20, len(name), 0, component.get("usage_type", 5))
        body += name

    for counter in counters:
        body += b"".join(struct.pack("<d", value) for value in counter["values"])
    for component in components:
        body += b"".join(struct.pack("<d", value) for value in component["values"])

    total_size = 16 + len(body)
    return _chunk_header(128, total_size, major=major_version) + bytes(body)


def build_raw_spm_chunk(
    *,
    timestamps: list[int],
    counters: list[dict[str, Any]],
    sampling_interval: int = 4096,
    truncate_values: bool = False,
    major_version: int = 2,
) -> bytes:
    """Build a raw SPM_DB chunk (Mesa ac_sqtt_dump_spm)."""

    num_timestamps = len(timestamps)
    counter_info_size = 20
    preamble_size = 40
    values_offset = num_timestamps * 8 + len(counters) * counter_info_size
    body = bytearray()
    body += struct.pack(
        "<IIIIII",
        0,
        preamble_size,
        num_timestamps,
        len(counters),
        counter_info_size,
        sampling_interval,
    )
    body += b"".join(struct.pack("<Q", value) for value in timestamps)
    for index, counter in enumerate(counters):
        data_offset = values_offset + index * num_timestamps * 2
        body += struct.pack(
            "<IIIII",
            counter.get("gpu_block", 0),
            counter.get("instance", 0),
            counter.get("event_index", 0),
            data_offset,
            2,
        )
    for counter in counters:
        values = counter["values"]
        if truncate_values:
            values = values[:-1]
        body += b"".join(struct.pack("<H", value) for value in values)

    total_size = 16 + len(body)
    return _chunk_header(8, total_size, major=major_version) + bytes(body)


def build_queue_event_chunk(events: list[dict[str, Any]]) -> bytes:
    """Build a minimal QUEUE_EVENT_TIMINGS chunk with one universal queue."""

    queue_info_size = 24
    event_size = 56
    body = struct.pack(
        "<IIII",
        1,
        queue_info_size,
        len(events),
        event_size * len(events),
    )
    body += struct.pack("<QQII", 1, 2, 257, 0)
    for event in events:
        body += struct.pack(
            "<IIQIIQQQQ",
            event.get("event_type", 0),
            event.get("sqtt_cb_id", 0),
            event.get("frame_index", 0),
            event.get("queue_info_index", 0),
            event.get("submit_sub_index", 0),
            event.get("api_id", 0),
            event.get("cpu_timestamp", 0),
            event.get("gpu_timestamp_0", 0),
            event.get("gpu_timestamp_1", 0),
        )
    total_size = 16 + len(body)
    return _chunk_header(5, total_size, major=1, minor=1) + bytes(body)


def build_rgp_file(chunks: list[bytes], *, chunk_offset: int = 56) -> bytes:
    header = struct.pack(
        "<IIIIiiiiiiiiii",
        0x50303042,
        1,
        6,
        0,
        chunk_offset,
        0,
        0,
        12,
        15,
        11,
        2026,
        0,
        0,
        0,
    )
    return header + b"".join(chunks)


def build_metadata_note_document(
    *,
    pipeline_hash: tuple[int, int] = (0x1122334455667788, 0x1122334455667788),
    api: str = "Vulkan",
    stages: list[dict[str, Any]] | None = None,
) -> bytes:
    stages = stages or [
        {
            "hardware_stage": ".gs",
            "api_stage": ".vertex",
            "entry_point": "_amdgpu_gs_main",
            "vgpr": 24,
            "sgpr": 108,
            "lds": 0,
            "scratch": 0,
        },
        {
            "hardware_stage": ".ps",
            "api_stage": ".pixel",
            "entry_point": "_amdgpu_ps_main",
            "vgpr": 48,
            "sgpr": 108,
            "lds": 0,
            "scratch": 0,
        },
    ]
    shaders: dict[str, Any] = {}
    hardware_stages: dict[str, Any] = {}
    for stage in stages:
        shaders[stage["api_stage"]] = {
            ".api_shader_hash": [1234, 0],
            ".hardware_mapping": [stage["hardware_stage"]],
        }
        hardware_stages[stage["hardware_stage"]] = {
            ".entry_point": stage["entry_point"],
            ".sgpr_count": stage["sgpr"],
            ".vgpr_count": stage["vgpr"],
            ".scratch_memory_size": stage["scratch"],
            ".wavefront_size": 64,
            ".lds_size": stage["lds"],
        }
    return msgpack_encode(
        {
            "amdpal.version": [2, 1],
            "amdpal.pipelines": [
                {
                    ".spill_threshold": 65535,
                    ".user_data_limit": 32,
                    ".shaders": shaders,
                    ".hardware_stages": hardware_stages,
                    ".internal_pipeline_hash": list(pipeline_hash),
                    ".api": api,
                }
            ],
        }
    )
