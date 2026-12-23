from __future__ import annotations

import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .spm import parse_derived_spm_db_chunk, parse_spm_db_chunk


SQTT_FILE_MAGIC_NUMBER = 0x50303042

CHUNK_TYPE_NAMES = {
    0: "ASIC_INFO",
    1: "SQTT_DESC",
    2: "SQTT_DATA",
    3: "API_INFO",
    4: "RESERVED",
    5: "QUEUE_EVENT_TIMINGS",
    6: "CLOCK_CALIBRATION",
    7: "CPU_INFO",
    8: "SPM_DB",
    9: "CODE_OBJECT_DATABASE",
    10: "CODE_OBJECT_LOADER_EVENTS",
    11: "PSO_CORRELATION",
    12: "INSTRUMENTATION_TABLE",
    128: "DERIVED_SPM_DB",
}

QUEUE_EVENT_TYPE_NAMES = {
    0: "CMDBUF_SUBMIT",
    1: "SIGNAL_SEMAPHORE",
    2: "WAIT_SEMAPHORE",
    3: "PRESENT",
}

QUEUE_TYPE_NAMES = {
    0: "UNKNOWN",
    1: "UNIVERSAL",
    2: "COMPUTE",
    3: "DMA",
}

ENGINE_TYPE_NAMES = {
    0: "UNKNOWN",
    1: "UNIVERSAL",
    2: "COMPUTE",
    3: "EXCLUSIVE_COMPUTE",
    4: "DMA",
    7: "HIGH_PRIORITY_UNIVERSAL",
    8: "HIGH_PRIORITY_GRAPHICS",
}

LOADER_EVENT_TYPE_NAMES = {
    0: "LOAD_TO_GPU_MEMORY",
    1: "UNLOAD_FROM_GPU_MEMORY",
}

ELF_SECTION_TYPE_NAMES = {
    0: "NULL",
    1: "PROGBITS",
    2: "SYMTAB",
    3: "STRTAB",
    4: "RELA",
    5: "HASH",
    6: "DYNAMIC",
    7: "NOTE",
    8: "NOBITS",
    9: "REL",
    11: "DYNSYM",
}


@dataclass
class ChunkHeader:
    offset: int
    type_id: int
    type_name: str
    index: int
    major_version: int
    minor_version: int
    size_in_bytes: int
    end_offset: int = 0
    truncated: bool = False


def _read_c_string(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def _extract_strings(blob: bytes, min_length: int = 4, limit: int = 20) -> list[str]:
    strings: list[str] = []
    current = bytearray()
    for byte in blob:
        if 32 <= byte <= 126:
            current.append(byte)
        else:
            if len(current) >= min_length:
                strings.append(current.decode("ascii", errors="replace"))
                if len(strings) >= limit:
                    return strings
            current.clear()
    if len(current) >= min_length and len(strings) < limit:
        strings.append(current.decode("ascii", errors="replace"))
    return strings


def _read_pascal_blob(blob: bytes, offset: int, size: int) -> bytes:
    end = min(len(blob), offset + size)
    return blob[offset:end]


def _parse_elf(code: bytes) -> dict[str, Any]:
    if len(code) < 64 or code[:4] != b"\x7fELF":
        return {"valid_elf": False}
    if code[4] != 2 or code[5] != 1:
        return {"valid_elf": False, "reason": "unsupported_elf_class_or_endianness"}

    (
        _e_type,
        _e_machine,
        _e_version,
        e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        _e_ehsize,
        _e_phentsize,
        _e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", code, 16)

    sections = []
    raw_sections = []
    for index in range(e_shnum):
        sh_offset = e_shoff + index * e_shentsize
        if sh_offset + 64 > len(code):
            break
        raw = struct.unpack_from("<IIQQQQIIQQ", code, sh_offset)
        raw_sections.append(raw)

    section_name_table = b""
    if 0 <= e_shstrndx < len(raw_sections):
        sh = raw_sections[e_shstrndx]
        section_name_table = _read_pascal_blob(code, sh[4], sh[5])

    def section_name(name_offset: int) -> str:
        if not section_name_table or name_offset >= len(section_name_table):
            return ""
        return _read_c_string(section_name_table[name_offset:])

    for index, raw in enumerate(raw_sections):
        (
            sh_name,
            sh_type,
            sh_flags,
            sh_addr,
            sh_offset,
            sh_size,
            sh_link,
            sh_info,
            sh_addralign,
            sh_entsize,
        ) = raw
        sections.append(
            {
                "index": index,
                "name": section_name(sh_name),
                "type": sh_type,
                "type_name": ELF_SECTION_TYPE_NAMES.get(sh_type, f"UNKNOWN_{sh_type}"),
                "flags": sh_flags,
                "addr": sh_addr,
                "offset": sh_offset,
                "size": sh_size,
                "link": sh_link,
                "info": sh_info,
                "addralign": sh_addralign,
                "entsize": sh_entsize,
            }
        )

    symbols = []
    section_bytes = {
        section["index"]: _read_pascal_blob(code, section["offset"], section["size"]) for section in sections
    }
    for section in sections:
        if section["type_name"] not in {"SYMTAB", "DYNSYM"}:
            continue
        if section["entsize"] == 0 or section["link"] not in section_bytes:
            continue
        string_table = section_bytes[section["link"]]
        symbol_blob = section_bytes[section["index"]]
        count = min(len(symbol_blob) // section["entsize"], 128)
        for idx in range(count):
            sym_offset = idx * section["entsize"]
            if sym_offset + 24 > len(symbol_blob):
                break
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", symbol_blob, sym_offset
            )
            name = _read_c_string(string_table[st_name:]) if st_name < len(string_table) else ""
            if name:
                symbols.append(
                    {
                        "name": name,
                        "info": st_info,
                        "other": st_other,
                        "shndx": st_shndx,
                        "value": st_value,
                        "size": st_size,
                    }
                )

    notes = []
    for section in sections:
        if section["type_name"] != "NOTE":
            continue
        note_blob = section_bytes[section["index"]]
        cursor = 0
        while cursor + 12 <= len(note_blob):
            namesz, descsz, note_type = struct.unpack_from("<III", note_blob, cursor)
            cursor += 12
            name_blob = _read_pascal_blob(note_blob, cursor, namesz)
            cursor += (namesz + 3) & ~3
            desc_offset = cursor
            desc_blob = _read_pascal_blob(note_blob, cursor, descsz)
            cursor += (descsz + 3) & ~3
            notes.append(
                {
                    "name": _read_c_string(name_blob),
                    "type": note_type,
                    "desc_size": len(desc_blob),
                    "desc_offset": section["offset"] + desc_offset,
                }
            )
            if len(notes) >= 32:
                break

    return {
        "valid_elf": True,
        "entry": e_entry,
        "program_header_offset": e_phoff,
        "section_header_offset": e_shoff,
        "flags": e_flags,
        "required_size": e_shoff + e_shentsize * e_shnum,
        "section_count": len(sections),
        "sections": sections,
        "symbols": symbols[:64],
        "notes": notes,
    }


def materialize_code_object_payload(report: dict[str, Any], record: dict[str, Any], pad_elf: bool = True) -> bytes:
    blob = report["_blob"]
    payload_offset = record["payload_offset"]
    payload_size = record["payload_size"]
    payload = bytearray(blob[payload_offset : payload_offset + payload_size])
    elf = record.get("elf", {})
    if pad_elf and elf.get("valid_elf"):
        required_size = int(elf.get("required_size", len(payload)))
        if len(payload) < required_size:
            payload.extend(b"\x00" * (required_size - len(payload)))
    return bytes(payload)


def parse_file_header(blob: bytes) -> dict[str, Any]:
    if len(blob) < 56:
        raise ValueError("file too small for sqtt_file_header")

    fields = struct.unpack_from("<IIIIiiiiiiiiii", blob, 0)
    (
        magic,
        version_major,
        version_minor,
        flags,
        chunk_offset,
        second,
        minute,
        hour,
        day_in_month,
        month,
        year,
        day_in_week,
        day_in_year,
        is_daylight_savings,
    ) = fields

    return {
        "magic": magic,
        "magic_hex": f"0x{magic:08x}",
        "valid_magic": magic == SQTT_FILE_MAGIC_NUMBER,
        "version_major": version_major,
        "version_minor": version_minor,
        "flags": flags,
        "chunk_offset": chunk_offset,
        "timestamp": {
            "year": year + 1900,
            "month": month + 1,
            "day": day_in_month,
            "hour": hour,
            "minute": minute,
            "second": second,
            "day_in_week": day_in_week,
            "day_in_year": day_in_year,
            "is_daylight_savings": is_daylight_savings,
        },
    }


def parse_chunk_header(blob: bytes, offset: int) -> ChunkHeader:
    if offset + 16 > len(blob):
        raise ValueError(f"truncated chunk header at offset {offset}")

    chunk_id_raw, minor_version, major_version, size_in_bytes, _padding = struct.unpack_from(
        "<IHHii", blob, offset
    )
    type_id = chunk_id_raw & 0xFF
    index = (chunk_id_raw >> 8) & 0xFF

    return ChunkHeader(
        offset=offset,
        type_id=type_id,
        type_name=CHUNK_TYPE_NAMES.get(type_id, f"UNKNOWN_{type_id}"),
        index=index,
        major_version=major_version,
        minor_version=minor_version,
        size_in_bytes=size_in_bytes,
    )


def _parse_queue_event_timings(blob: bytes, chunk: ChunkHeader) -> dict[str, Any]:
    body_offset = chunk.offset + 16
    (
        queue_info_record_count,
        queue_info_table_size,
        queue_event_record_count,
        queue_event_table_size,
    ) = struct.unpack_from("<IIII", blob, body_offset)

    cursor = body_offset + 16
    queue_infos = []
    for _ in range(queue_info_record_count):
        queue_id, queue_context, hardware_info, reserved = struct.unpack_from("<QQII", blob, cursor)
        queue_type = hardware_info & 0xFF
        engine_type = (hardware_info >> 8) & 0xFF
        queue_infos.append(
            {
                "queue_id": queue_id,
                "queue_context": queue_context,
                "hardware_info_raw": hardware_info,
                "queue_type": queue_type,
                "queue_type_name": QUEUE_TYPE_NAMES.get(queue_type, f"UNKNOWN_{queue_type}"),
                "engine_type": engine_type,
                "engine_type_name": ENGINE_TYPE_NAMES.get(engine_type, f"UNKNOWN_{engine_type}"),
                "reserved": reserved,
            }
        )
        cursor += 24

    queue_events = []
    for _ in range(queue_event_record_count):
        (
            event_type,
            sqtt_cb_id,
            frame_index,
            queue_info_index,
            submit_sub_index,
            api_id,
            cpu_timestamp,
            gpu_timestamp_0,
            gpu_timestamp_1,
        ) = struct.unpack_from("<IIQIIQQQQ", blob, cursor)
        queue_events.append(
            {
                "event_type": event_type,
                "event_name": QUEUE_EVENT_TYPE_NAMES.get(event_type, f"UNKNOWN_{event_type}"),
                "sqtt_cb_id": sqtt_cb_id,
                "frame_index": frame_index,
                "queue_info_index": queue_info_index,
                "submit_sub_index": submit_sub_index,
                "api_id": api_id,
                "cpu_timestamp": cpu_timestamp,
                "gpu_timestamp_0": gpu_timestamp_0,
                "gpu_timestamp_1": gpu_timestamp_1,
                "gpu_duration": (
                    gpu_timestamp_1 - gpu_timestamp_0
                    if event_type == 0 and gpu_timestamp_1 >= gpu_timestamp_0
                    else 0
                ),
                "gpu_duration_available": bool(
                    event_type == 0 and gpu_timestamp_1 >= gpu_timestamp_0
                ),
            }
        )
        cursor += 56

    return {
        "queue_info_record_count": queue_info_record_count,
        "queue_info_table_size": queue_info_table_size,
        "queue_event_record_count": queue_event_record_count,
        "queue_event_table_size": queue_event_table_size,
        "queue_infos": queue_infos,
        "queue_events": queue_events,
    }


def _parse_clock_calibration(blob: bytes, chunk: ChunkHeader) -> dict[str, int]:
    body_offset = chunk.offset + 16
    cpu_timestamp, gpu_timestamp, reserved = struct.unpack_from("<QQQ", blob, body_offset)
    return {
        "cpu_timestamp": cpu_timestamp,
        "gpu_timestamp": gpu_timestamp,
        "reserved": reserved,
    }


def _parse_code_object_database(blob: bytes, chunk: ChunkHeader) -> dict[str, Any]:
    body_offset = chunk.offset + 16
    offset, flags, size, record_count = struct.unpack_from("<IIII", blob, body_offset)
    payload_start = body_offset + 16
    payload_end = min(chunk.offset + chunk.size_in_bytes, payload_start + size)
    cursor = payload_start
    records = []
    for index in range(record_count):
        if cursor + 4 > payload_end:
            break
        (payload_size,) = struct.unpack_from("<I", blob, cursor)
        record_size = 4 + payload_size
        if payload_size == 0 or cursor + record_size > payload_end:
            break
        record_blob = blob[cursor + 4 : cursor + record_size]
        elf = _parse_elf(record_blob)
        records.append(
            {
                "index": index,
                "record_size": record_size,
                "payload_size": payload_size,
                "record_offset": cursor,
                "payload_offset": cursor + 4,
                "embedded_strings": _extract_strings(record_blob),
                "elf": elf,
            }
        )
        cursor += record_size

    return {
        "offset": offset,
        "flags": flags,
        "size": size,
        "record_count": record_count,
        "records_parsed": len(records),
        "records": records,
    }


def _parse_loader_events(blob: bytes, chunk: ChunkHeader) -> dict[str, Any]:
    body_offset = chunk.offset + 16
    offset, flags, record_size, record_count = struct.unpack_from("<IIII", blob, body_offset)
    cursor = body_offset + 16
    records = []
    for index in range(record_count):
        if cursor + record_size > chunk.offset + chunk.size_in_bytes or record_size < 40:
            break
        loader_event_type, reserved, base_address, hash_lo, hash_hi, timestamp = struct.unpack_from(
            "<IIQQQQ", blob, cursor
        )
        records.append(
            {
                "index": index,
                "loader_event_type": loader_event_type,
                "loader_event_type_name": LOADER_EVENT_TYPE_NAMES.get(
                    loader_event_type, f"UNKNOWN_{loader_event_type}"
                ),
                "reserved": reserved,
                "base_address": base_address,
                "code_object_hash": [hash_lo, hash_hi],
                "time_stamp": timestamp,
            }
        )
        cursor += record_size

    return {
        "offset": offset,
        "flags": flags,
        "record_size": record_size,
        "record_count": record_count,
        "records_parsed": len(records),
        "records": records,
    }


def _parse_pso_correlation(blob: bytes, chunk: ChunkHeader) -> dict[str, Any]:
    body_offset = chunk.offset + 16
    offset, flags, record_size, record_count = struct.unpack_from("<IIII", blob, body_offset)
    cursor = body_offset + 16
    records = []
    for index in range(record_count):
        if cursor + record_size > chunk.offset + chunk.size_in_bytes or record_size < 88:
            break
        api_pso_hash, hash_lo, hash_hi = struct.unpack_from("<QQQ", blob, cursor)
        name = _read_c_string(blob[cursor + 24 : cursor + 88])
        records.append(
            {
                "index": index,
                "api_pso_hash": api_pso_hash,
                "pipeline_hash": [hash_lo, hash_hi],
                "api_level_obj_name": name,
            }
        )
        cursor += record_size

    return {
        "offset": offset,
        "flags": flags,
        "record_size": record_size,
        "record_count": record_count,
        "records_parsed": len(records),
        "records": records,
    }


def _parse_sqtt_desc(blob: bytes, chunk: ChunkHeader) -> dict[str, Any]:
    body_offset = chunk.offset + 16
    shader_engine_index, sqtt_version, spec_version, api_version, compute_unit_index = struct.unpack_from(
        "<iihhi", blob, body_offset
    )
    return {
        "shader_engine_index": shader_engine_index,
        "sqtt_version": sqtt_version,
        "instrumentation_spec_version": spec_version,
        "instrumentation_api_version": api_version,
        "compute_unit_index": compute_unit_index,
    }


def _parse_sqtt_data(blob: bytes, chunk: ChunkHeader) -> dict[str, Any]:
    body_offset = chunk.offset + 16
    offset, size = struct.unpack_from("<ii", blob, body_offset)
    payload_offset = offset
    return {
        "offset": offset,
        "size": size,
        "payload_offset": payload_offset,
        "payload_end": payload_offset + size,
    }


GFXIP_LEVEL_NAMES = {
    0x0: "NONE",
    0x1: "GFXIP_6",
    0x2: "GFXIP_7",
    0x3: "GFXIP_8",
    0x4: "GFXIP_8_1",
    0x5: "GFXIP_9",
    0x7: "GFXIP_10_1",
    0x9: "GFXIP_10_3",
    0xC: "GFXIP_11_0",
    0xD: "GFXIP_11_5",
    0x10: "GFXIP_12",
    0x11: "GFXIP_11_7",
}

GPU_TYPE_NAMES = {
    0: "UNKNOWN",
    1: "INTEGRATED",
    2: "DISCRETE",
    3: "VIRTUAL",
}

MEMORY_TYPE_NAMES = {
    0: "UNKNOWN",
    1: "DDR",
    2: "DDR2",
    3: "DDR3",
    4: "DDR4",
    5: "DDR5",
    0x10: "GDDR3",
    0x11: "GDDR4",
    0x12: "GDDR5",
    0x13: "GDDR6",
    0x20: "HBM",
    0x21: "HBM2",
    0x22: "HBM3",
    0x30: "LPDDR4",
    0x31: "LPDDR5",
}

API_TYPE_NAMES = {
    0: "DIRECTX_12",
    1: "VULKAN",
    2: "GENERIC",
    3: "OPENCL",
}

PROFILING_MODE_NAMES = {
    0: "PRESENT",
    1: "USER_MARKERS",
    2: "INDEX",
    3: "TAG",
}

INSTRUCTION_TRACE_MODE_NAMES = {
    0: "DISABLED",
    1: "FULL_FRAME",
    2: "API_PSO",
}


def _parse_asic_info(blob: bytes, chunk: ChunkHeader) -> dict[str, Any]:
    """Parse the 768-byte ASIC_INFO chunk (Mesa major 0, minor 5).

    The chunk is parsed field by field with explicit bounds checks. A short
    chunk returns the fields that fit plus ``truncated=True`` instead of
    raising, so a damaged capture still yields a usable identity block.
    """

    expected_size = 768
    body = chunk.offset + 16
    available = max(0, min(chunk.size_in_bytes, len(blob) - chunk.offset) - 16)
    result: dict[str, Any] = {
        "chunk_offset": chunk.offset,
        "chunk_size": chunk.size_in_bytes,
        "truncated": chunk.size_in_bytes < expected_size or available < expected_size - 16,
        "expected_size": expected_size,
    }
    if available < 8:
        result["error"] = "ASIC_INFO body truncated before flags"
        return result

    cursor = body
    flags = struct.unpack_from("<Q", blob, cursor)[0]
    cursor += 8
    result["flags"] = flags
    result["sc_packer_numbering"] = bool(flags & 0x1)
    result["ps1_event_tokens_enabled"] = bool(flags & 0x2)

    if cursor + 16 > body + available:
        result["error"] = "ASIC_INFO truncated before clocks"
        return result
    trace_shader_core_clock, trace_memory_clock = struct.unpack_from("<QQ", blob, cursor)
    cursor += 16
    result["trace_shader_core_clock_hz"] = trace_shader_core_clock
    result["trace_memory_clock_hz"] = trace_memory_clock

    int_fields = [
        "device_id",
        "device_revision_id",
        "vgprs_per_simd",
        "sgprs_per_simd",
        "shader_engines",
        "compute_unit_per_shader_engine",
        "simd_per_compute_unit",
        "wavefronts_per_simd",
        "minimum_vgpr_alloc",
        "vgpr_alloc_granularity",
        "minimum_sgpr_alloc",
        "sgpr_alloc_granularity",
        "hardware_contexts",
        "gpu_type",
        "gfxip_level",
        "gpu_index",
        "gds_size",
        "gds_per_shader_engine",
        "ce_ram_size",
        "ce_ram_size_graphics",
        "ce_ram_size_compute",
        "max_number_of_dedicated_cus",
    ]
    if cursor + len(int_fields) * 4 > body + available:
        result["error"] = "ASIC_INFO truncated in integer fields"
        return result
    values = struct.unpack_from(f"<{len(int_fields)}i", blob, cursor)
    cursor += len(int_fields) * 4
    for name, value in zip(int_fields, values):
        result[name] = value
    result["gpu_type_name"] = GPU_TYPE_NAMES.get(result["gpu_type"], f"UNKNOWN_{result['gpu_type']}")
    result["gfxip_name"] = GFXIP_LEVEL_NAMES.get(
        result["gfxip_level"], f"UNKNOWN_{result['gfxip_level']}"
    )

    if cursor + 8 > body + available:
        result["error"] = "ASIC_INFO truncated before VRAM size"
        return result
    vram_size = struct.unpack_from("<q", blob, cursor)[0]
    cursor += 8
    result["vram_size_bytes"] = vram_size

    if cursor + 16 > body + available:
        result["error"] = "ASIC_INFO truncated before cache sizes"
        return result
    vram_bus_width, l2_cache_size, l1_cache_size, lds_size = struct.unpack_from(
        "<4i", blob, cursor
    )
    cursor += 16
    result.update(
        {
            "vram_bus_width_bits": vram_bus_width,
            "l2_cache_size_bytes": l2_cache_size,
            "l1_cache_size_bytes": l1_cache_size,
            "lds_size_bytes": lds_size,
        }
    )

    if cursor + 256 > body + available:
        result["error"] = "ASIC_INFO truncated before GPU name"
        return result
    result["gpu_name"] = _read_c_string(blob[cursor : cursor + 256])
    cursor += 256

    if cursor + 16 > body + available:
        result["error"] = "ASIC_INFO truncated before ALU/texture clocks"
        return result
    alu_per_clock, texture_per_clock, prims_per_clock, pixels_per_clock = struct.unpack_from(
        "<4f", blob, cursor
    )
    cursor += 16
    result.update(
        {
            "alu_per_clock": alu_per_clock,
            "texture_per_clock": texture_per_clock,
            "prims_per_clock": prims_per_clock,
            "pixels_per_clock": pixels_per_clock,
        }
    )

    if cursor + 24 > body + available:
        result["error"] = "ASIC_INFO truncated before timestamp frequency"
        return result
    gpu_timestamp_frequency, max_shader_core_clock, max_memory_clock = struct.unpack_from(
        "<QQQ", blob, cursor
    )
    cursor += 24
    result.update(
        {
            "gpu_timestamp_frequency_hz": gpu_timestamp_frequency,
            "max_shader_core_clock_hz": max_shader_core_clock,
            "max_memory_clock_hz": max_memory_clock,
        }
    )

    if cursor + 8 > body + available:
        result["error"] = "ASIC_INFO truncated before memory type"
        return result
    memory_ops_per_clock, memory_chip_type = struct.unpack_from("<II", blob, cursor)
    cursor += 8
    result["memory_ops_per_clock"] = memory_ops_per_clock
    result["memory_chip_type"] = memory_chip_type
    result["memory_chip_type_name"] = MEMORY_TYPE_NAMES.get(
        memory_chip_type, f"UNKNOWN_{memory_chip_type}"
    )

    if cursor + 4 > body + available:
        result["error"] = "ASIC_INFO truncated before LDS granularity"
        return result
    result["lds_granularity"] = struct.unpack_from("<I", blob, cursor)[0]
    cursor += 4

    # cu_mask[32][2] (uint16) + reserved1[128] + active_pixel_packer_mask[4]
    # + reserved2[16] + four cache-size fields + padding[4].
    if cursor + 128 > body + available:
        result["error"] = "ASIC_INFO truncated before CU mask"
        return result
    cu_mask = [
        list(struct.unpack_from("<2H", blob, cursor + se * 4)) for se in range(32)
    ]
    cursor += 128
    active_ses = [se for se, mask in enumerate(cu_mask) if any(mask)]
    active_cus = sum(bin(value).count("1") for mask in cu_mask for value in mask)
    result["cu_mask"] = cu_mask
    result["active_shader_engines"] = active_ses
    result["active_shader_engine_count"] = len(active_ses)
    result["active_compute_unit_count"] = active_cus

    if cursor + 128 + 16 + 16 + 16 + 4 > body + available:
        result["error"] = "ASIC_INFO truncated in reserved/cache fields"
        return result
    cursor += 128  # reserved1
    active_pixel_packer_mask = list(struct.unpack_from("<4I", blob, cursor))
    cursor += 16
    result["active_pixel_packer_mask"] = active_pixel_packer_mask
    cursor += 16  # reserved2
    gl1_cache_size, instruction_cache_size, scalar_cache_size, mall_cache_size = struct.unpack_from(
        "<4I", blob, cursor
    )
    cursor += 16
    result.update(
        {
            "gl1_cache_size_bytes": gl1_cache_size,
            "instruction_cache_size_bytes": instruction_cache_size,
            "scalar_cache_size_bytes": scalar_cache_size,
            "mall_cache_size_bytes": mall_cache_size,
        }
    )

    result["compute_unit_count"] = (
        result.get("shader_engines", 0) * result.get("compute_unit_per_shader_engine", 0)
    )
    return result


def _parse_api_info(blob: bytes, chunk: ChunkHeader) -> dict[str, Any]:
    """Parse the 560-byte API_INFO chunk (Mesa major 0, minor 2)."""

    expected_size = 560
    body = chunk.offset + 16
    available = max(0, min(chunk.size_in_bytes, len(blob) - chunk.offset) - 16)
    result: dict[str, Any] = {
        "chunk_offset": chunk.offset,
        "chunk_size": chunk.size_in_bytes,
        "truncated": chunk.size_in_bytes < expected_size or available < expected_size - 16,
        "expected_size": expected_size,
    }
    if available < 12:
        result["error"] = "API_INFO body truncated"
        return result
    api_type = struct.unpack_from("<I", blob, body)[0]
    major_version, minor_version = struct.unpack_from("<HH", blob, body + 4)
    profiling_mode = struct.unpack_from("<I", blob, body + 8)[0]
    result.update(
        {
            "api_type": api_type,
            "api_type_name": API_TYPE_NAMES.get(api_type, f"UNKNOWN_{api_type}"),
            "api_major_version": major_version,
            "api_minor_version": minor_version,
            "profiling_mode": profiling_mode,
            "profiling_mode_name": PROFILING_MODE_NAMES.get(
                profiling_mode, f"UNKNOWN_{profiling_mode}"
            ),
        }
    )
    # profiling_mode_data occupies 512 bytes at body+16.
    instruction_trace_offset = body + 16 + 512
    if instruction_trace_offset + 12 > body + available:
        result["error"] = "API_INFO truncated before instruction trace mode"
        return result
    instruction_trace_mode = struct.unpack_from("<I", blob, instruction_trace_offset)[0]
    shader_engine_mask = struct.unpack_from("<I", blob, instruction_trace_offset + 8)[0]
    result.update(
        {
            "instruction_trace_mode": instruction_trace_mode,
            "instruction_trace_mode_name": INSTRUCTION_TRACE_MODE_NAMES.get(
                instruction_trace_mode, f"UNKNOWN_{instruction_trace_mode}"
            ),
            "instruction_trace_shader_engine_mask": shader_engine_mask,
        }
    )
    return result


def parse_chunks(blob: bytes, header: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Walk the chunk table and report structural problems explicitly."""

    chunks: list[dict[str, Any]] = []
    issues: list[str] = []
    offset = int(header["chunk_offset"])
    if offset < 0 or offset > len(blob):
        return chunks, [f"chunk_offset={offset} is outside the file"]

    while offset + 16 <= len(blob):
        chunk = parse_chunk_header(blob, offset)
        if chunk.size_in_bytes <= 0:
            issues.append(
                f"chunk {chunk.type_name}#{chunk.index} at offset {offset} has "
                f"non-positive size {chunk.size_in_bytes}"
            )
            break
        end_offset = offset + chunk.size_in_bytes
        truncated = end_offset > len(blob)
        chunk.end_offset = end_offset
        chunk.truncated = truncated
        chunks.append(asdict(chunk))
        if truncated:
            issues.append(
                f"chunk {chunk.type_name}#{chunk.index} at offset {offset} claims "
                f"{chunk.size_in_bytes} bytes but the file ends at {len(blob)}"
            )
            break
        offset = end_offset

    if not issues and offset != len(blob):
        issues.append(f"{len(blob) - offset} trailing bytes after the last chunk")
    return chunks, issues


def parse_rgp(path: Path) -> dict[str, Any]:
    blob = path.read_bytes()
    header = parse_file_header(blob)

    chunks, chunk_issues = parse_chunks(blob, header)
    queue_event_chunks: list[dict[str, Any]] = []
    clock_calibrations: list[dict[str, int]] = []
    code_object_databases: list[dict[str, Any]] = []
    loader_events: list[dict[str, Any]] = []
    pso_correlations: list[dict[str, Any]] = []
    sqtt_descs: list[dict[str, Any]] = []
    sqtt_data_chunks: list[dict[str, Any]] = []
    asic_info: dict[str, Any] | None = None
    api_info: dict[str, Any] | None = None
    raw_spm_chunks: list[dict[str, Any]] = []
    derived_spm_chunks: list[dict[str, Any]] = []

    for chunk_dict in chunks:
        chunk = ChunkHeader(
            offset=chunk_dict["offset"],
            type_id=chunk_dict["type_id"],
            type_name=chunk_dict["type_name"],
            index=chunk_dict["index"],
            major_version=chunk_dict["major_version"],
            minor_version=chunk_dict["minor_version"],
            size_in_bytes=chunk_dict["size_in_bytes"],
            end_offset=chunk_dict.get("end_offset", 0),
            truncated=chunk_dict.get("truncated", False),
        )

        if chunk.type_name == "QUEUE_EVENT_TIMINGS":
            queue_event_chunks.append(_parse_queue_event_timings(blob, chunk))
        elif chunk.type_name == "CLOCK_CALIBRATION":
            clock_calibrations.append(_parse_clock_calibration(blob, chunk))
        elif chunk.type_name == "CODE_OBJECT_DATABASE":
            code_object_databases.append(_parse_code_object_database(blob, chunk))
        elif chunk.type_name == "CODE_OBJECT_LOADER_EVENTS":
            loader_events.append(_parse_loader_events(blob, chunk))
        elif chunk.type_name == "PSO_CORRELATION":
            pso_correlations.append(_parse_pso_correlation(blob, chunk))
        elif chunk.type_name == "SQTT_DESC":
            sqtt_descs.append(_parse_sqtt_desc(blob, chunk))
        elif chunk.type_name == "SQTT_DATA":
            sqtt_data_chunks.append(_parse_sqtt_data(blob, chunk))
        elif chunk.type_name == "ASIC_INFO":
            asic_info = _parse_asic_info(blob, chunk)
        elif chunk.type_name == "API_INFO":
            api_info = _parse_api_info(blob, chunk)
        elif chunk.type_name == "SPM_DB":
            raw_spm_chunks.append(parse_spm_db_chunk(blob, chunk_dict))
        elif chunk.type_name == "DERIVED_SPM_DB":
            derived_spm_chunks.append(parse_derived_spm_db_chunk(blob, chunk_dict))

    # The SPM parsers need the ASIC clocks for unit conversion. Re-parse the
    # chunks now that ASIC_INFO is known; this keeps the first pass simple and
    # avoids a second file read.
    if asic_info:
        timestamp_frequency = asic_info.get("gpu_timestamp_frequency_hz")
        shader_clock = asic_info.get("trace_shader_core_clock_hz")
        raw_spm_chunks = [
            parse_spm_db_chunk(
                blob,
                chunk,
                timestamp_frequency_hz=timestamp_frequency,
                trace_shader_core_clock_hz=shader_clock,
            )
            for chunk in chunks
            if chunk["type_name"] == "SPM_DB"
        ]
        derived_spm_chunks = [
            parse_derived_spm_db_chunk(
                blob,
                chunk,
                timestamp_frequency_hz=timestamp_frequency,
                trace_shader_core_clock_hz=shader_clock,
            )
            for chunk in chunks
            if chunk["type_name"] == "DERIVED_SPM_DB"
        ]

    return {
        "file": str(path),
        "size_bytes": len(blob),
        "header": header,
        "chunks": chunks,
        "chunk_issues": chunk_issues,
        "asic_info": asic_info,
        "api_info": api_info,
        "queue_event_chunks": queue_event_chunks,
        "clock_calibrations": clock_calibrations,
        "code_object_databases": code_object_databases,
        "loader_events": loader_events,
        "pso_correlations": pso_correlations,
        "sqtt_descs": sqtt_descs,
        "sqtt_data_chunks": sqtt_data_chunks,
        "spm": {
            "raw_chunks": raw_spm_chunks,
            "derived_chunks": derived_spm_chunks,
        },
        "_blob": blob,
    }
