"""Small, dependency-free MessagePack reader for AMDGPU code-object metadata.

Only the subset used by the ``NT_AMDGPU_METADATA`` note is needed: maps,
arrays, UTF-8 strings, integers, floats, booleans and nil. The reader is strict
about bounds and nesting depth so a damaged capture cannot make the analyzer
allocate unbounded memory or recurse without limit.
"""

from __future__ import annotations

import struct
from typing import Any


class MsgpackError(ValueError):
    """Raised for malformed or unsupported MessagePack data."""


_MAX_DEPTH = 32
_MAX_ELEMENTS = 1_000_000


def _need(data: bytes, offset: int, size: int) -> None:
    if offset < 0 or size < 0 or offset + size > len(data):
        raise MsgpackError(
            f"truncated MessagePack value at offset {offset} (need {size}, have {len(data) - offset})"
        )


def _read_array(data: bytes, offset: int, count: int, depth: int) -> tuple[list[Any], int]:
    if count > _MAX_ELEMENTS:
        raise MsgpackError(f"array element count {count} exceeds limit")
    values: list[Any] = []
    for _ in range(count):
        value, offset = _unpack(data, offset, depth + 1)
        values.append(value)
    return values, offset


def _read_map(data: bytes, offset: int, count: int, depth: int) -> tuple[dict[Any, Any], int]:
    if count > _MAX_ELEMENTS:
        raise MsgpackError(f"map entry count {count} exceeds limit")
    values: dict[Any, Any] = {}
    for _ in range(count):
        key, offset = _unpack(data, offset, depth + 1)
        value, offset = _unpack(data, offset, depth + 1)
        try:
            values[key] = value
        except TypeError as exc:  # unhashable key
            raise MsgpackError(f"unhashable MessagePack map key: {key!r}") from exc
    return values, offset


def _unpack(data: bytes, offset: int, depth: int) -> tuple[Any, int]:
    if depth > _MAX_DEPTH:
        raise MsgpackError("MessagePack nesting depth exceeded")
    _need(data, offset, 1)
    marker = data[offset]
    offset += 1

    if marker <= 0x7F:
        return marker, offset
    if marker >= 0xE0:
        return marker - 0x100, offset
    if 0x80 <= marker <= 0x8F:
        return _read_map(data, offset, marker & 0x0F, depth)
    if 0x90 <= marker <= 0x9F:
        return _read_array(data, offset, marker & 0x0F, depth)
    if 0xA0 <= marker <= 0xBF:
        length = marker & 0x1F
        _need(data, offset, length)
        return data[offset : offset + length].decode("utf-8", errors="replace"), offset + length

    if marker == 0xC0:
        return None, offset
    if marker == 0xC2:
        return False, offset
    if marker == 0xC3:
        return True, offset
    if marker == 0xC4:
        _need(data, offset, 1)
        length = data[offset]
        offset += 1
        _need(data, offset, length)
        return data[offset : offset + length], offset + length
    if marker == 0xC5:
        _need(data, offset, 2)
        length = struct.unpack_from(">H", data, offset)[0]
        offset += 2
        _need(data, offset, length)
        return data[offset : offset + length], offset + length
    if marker == 0xC6:
        _need(data, offset, 4)
        length = struct.unpack_from(">I", data, offset)[0]
        offset += 4
        _need(data, offset, length)
        return data[offset : offset + length], offset + length
    if marker == 0xCA:
        _need(data, offset, 4)
        return struct.unpack_from(">f", data, offset)[0], offset + 4
    if marker == 0xCB:
        _need(data, offset, 8)
        return struct.unpack_from(">d", data, offset)[0], offset + 8
    if marker == 0xCC:
        _need(data, offset, 1)
        return data[offset], offset + 1
    if marker == 0xCD:
        _need(data, offset, 2)
        return struct.unpack_from(">H", data, offset)[0], offset + 2
    if marker == 0xCE:
        _need(data, offset, 4)
        return struct.unpack_from(">I", data, offset)[0], offset + 4
    if marker == 0xCF:
        _need(data, offset, 8)
        return struct.unpack_from(">Q", data, offset)[0], offset + 8
    if marker == 0xD0:
        _need(data, offset, 1)
        return struct.unpack_from(">b", data, offset)[0], offset + 1
    if marker == 0xD1:
        _need(data, offset, 2)
        return struct.unpack_from(">h", data, offset)[0], offset + 2
    if marker == 0xD2:
        _need(data, offset, 4)
        return struct.unpack_from(">i", data, offset)[0], offset + 4
    if marker == 0xD3:
        _need(data, offset, 8)
        return struct.unpack_from(">q", data, offset)[0], offset + 8
    if marker == 0xD9:
        _need(data, offset, 1)
        length = data[offset]
        offset += 1
        _need(data, offset, length)
        return data[offset : offset + length].decode("utf-8", errors="replace"), offset + length
    if marker == 0xDA:
        _need(data, offset, 2)
        length = struct.unpack_from(">H", data, offset)[0]
        offset += 2
        _need(data, offset, length)
        return data[offset : offset + length].decode("utf-8", errors="replace"), offset + length
    if marker == 0xDB:
        _need(data, offset, 4)
        length = struct.unpack_from(">I", data, offset)[0]
        offset += 4
        _need(data, offset, length)
        return data[offset : offset + length].decode("utf-8", errors="replace"), offset + length
    if marker == 0xDC:
        _need(data, offset, 2)
        count = struct.unpack_from(">H", data, offset)[0]
        return _read_array(data, offset + 2, count, depth)
    if marker == 0xDD:
        _need(data, offset, 4)
        count = struct.unpack_from(">I", data, offset)[0]
        return _read_array(data, offset + 4, count, depth)
    if marker == 0xDE:
        _need(data, offset, 2)
        count = struct.unpack_from(">H", data, offset)[0]
        return _read_map(data, offset + 2, count, depth)
    if marker == 0xDF:
        _need(data, offset, 4)
        count = struct.unpack_from(">I", data, offset)[0]
        return _read_map(data, offset + 4, count, depth)

    raise MsgpackError(f"unsupported MessagePack marker 0x{marker:02x} at offset {offset - 1}")


def unpack(data: bytes) -> Any:
    """Decode one MessagePack value and require that it consumes all input."""

    value, offset = _unpack(data, 0, 0)
    if offset != len(data):
        raise MsgpackError(f"{len(data) - offset} trailing bytes after MessagePack value")
    return value


def unpack_with_trailing(data: bytes, *, max_trailing: int = 0) -> tuple[Any, int]:
    """Decode one MessagePack value, tolerating a bounded amount of padding.

    ELF note payloads are 4-byte aligned, so Mesa occasionally leaves one to
    three non-zero padding bytes after the document. The caller decides whether
    that is acceptable and should record the trailing byte count.
    """

    value, offset = _unpack(data, 0, 0)
    trailing = len(data) - offset
    if trailing < 0 or trailing > max_trailing:
        raise MsgpackError(f"{trailing} trailing bytes after MessagePack value")
    return value, trailing
