"""Make Mesa AMD PAL code objects ingestible by the ROCm SQTT decoder.

Why this exists
---------------
``rocprofiler_thread_trace_decoder_codeobj_load`` is not a plain "store the
bytes" call.  Inside ``librocprofiler-sdk`` it builds a
``rocprofiler::sdk::codeobj::disassembly::DisassemblyInstance``, whose
constructor calls ``amd_comgr_get_data_isa_name`` (see
``source/include/rocprofiler-sdk/cxx/codeobj/disassembly.hpp``).  If comgr
cannot name the ISA, the constructor throws and ``codeobj_load`` returns
``ROCPROFILER_STATUS_ERROR`` for *every* code object, so the decoder has no
instruction bytes and every runtime PC collapses to ``0``.

comgr's ``COMGR::metadata::getElfIsaName`` (verified by disassembly of
``libamd_comgr.so.3`` and by direct probes) requires, for a 64-bit ELF:

* ``e_machine == EM_AMDGPU`` (224),
* ``e_ident[EI_OSABI] == ELFOSABI_AMDGPU_HSA`` (64),
* ``e_ident[EI_ABIVERSION]`` in ``[ELFABIVERSION_AMDGPU_HSA_V4 .. V6]``
  (2..4),
* a known ``e_flags & 0xff`` AMDGPU machine id (gfx target).

The ISA name is then derived from ``e_flags`` alone, e.g.
``amdgcn-amd-amdhsa--gfx1100``.  Mesa writes PAL code objects with
``EI_OSABI = ELFOSABI_AMDGPU_PAL`` (65) and ``EI_ABIVERSION = 0``, so comgr
rejects them even though the machine code is ordinary gfx11xx ISA.

The adaptation
--------------
Only the two ELF identification bytes change.  ``.text``, symbols, relocations
and the ``NT_AMDGPU_METADATA`` note are copied verbatim, so the machine code
that the decoder disassembles is bit-identical to what the driver loaded.
Nothing is relinked, padded or rewritten, and the original payload is never
modified on disk.

This is deliberately *not* a generic HSA converter and not a "pretend the load
succeeded" shim.  It is a narrow ISA-ingestion compatibility shim for the one
object flavour that has been validated end-to-end: Mesa PAL **relocatable**
(``ET_REL``) gfx1100 objects.  Other gfx targets and other object types are
refused rather than guessed at.  The ISA that comgr derives comes from the
untouched ``e_flags`` field, and the adapter validates the section table,
``.text`` bounds and symbol bounds before handing the bytes to comgr.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Any

EM_AMDGPU = 224
ELFOSABI_AMDGPU_HSA = 64
ELFOSABI_AMDGPU_PAL = 65

# ELFABIVERSION_AMDGPU_HSA_V4..V6.  comgr accepts this range; the ROCm
# toolchain currently emits V6 (4), which is what we normalise to.
ELFABIVERSION_AMDGPU_HSA_V4 = 2
ELFABIVERSION_AMDGPU_HSA_V6 = 4
_ADAPTED_ABIVERSION = ELFABIVERSION_AMDGPU_HSA_V6

_ELFCLASS64 = 2
_ELFDATA2LSB = 1
_EI_VERSION = 6
_EV_CURRENT = 1
_ET_REL = 1
_EI_OSABI = 7
_EI_ABIVERSION = 8
_ELF64_EHDR_SIZE = 64
_ELF64_SHDR_SIZE = 64
_ELF64_SYM_SIZE = 24
_SHT_PROGBITS = 1
_SHT_SYMTAB = 2
_SHT_STRTAB = 3
_SHT_NOBITS = 8
_SHF_EXECINSTR = 0x4
_SHN_UNDEF = 0
_SHN_ABS = 0xFFF1
_SHN_COMMON = 0xFFF2

#: Adapter revision; bump when the accepted input set or output changes so a
#: decode cache cannot silently reuse results produced by an older adapter.
PAL_ADAPTER_VERSION = 2

#: The only gfx target validated end-to-end against the decoder.
_VALIDATED_GFX_TARGET = "gfx1100"

# EF_AMDGPU_MACH_AMDGCN_* from hsa/amd_hsa_elf.h (MIT, ROCm).  Only the
# AMDGCN ids are listed; anything else is refused rather than guessed.
_GFX_BY_MACH: dict[int, str] = {
    0x020: "gfx600",
    0x021: "gfx601",
    0x022: "gfx700",
    0x023: "gfx701",
    0x024: "gfx702",
    0x025: "gfx703",
    0x026: "gfx704",
    0x028: "gfx801",
    0x029: "gfx802",
    0x02A: "gfx803",
    0x02B: "gfx810",
    0x02C: "gfx900",
    0x02D: "gfx902",
    0x02E: "gfx904",
    0x02F: "gfx906",
    0x030: "gfx908",
    0x031: "gfx909",
    0x032: "gfx90c",
    0x033: "gfx1010",
    0x034: "gfx1011",
    0x035: "gfx1012",
    0x036: "gfx1030",
    0x037: "gfx1031",
    0x038: "gfx1032",
    0x039: "gfx1033",
    0x03A: "gfx602",
    0x03B: "gfx705",
    0x03C: "gfx805",
    0x03D: "gfx1035",
    0x03E: "gfx1034",
    0x03F: "gfx90a",
    0x040: "gfx940",
    0x041: "gfx1100",
    0x042: "gfx1013",
    0x043: "gfx1150",
    0x044: "gfx1103",
    0x045: "gfx1036",
    0x046: "gfx1101",
    0x047: "gfx1102",
    0x048: "gfx1200",
    0x04A: "gfx1151",
    0x04B: "gfx941",
    0x04C: "gfx942",
    0x04E: "gfx1201",
    0x04F: "gfx950",
    0x051: "gfx9-generic",
    0x052: "gfx10-1-generic",
    0x053: "gfx10-3-generic",
    0x054: "gfx11-generic",
    0x055: "gfx1152",
    0x058: "gfx1153",
    0x059: "gfx12-generic",
    0x05F: "gfx9-4-generic",
}

#: Sentinel the decoder reports when it has no code-object attribution.
PC_SENTINEL = 0x800000000000


class PalElfError(ValueError):
    """Raised when a payload is not an adaptable AMDGPU PAL code object."""


def _require(data: bytes | bytearray, offset: int, size: int) -> None:
    if offset < 0 or size < 0 or offset + size > len(data):
        raise PalElfError(
            f"truncated ELF: need {size} bytes at offset {offset}, have {len(data) - offset}"
        )


def parse_elf_header(data: bytes | bytearray) -> dict[str, Any]:
    """Return the identification fields this module needs, validating layout.

    This validates the ELF64 header itself.  Section-table and ``.text``
    validation happens in :func:`validate_sections` so callers can distinguish
    a malformed header from a malformed body.
    """
    if len(data) < _ELF64_EHDR_SIZE:
        raise PalElfError(f"payload too small for an ELF64 header ({len(data)} bytes)")
    if bytes(data[0:4]) != b"\x7fELF":
        raise PalElfError("payload is not an ELF file (bad magic)")
    ei_class = data[4]
    ei_data = data[5]
    ei_version = data[_EI_VERSION]
    if ei_class != _ELFCLASS64:
        raise PalElfError(f"unsupported ELF class {ei_class}; only ELF64 is handled")
    if ei_data != _ELFDATA2LSB:
        raise PalElfError(f"unsupported ELF data encoding {ei_data}; only little endian is handled")
    if ei_version != _EV_CURRENT:
        raise PalElfError(f"unsupported e_ident[EI_VERSION] {ei_version}; expected {_EV_CURRENT}")

    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    e_version = struct.unpack_from("<I", data, 20)[0]
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_ehsize = struct.unpack_from("<H", data, 52)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    e_flags = struct.unpack_from("<I", data, 48)[0]

    if e_version != _EV_CURRENT:
        raise PalElfError(f"unsupported e_version {e_version}; expected {_EV_CURRENT}")
    if e_ehsize != _ELF64_EHDR_SIZE:
        raise PalElfError(f"e_ehsize is {e_ehsize}; expected {_ELF64_EHDR_SIZE} for ELF64")
    if e_shentsize != _ELF64_SHDR_SIZE:
        raise PalElfError(
            f"e_shentsize is {e_shentsize}; expected {_ELF64_SHDR_SIZE} for ELF64"
        )
    if e_shnum == 0 or e_shoff == 0:
        raise PalElfError("ELF has no section headers; cannot confirm a .text section")
    if e_shoff + e_shnum * e_shentsize > len(data):
        raise PalElfError("section header table runs past the end of the payload")
    if e_shstrndx == 0 or e_shstrndx >= e_shnum:
        raise PalElfError(f"e_shstrndx {e_shstrndx} is not a valid section index")

    return {
        "ei_osabi": data[_EI_OSABI],
        "ei_abiversion": data[_EI_ABIVERSION],
        "e_type": e_type,
        "e_machine": e_machine,
        "e_version": e_version,
        "e_flags": e_flags,
        "e_ehsize": e_ehsize,
        "e_shoff": e_shoff,
        "e_shentsize": e_shentsize,
        "e_shnum": e_shnum,
        "e_shstrndx": e_shstrndx,
    }


def gfx_target(e_flags: int) -> str:
    """Map ``e_flags`` to a gfx target name, or raise for an unknown machine id."""
    mach = e_flags & 0xFF
    try:
        return _GFX_BY_MACH[mach]
    except KeyError:
        raise PalElfError(
            f"unknown AMDGPU machine id 0x{mach:02x} in e_flags=0x{e_flags:08x}; "
            "refusing to guess an ISA"
        ) from None


def _parse_sections(data: bytes | bytearray, header: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse and bounds-check the section table, including section names."""
    shoff = int(header["e_shoff"])
    shentsize = int(header["e_shentsize"])
    shnum = int(header["e_shnum"])
    shstrndx = int(header["e_shstrndx"])

    sections: list[dict[str, Any]] = []
    for index in range(shnum):
        offset = shoff + index * shentsize
        _require(data, offset, _ELF64_SHDR_SIZE)
        (
            name_offset,
            section_type,
            flags,
            addr,
            file_offset,
            size,
            link,
            info,
            addralign,
            entsize,
        ) = struct.unpack_from("<IIQQQQIIQQ", data, offset)
        if addralign not in (0, 1) and (addralign & (addralign - 1)) != 0:
            raise PalElfError(f"section {index} has non-power-of-two addralign {addralign}")
        if section_type != _SHT_NOBITS and file_offset + size > len(data):
            raise PalElfError(
                f"section {index} runs past the end of the payload "
                f"(offset {file_offset}, size {size}, payload {len(data)})"
            )
        sections.append(
            {
                "index": index,
                "name_offset": name_offset,
                "type": section_type,
                "flags": flags,
                "addr": addr,
                "offset": file_offset,
                "size": size,
                "link": link,
                "info": info,
                "addralign": addralign,
                "entsize": entsize,
            }
        )

    shstr = sections[shstrndx]
    if shstr["type"] != _SHT_STRTAB:
        raise PalElfError(f"section name table {shstrndx} is not SHT_STRTAB")
    name_blob = bytes(data[shstr["offset"] : shstr["offset"] + shstr["size"]])
    for section in sections:
        name_offset = int(section["name_offset"])
        if name_offset >= len(name_blob):
            raise PalElfError(
                f"section {section['index']} name offset {name_offset} is outside the "
                f"name table ({len(name_blob)} bytes)"
            )
        raw_name = name_blob[name_offset:].split(b"\x00", 1)[0]
        section["name"] = raw_name.decode("ascii", "replace").strip()
    return sections


def _validate_symbols(
    data: bytes | bytearray,
    sections: list[dict[str, Any]],
    text_index: int,
    text_size: int,
) -> int:
    """Validate symbol tables and their bounds against ``.text``."""
    validated = 0
    for section in sections:
        if section["type"] != _SHT_SYMTAB:
            continue
        if section["entsize"] != _ELF64_SYM_SIZE:
            raise PalElfError(
                f"symbol table section {section['index']} has entsize "
                f"{section['entsize']}; expected {_ELF64_SYM_SIZE}"
            )
        if section["size"] % _ELF64_SYM_SIZE != 0:
            raise PalElfError(
                f"symbol table section {section['index']} size {section['size']} "
                f"is not a multiple of {_ELF64_SYM_SIZE}"
            )
        link = int(section["link"])
        if link >= len(sections) or sections[link]["type"] != _SHT_STRTAB:
            raise PalElfError(
                f"symbol table section {section['index']} links to invalid string table {link}"
            )
        strings = sections[link]
        string_blob = bytes(data[strings["offset"] : strings["offset"] + strings["size"]])
        base = int(section["offset"])
        for symbol_index in range(int(section["size"]) // _ELF64_SYM_SIZE):
            offset = base + symbol_index * _ELF64_SYM_SIZE
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", data, offset
            )
            if st_name >= len(string_blob):
                raise PalElfError(
                    f"symbol {symbol_index} in section {section['index']} has name "
                    f"offset {st_name} outside its string table"
                )
            if st_shndx not in (_SHN_UNDEF, _SHN_ABS, _SHN_COMMON) and st_shndx >= len(sections):
                raise PalElfError(
                    f"symbol {symbol_index} in section {section['index']} has invalid "
                    f"st_shndx {st_shndx}"
                )
            if st_shndx == text_index and st_size > 0:
                if st_value + st_size > text_size:
                    raise PalElfError(
                        f"symbol {symbol_index} in section {section['index']} extends past "
                        f".text (value {st_value}, size {st_size}, text {text_size})"
                    )
            validated += 1
    return validated


def validate_sections(data: bytes | bytearray, header: dict[str, Any]) -> dict[str, Any]:
    """Validate the section table and return the ``.text`` bounds.

    Refuses objects without exactly one executable ``.text`` section and
    refuses symbols that extend past ``.text``.
    """
    sections = _parse_sections(data, header)
    text_sections = [
        section
        for section in sections
        if section["name"] == ".text" and section["type"] == _SHT_PROGBITS
    ]
    if len(text_sections) != 1:
        raise PalElfError(
            f"expected exactly one PROGBITS .text section, found {len(text_sections)}"
        )
    text = text_sections[0]
    if not (int(text["flags"]) & _SHF_EXECINSTR):
        raise PalElfError(".text section is not marked executable (SHF_EXECINSTR)")
    if int(text["size"]) == 0:
        raise PalElfError(".text section is empty")
    _require(data, int(text["offset"]), int(text["size"]))
    symbols_validated = _validate_symbols(data, sections, int(text["index"]), int(text["size"]))
    return {
        "sections": sections,
        "section_count": len(sections),
        "text_index": int(text["index"]),
        "text_vaddr": int(text["addr"]),
        "text_offset": int(text["offset"]),
        "text_size": int(text["size"]),
        "symbols_validated": symbols_validated,
    }


def _sha256(data: bytes | bytearray) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


def is_pal_code_object(data: bytes | bytearray) -> bool:
    """True when the payload is an ELF64 AMDGPU object with the PAL OS ABI."""
    try:
        header = parse_elf_header(data)
    except PalElfError:
        return False
    return header["e_machine"] == EM_AMDGPU and header["ei_osabi"] == ELFOSABI_AMDGPU_PAL


def adapt_pal_elf(data: bytes | bytearray) -> tuple[bytes, dict[str, Any]]:
    """Return ``(adapted_bytes, info)`` for a Mesa AMD PAL code object.

    The returned payload is byte-identical to ``data`` except for
    ``e_ident[EI_OSABI]`` and ``e_ident[EI_ABIVERSION]``.  Raises
    :class:`PalElfError` for anything that is not a well-formed, validated
    AMDGPU PAL object, so a caller never silently feeds comgr a guess.
    """
    header = parse_elf_header(data)
    if header["e_type"] != _ET_REL:
        raise PalElfError(
            f"e_type is {header['e_type']}; only relocatable ET_REL Mesa PAL objects "
            "have been validated"
        )
    if header["e_machine"] != EM_AMDGPU:
        raise PalElfError(
            f"e_machine is {header['e_machine']}, expected EM_AMDGPU ({EM_AMDGPU})"
        )

    target = gfx_target(header["e_flags"])
    section_info = validate_sections(data, header)
    text_before = _sha256(
        bytes(data)[
            section_info["text_offset"] : section_info["text_offset"] + section_info["text_size"]
        ]
    )

    if header["ei_osabi"] == ELFOSABI_AMDGPU_HSA:
        if ELFABIVERSION_AMDGPU_HSA_V4 <= header["ei_abiversion"] <= _ADAPTED_ABIVERSION:
            return bytes(data), {
                "adapted": False,
                "reason": "already_hsa",
                "gfx_target": target,
                "original_osabi": header["ei_osabi"],
                "original_abiversion": header["ei_abiversion"],
                "text_vaddr": section_info["text_vaddr"],
                "text_offset": section_info["text_offset"],
                "text_size": section_info["text_size"],
                "text_sha256_before": text_before,
                "text_sha256_after": text_before,
                "text_identical": True,
                "changed_offsets": [],
                "section_count": section_info["section_count"],
                "symbols_validated": section_info["symbols_validated"],
            }
        raise PalElfError(
            "ELF already claims ELFOSABI_AMDGPU_HSA but has ABI version "
            f"{header['ei_abiversion']} outside the comgr-accepted range "
            f"[{ELFABIVERSION_AMDGPU_HSA_V4}, {_ADAPTED_ABIVERSION}]"
        )
    if header["ei_osabi"] != ELFOSABI_AMDGPU_PAL:
        raise PalElfError(
            f"e_ident[EI_OSABI] is {header['ei_osabi']}, expected ELFOSABI_AMDGPU_PAL "
            f"({ELFOSABI_AMDGPU_PAL}) or ELFOSABI_AMDGPU_HSA ({ELFOSABI_AMDGPU_HSA})"
        )
    if target != _VALIDATED_GFX_TARGET:
        raise PalElfError(
            f"PAL object targets {target}; only {_VALIDATED_GFX_TARGET} has been "
            "validated end-to-end, refusing to rewrite the OSABI for an untested target"
        )

    adapted = bytearray(data)
    changed_bytes = [
        [_EI_OSABI, int(adapted[_EI_OSABI]), ELFOSABI_AMDGPU_HSA],
        [_EI_ABIVERSION, int(adapted[_EI_ABIVERSION]), _ADAPTED_ABIVERSION],
    ]
    adapted[_EI_OSABI] = ELFOSABI_AMDGPU_HSA
    adapted[_EI_ABIVERSION] = _ADAPTED_ABIVERSION
    text_after = _sha256(
        bytes(adapted)[
            section_info["text_offset"] : section_info["text_offset"] + section_info["text_size"]
        ]
    )
    if text_after != text_before:
        raise PalElfError("internal error: .text changed during OSABI adaptation")
    return bytes(adapted), {
        "adapted": True,
        "reason": "pal_to_hsa_ident",
        "gfx_target": target,
        "original_osabi": header["ei_osabi"],
        "original_abiversion": header["ei_abiversion"],
        "isa_name": f"amdgcn-amd-amdhsa--{target}",
        "changed_offsets": [_EI_OSABI, _EI_ABIVERSION],
        "changed_bytes": changed_bytes,
        "text_vaddr": section_info["text_vaddr"],
        "text_offset": section_info["text_offset"],
        "text_size": section_info["text_size"],
        "text_sha256_before": text_before,
        "text_sha256_after": text_after,
        "text_identical": True,
        "section_count": section_info["section_count"],
        "symbols_validated": section_info["symbols_validated"],
    }


def summarize_adaptation(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-code-object adaptation results for a report."""
    adapted = [item for item in results if item.get("adapted")]
    already = [item for item in results if item.get("reason") == "already_hsa"]
    failed = [item for item in results if item.get("error")]
    targets: dict[str, int] = {}
    for item in results:
        target = item.get("gfx_target")
        if target:
            targets[target] = targets.get(target, 0) + 1
    return {
        "adapter_version": PAL_ADAPTER_VERSION,
        "code_object_count": len(results),
        "adapted_count": len(adapted),
        "already_hsa_count": len(already),
        "failed_count": len(failed),
        "gfx_targets": targets,
        "text_identical_count": sum(1 for item in results if item.get("text_identical")),
        "failures": [{"index": item.get("index"), "error": item["error"]} for item in failed],
    }


__all__ = [
    "PAL_ADAPTER_VERSION",
    "PalElfError",
    "adapt_pal_elf",
    "gfx_target",
    "is_pal_code_object",
    "parse_elf_header",
    "summarize_adaptation",
    "validate_sections",
]
