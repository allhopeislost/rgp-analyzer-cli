from __future__ import annotations

import struct
import unittest

from rgp_analyzer_cli.pal_elf import (
    ELFOSABI_AMDGPU_HSA,
    ELFOSABI_AMDGPU_PAL,
    EM_AMDGPU,
    PalElfError,
    adapt_pal_elf,
    gfx_target,
    is_pal_code_object,
    parse_elf_header,
    summarize_adaptation,
    validate_sections,
)

STRTAB = b"\x00.text\x00.symtab\x00.strtab\x00_amdgpu_ps_main\x00_amdgpu_gs_main\x00"
TEXT_NAME = STRTAB.index(b".text")
SYMTAB_NAME = STRTAB.index(b".symtab")
STRTAB_NAME = STRTAB.index(b".strtab")
PS_NAME = STRTAB.index(b"_amdgpu_ps_main")
GS_NAME = STRTAB.index(b"_amdgpu_gs_main")


def make_elf(
    *,
    osabi: int = ELFOSABI_AMDGPU_PAL,
    abiversion: int = 0,
    e_machine: int = EM_AMDGPU,
    e_type: int = 1,
    e_flags: int = 0x41,
    ei_class: int = 2,
    ei_data: int = 1,
    ei_version: int = 1,
    e_version: int = 1,
    magic: bytes = b"\x7fELF",
    e_ehsize: int = 64,
    e_shentsize: int = 64,
    shnum: int | None = None,
    shoff: int | None = None,
    shstrndx: int = 1,
    text_size: int = 16,
    text_flags: int = 0x6,
    text_type: int = 1,
    include_text: bool = True,
    symbol_size: int = 16,
    symbol_value: int = 0,
    symbol_shndx: int = 2,
    section_offset_delta: int = 0,
    size: int | None = None,
) -> bytes:
    """Build a small but structurally valid relocatable AMDGPU ELF64 object."""
    text = bytes(range(text_size))
    sym = struct.pack("<IBBHQQ", PS_NAME, 2, 0, symbol_shndx, symbol_value, symbol_size)
    sym += struct.pack("<IBBHQQ", GS_NAME, 2, 0, symbol_shndx, 0, 0)

    sections_data = [b"", STRTAB, text if include_text else b"", sym]
    names = [0, 0, TEXT_NAME, SYMTAB_NAME]
    types = [0, 3, text_type, 2]
    flags = [0, 0, text_flags, 0]
    links = [0, 0, 0, 1]
    infos = [0, 0, 0, 1]
    addraligns = [0, 1, 16, 8]
    entsizes = [0, 0, 0, 24]
    if not include_text:
        # Keep the section table shape but make .text empty.
        sections_data[2] = b""
        text_size = 0

    # Layout: header, then section payloads, then section header table.
    offset = 64
    offsets = []
    for data in sections_data:
        if data:
            offset = (offset + 7) & ~7
        offsets.append(offset if data else 0)
        offset += len(data)
    shoff = offset if shoff is None else shoff
    total = size if size is not None else shoff + 4 * 64

    out = bytearray(total)
    out[0:4] = magic
    out[4] = ei_class
    out[5] = ei_data
    out[6] = ei_version
    out[7] = osabi
    out[8] = abiversion
    struct.pack_into("<HHI", out, 16, e_type, e_machine, e_version)
    struct.pack_into("<Q", out, 40, shoff)
    struct.pack_into("<I", out, 48, e_flags)
    struct.pack_into("<HHH", out, 52, e_ehsize, e_shentsize, 0)
    struct.pack_into("<HHH", out, 58, e_shentsize, 4 if shnum is None else shnum, shstrndx)

    for index, data in enumerate(sections_data):
        if data:
            out[offsets[index] : offsets[index] + len(data)] = data

    for index in range(4):
        entry = shoff + index * 64
        if entry + 64 > len(out):
            continue
        struct.pack_into(
            "<IIQQQQIIQQ",
            out,
            entry,
            names[index],
            types[index],
            flags[index],
            0,
            offsets[index] + (section_offset_delta if index == 2 else 0),
            text_size if index == 2 else len(sections_data[index]),
            links[index],
            infos[index],
            addraligns[index],
            entsizes[index],
        )
    return bytes(out)


class ParseHeaderTests(unittest.TestCase):
    def test_reads_identification_fields(self) -> None:
        header = parse_elf_header(make_elf())
        self.assertEqual(header["ei_osabi"], ELFOSABI_AMDGPU_PAL)
        self.assertEqual(header["ei_abiversion"], 0)
        self.assertEqual(header["e_machine"], EM_AMDGPU)
        self.assertEqual(header["e_flags"], 0x41)
        self.assertEqual(header["e_type"], 1)
        self.assertEqual(header["e_shentsize"], 64)

    def test_rejects_short_payload(self) -> None:
        with self.assertRaises(PalElfError):
            parse_elf_header(b"\x7fELF")

    def test_rejects_bad_magic(self) -> None:
        with self.assertRaises(PalElfError):
            parse_elf_header(make_elf(magic=b"NOTELF"))

    def test_rejects_elf32(self) -> None:
        with self.assertRaises(PalElfError):
            parse_elf_header(make_elf(ei_class=1))

    def test_rejects_big_endian(self) -> None:
        with self.assertRaises(PalElfError):
            parse_elf_header(make_elf(ei_data=2))

    def test_rejects_bad_ident_version(self) -> None:
        with self.assertRaises(PalElfError):
            parse_elf_header(make_elf(ei_version=0))

    def test_rejects_bad_e_version(self) -> None:
        with self.assertRaises(PalElfError):
            parse_elf_header(make_elf(e_version=0))

    def test_rejects_bad_ehsize(self) -> None:
        with self.assertRaises(PalElfError):
            parse_elf_header(make_elf(e_ehsize=52))

    def test_rejects_zero_shentsize(self) -> None:
        with self.assertRaises(PalElfError):
            parse_elf_header(make_elf(e_shentsize=0))

    def test_rejects_bad_shstrndx(self) -> None:
        with self.assertRaises(PalElfError):
            parse_elf_header(make_elf(shstrndx=9))


class GfxTargetTests(unittest.TestCase):
    def test_gfx1100(self) -> None:
        self.assertEqual(gfx_target(0x41), "gfx1100")

    def test_ignores_feature_bits_above_the_machine_mask(self) -> None:
        # sramecc/xnack bits live above EF_AMDGPU_MACH (0xff).
        self.assertEqual(gfx_target(0xC41), "gfx1100")

    def test_unknown_machine_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            gfx_target(0x27)

    def test_zero_machine_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            gfx_target(0x00)


class SectionValidationTests(unittest.TestCase):
    def test_valid_object_reports_text_bounds(self) -> None:
        info = validate_sections(make_elf(), parse_elf_header(make_elf()))
        self.assertEqual(info["text_vaddr"], 0)
        self.assertEqual(info["text_size"], 16)
        self.assertEqual(info["symbols_validated"], 2)

    def test_missing_text_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            validate_sections(make_elf(include_text=False), parse_elf_header(make_elf(include_text=False)))

    def test_non_executable_text_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            validate_sections(
                make_elf(text_flags=0x2), parse_elf_header(make_elf(text_flags=0x2))
            )

    def test_non_progbits_text_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            validate_sections(
                make_elf(text_type=8), parse_elf_header(make_elf(text_type=8))
            )

    def test_section_payload_past_end_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            validate_sections(
                make_elf(section_offset_delta=4096),
                parse_elf_header(make_elf(section_offset_delta=4096)),
            )

    def test_symbol_past_text_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            validate_sections(
                make_elf(symbol_value=8, symbol_size=16),
                parse_elf_header(make_elf(symbol_value=8, symbol_size=16)),
            )


class AdaptTests(unittest.TestCase):
    def test_pal_object_only_changes_two_ident_bytes(self) -> None:
        source = make_elf()
        adapted, info = adapt_pal_elf(source)
        self.assertTrue(info["adapted"])
        self.assertEqual(info["reason"], "pal_to_hsa_ident")
        self.assertEqual(info["gfx_target"], "gfx1100")
        self.assertEqual(info["isa_name"], "amdgcn-amd-amdhsa--gfx1100")
        self.assertEqual(info["changed_offsets"], [7, 8])
        self.assertEqual(len(adapted), len(source))
        differing = [index for index in range(len(source)) if adapted[index] != source[index]]
        self.assertEqual(differing, [7, 8])
        self.assertEqual(adapted[7], ELFOSABI_AMDGPU_HSA)
        self.assertEqual(adapted[8], 4)
        self.assertTrue(info["text_identical"])
        self.assertEqual(info["text_sha256_before"], info["text_sha256_after"])
        self.assertEqual(info["changed_bytes"], [[7, 65, 64], [8, 0, 4]])

    def test_adaptation_is_idempotent_on_second_pass(self) -> None:
        adapted, _ = adapt_pal_elf(make_elf())
        again, info = adapt_pal_elf(adapted)
        self.assertFalse(info["adapted"])
        self.assertEqual(info["reason"], "already_hsa")
        self.assertEqual(again, adapted)
        self.assertTrue(info["text_identical"])

    def test_hsa_with_out_of_range_abiversion_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            adapt_pal_elf(make_elf(osabi=ELFOSABI_AMDGPU_HSA, abiversion=0))

    def test_unknown_osabi_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            adapt_pal_elf(make_elf(osabi=0))

    def test_wrong_machine_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            adapt_pal_elf(make_elf(e_machine=62))

    def test_unknown_gfx_target_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            adapt_pal_elf(make_elf(e_flags=0x27))

    def test_untested_gfx_target_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            adapt_pal_elf(make_elf(e_flags=0x36))  # gfx1030

    def test_non_relocatable_type_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            adapt_pal_elf(make_elf(e_type=2))

    def test_missing_section_headers_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            adapt_pal_elf(make_elf(shnum=0, shoff=0))

    def test_section_table_past_end_is_refused(self) -> None:
        data = bytearray(make_elf())
        struct.pack_into("<Q", data, 40, len(data) + 64)
        with self.assertRaises(PalElfError):
            adapt_pal_elf(bytes(data))

    def test_zero_shentsize_is_not_a_validation_bypass(self) -> None:
        with self.assertRaises(PalElfError):
            adapt_pal_elf(make_elf(e_shentsize=0))

    def test_truncated_header_is_refused(self) -> None:
        with self.assertRaises(PalElfError):
            adapt_pal_elf(b"\x7fELF" + b"\x00" * 10)


class IsPalTests(unittest.TestCase):
    def test_detects_pal_object(self) -> None:
        self.assertTrue(is_pal_code_object(make_elf()))

    def test_rejects_hsa_object(self) -> None:
        self.assertFalse(is_pal_code_object(make_elf(osabi=ELFOSABI_AMDGPU_HSA, abiversion=4)))

    def test_rejects_garbage(self) -> None:
        self.assertFalse(is_pal_code_object(b"nope"))


class SummarizeAdaptationTests(unittest.TestCase):
    def test_counts_and_targets(self) -> None:
        summary = summarize_adaptation(
            [
                {"index": 0, "adapted": True, "gfx_target": "gfx1100", "text_identical": True},
                {"index": 1, "adapted": True, "gfx_target": "gfx1100", "text_identical": True},
                {"index": 2, "adapted": False, "reason": "already_hsa", "gfx_target": "gfx1030", "text_identical": True},
                {"index": 3, "error": "boom"},
            ]
        )
        self.assertEqual(summary["adapter_version"], 2)
        self.assertEqual(summary["code_object_count"], 4)
        self.assertEqual(summary["adapted_count"], 2)
        self.assertEqual(summary["already_hsa_count"], 1)
        self.assertEqual(summary["failed_count"], 1)
        self.assertEqual(summary["gfx_targets"], {"gfx1100": 2, "gfx1030": 1})
        self.assertEqual(summary["text_identical_count"], 3)
        self.assertEqual(summary["failures"], [{"index": 3, "error": "boom"}])


if __name__ == "__main__":
    unittest.main()
