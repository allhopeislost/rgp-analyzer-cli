#!/usr/bin/env python3
"""Export every PS-stage ISA/machine-code range from an existing .rgp capture.

This is a bounded scratch/export helper, not a new analyzer CLI. It reads the
embedded AMDGPU-PAL code objects, resolves each pixel-stage entry symbol, and
writes the exact machine-code bytes plus hashes and optional disassembly. It
does not run the GPU and does not need the native decoder.

The export is meant to be matched against RenderDoc/KHR pipeline executable
properties or build artifacts by exact machine-code bytes. A VGPR count or a
source SPIR-V hash is not native identity by itself. Multiple pipeline hashes
may share the same stage bytes (pipeline variants/compile flags), so the JSON
keeps every candidate and its pipeline hash.

Usage:
    PYTHONPATH=src python3 scripts/export_ps_stage_isa.py <capture.rgp> <outdir>
    PYTHONPATH=src python3 scripts/export_ps_stage_isa.py <capture.rgp> <outdir> \
        --include-const-bytes --no-disassembly
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from rgp_analyzer_cli.amdgpu_metadata import extract_stage_metadata
from rgp_analyzer_cli.parser import materialize_code_object_payload, parse_rgp


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _elf_sections(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        section.get("name"): section
        for section in (record.get("elf") or {}).get("sections", [])
        if section.get("name")
    }


def _symbol_bounds(
    record: dict[str, Any], symbol_name: str, text_size: int
) -> tuple[int, int, int] | None:
    symbols = (record.get("elf") or {}).get("symbols") or []
    for index, symbol in enumerate(symbols):
        if symbol.get("name") != symbol_name:
            continue
        value = int(symbol.get("value") or 0)
        size = int(symbol.get("size") or 0)
        if size <= 0:
            next_values = [
                int(other.get("value") or 0)
                for other in symbols[index + 1 :]
                if int(other.get("value") or 0) > value
            ]
            end = min(next_values) if next_values else text_size
            size = max(0, end - value)
        start = max(0, min(value, text_size))
        end = max(start, min(value + size, text_size))
        return start, end, end - start
    return None


def _disassemble(elf_path: Path, start: int, end: int) -> list[str]:
    tool = shutil.which("llvm-objdump")
    if not tool or end <= start:
        return []
    proc = subprocess.run(
        [
            tool,
            "-d",
            f"--start-address=0x{start:x}",
            f"--stop-address=0x{end:x}",
            str(elf_path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return []
    lines = []
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("Disassembly of section"):
            continue
        if stripped.startswith("/") or stripped.startswith(".amdgcn_target"):
            continue
        lines.append(line.rstrip())
    return lines


def _const_sections(
    payload: bytes,
    sections: dict[str, dict[str, Any]],
    *,
    include_bytes: bool,
) -> list[dict[str, Any]]:
    result = []
    for name in (".rodata", ".data", ".bss"):
        section = sections.get(name)
        if not section:
            continue
        offset = int(section.get("offset") or 0)
        size = int(section.get("size") or 0)
        data = payload[offset : offset + size] if name != ".bss" else b""
        entry = {
            "name": name,
            "size": size,
            "sha256": _sha256(data) if data else None,
            "included_bytes": bool(include_bytes and data),
        }
        if include_bytes and data:
            entry["base64"] = base64.b64encode(data).decode("ascii")
        result.append(entry)
    return result


def export_ps_stages(
    capture: Path,
    outdir: Path,
    *,
    include_const_bytes: bool = False,
    include_disassembly: bool = True,
) -> dict[str, Any]:
    report = parse_rgp(capture)
    outdir.mkdir(parents=True, exist_ok=True)
    capture_bytes = capture.read_bytes()
    stages: list[dict[str, Any]] = []
    seen_hashes: dict[str, list[dict[str, Any]]] = {}

    records = []
    for database in report.get("code_object_databases", []):
        records.extend(database.get("records", []))

    with tempfile.TemporaryDirectory(prefix="rgp-ps-export-") as tmpdir:
        tmp = Path(tmpdir)
        for record in records:
            metadata = extract_stage_metadata(report, record)
            if metadata.get("status") != "ok":
                continue
            payload = materialize_code_object_payload(report, record, pad_elf=False)
            sections = _elf_sections(record)
            text_section = sections.get(".text")
            if not text_section:
                continue
            text_offset = int(text_section.get("offset") or 0)
            text_size = int(text_section.get("size") or 0)
            text_bytes = payload[text_offset : text_offset + text_size]
            text_sha = _sha256(text_bytes)
            elf_path = tmp / f"co-{record['index']:03d}.elf"
            elf_path.write_bytes(payload)

            for pipeline in metadata.get("pipelines", []):
                pipeline_hash = pipeline.get("internal_pipeline_hash")
                for stage in pipeline.get("stages", []):
                    if stage.get("hardware_stage") != "ps":
                        continue
                    symbol = stage.get("entry_point")
                    if not symbol:
                        continue
                    bounds = _symbol_bounds(record, symbol, text_size)
                    if bounds is None:
                        continue
                    start, end, size = bounds
                    machine_code = text_bytes[start:end]
                    machine_sha = _sha256(machine_code)
                    disassembly = (
                        _disassemble(elf_path, start, end)
                        if include_disassembly
                        else []
                    )
                    entry = {
                        "code_object_index": record.get("index"),
                        "hardware_stage": "ps",
                        "api_stage": stage.get("api_stage"),
                        "symbol": symbol,
                        "symbol_value": start,
                        "symbol_size": size,
                        "text_section_size": text_size,
                        "text_section_sha256": text_sha,
                        "machine_code_sha256": machine_sha,
                        "machine_code_hex": machine_code.hex(),
                        "machine_code_bytes": size,
                        "api_shader_hash": stage.get("api_shader_hash"),
                        "pipeline_hash": pipeline_hash,
                        "vgpr_count": stage.get("vgpr_count"),
                        "sgpr_count": stage.get("sgpr_count"),
                        "lds_size": stage.get("lds_size"),
                        "scratch_memory_size": stage.get("scratch_memory_size"),
                        "wavefront_size": stage.get("wavefront_size"),
                        "const_sections": _const_sections(
                            payload, sections, include_bytes=include_const_bytes
                        ),
                        "disassembly": disassembly,
                        "identity_semantics": (
                            "machine_code_sha256 is native identity for this stage "
                            "range; VGPR/source SPIR-V hash alone is not. Pipeline "
                            "hashes may differ while stage bytes are identical."
                        ),
                    }
                    stages.append(entry)
                    seen_hashes.setdefault(machine_sha, []).append(
                        {
                            "code_object_index": record.get("index"),
                            "pipeline_hash": pipeline_hash,
                            "api_shader_hash": stage.get("api_shader_hash"),
                        }
                    )

    duplicates = {
        digest: candidates
        for digest, candidates in seen_hashes.items()
        if len(candidates) > 1
    }
    payload = {
        "export_kind": "rgp_ps_stage_isa",
        "capture": str(capture),
        "capture_sha256": _sha256(capture_bytes),
        "capture_size_bytes": len(capture_bytes),
        "ps_stage_count": len(stages),
        "unique_machine_code_hashes": len(seen_hashes),
        "duplicate_machine_code_hashes": duplicates,
        "stages": stages,
        "notes": [
            "Exact machine-code bytes are the native stage identity; VGPR counts "
            "and source SPIR-V hashes are not sufficient.",
            "The same stage bytes can appear under multiple pipeline hashes "
            "(variants/compile flags); keep all candidates.",
            "This export does not prove the stage executed in the captured frame; "
            "it is a static loaded-code-object inventory.",
        ],
    }
    json_path = outdir / "ps_stage_isa_export.json"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    bin_dir = outdir / "ps_stage_bytes"
    bin_dir.mkdir(exist_ok=True)
    for stage in stages:
        name = (
            f"co{stage['code_object_index']:03d}_{stage['symbol']}_"
            f"{stage['machine_code_sha256'][:16]}.bin"
        )
        (bin_dir / name).write_bytes(bytes.fromhex(stage["machine_code_hex"]))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--include-const-bytes", action="store_true")
    parser.add_argument("--no-disassembly", action="store_true")
    args = parser.parse_args()
    payload = export_ps_stages(
        args.capture,
        args.outdir,
        include_const_bytes=args.include_const_bytes,
        include_disassembly=not args.no_disassembly,
    )
    print(
        json.dumps(
            {
                "capture": payload["capture"],
                "ps_stage_count": payload["ps_stage_count"],
                "unique_machine_code_hashes": payload["unique_machine_code_hashes"],
                "duplicate_machine_code_hashes": len(
                    payload["duplicate_machine_code_hashes"]
                ),
                "json": str(args.outdir / "ps_stage_isa_export.json"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
