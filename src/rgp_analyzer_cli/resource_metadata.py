from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .amdgpu_metadata import extract_stage_metadata
from .parser import materialize_code_object_payload


RESOURCE_PATTERNS = {
    "entry_point": re.compile(r"\.entry_point:\s+(\S+)"),
    "lds_size": re.compile(r"\.lds_size:\s+(\d+)"),
    "scratch_memory_size": re.compile(r"\.scratch_memory_size:\s+(\d+)"),
    "sgpr_count": re.compile(r"\.sgpr_count:\s+(\d+)"),
    "vgpr_count": re.compile(r"\.vgpr_count:\s+(\d+)"),
    "wavefront_size": re.compile(r"\.wavefront_size:\s+(\d+)"),
    "spill_threshold": re.compile(r"\.spill_threshold:\s+(\d+)"),
    "user_data_limit": re.compile(r"\.user_data_limit:\s+(\d+)"),
    "api": re.compile(r"\.api:\s+(\S+)"),
}

PIPELINE_HASH_PATTERN = re.compile(
    r"\.internal_pipeline_hash:\s*\n\s*-\s*(\d+)\s*\n\s*-\s*(\d+)",
    re.MULTILINE,
)
API_SHADER_HASH_PATTERN = re.compile(
    r"\.api_shader_hash:\s*\n\s*-\s*(\d+)\s*\n\s*-\s*(\d+)",
    re.MULTILINE,
)


def _pick_readelf(tool: str | None = None) -> str:
    candidates = [tool] if tool else []
    candidates.extend(["llvm-readelf-18", "llvm-readelf", "readelf"])
    for candidate in candidates:
        if candidate:
            resolved = shutil.which(candidate)
            if resolved:
                return resolved
    raise RuntimeError("llvm-readelf/readelf tool not found")


def _collect_code_object_records(report: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for db in report["code_object_databases"]:
        records.extend(db["records"])
    return records


def _flat_from_metadata(record: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    pipelines = metadata.get("pipelines") or []
    pipeline = pipelines[0] if pipelines else {}
    stages = pipeline.get("stages") or []
    primary = stages[0] if stages else {}
    stage_entry_points = {
        stage["hardware_stage"]: stage.get("entry_point")
        for stage in stages
        if stage.get("hardware_stage")
    }
    stage_resources = {
        stage["hardware_stage"]: {
            "entry_point": stage.get("entry_point"),
            "vgpr_count": stage.get("vgpr_count"),
            "sgpr_count": stage.get("sgpr_count"),
            "lds_size": stage.get("lds_size"),
            "scratch_memory_size": stage.get("scratch_memory_size"),
            "wavefront_size": stage.get("wavefront_size"),
            "api_stage": stage.get("api_stage"),
            "api_shader_hash": stage.get("api_shader_hash"),
        }
        for stage in stages
        if stage.get("hardware_stage")
    }
    return {
        "index": record["index"],
        "tool": "amdgpu-note-msgpack",
        "returncode": 0,
        "entry_point": primary.get("entry_point"),
        "entry_points": [stage.get("entry_point") for stage in stages if stage.get("entry_point")],
        "lds_size": primary.get("lds_size"),
        "scratch_memory_size": primary.get("scratch_memory_size"),
        "sgpr_count": primary.get("sgpr_count"),
        "vgpr_count": primary.get("vgpr_count"),
        "wavefront_size": primary.get("wavefront_size"),
        "spill_threshold": pipeline.get("spill_threshold"),
        "user_data_limit": pipeline.get("user_data_limit"),
        "api": pipeline.get("api"),
        "internal_pipeline_hash": pipeline.get("internal_pipeline_hash"),
        "api_shader_hash": primary.get("api_shader_hash"),
        "stdout": "",
        "stderr": "",
        "metadata_source": metadata.get("source"),
        "metadata_status": metadata.get("status"),
        "metadata_issues": metadata.get("issues", []),
        "pipeline_count": len(pipelines),
        "stages": stages,
        "stage_entry_points": stage_entry_points,
        "stage_resources": stage_resources,
        "is_compute_pipeline": bool(pipeline.get("has_compute_stage")),
        "is_graphics_pipeline": bool(pipeline.get("has_graphics_stages")),
    }


def _readelf_item(
    report: dict[str, Any],
    record: dict[str, Any],
    readelf: str,
    tmpdir_path: Path,
) -> dict[str, Any]:
    payload = materialize_code_object_payload(report, record, pad_elf=True)
    path = tmpdir_path / f"code-object-{record['index']:03d}.elf"
    path.write_bytes(payload)
    proc = subprocess.run([readelf, "-n", str(path)], capture_output=True, text=True)
    parsed: dict[str, Any] = {
        "index": record["index"],
        "tool": readelf,
        "returncode": proc.returncode,
        "entry_point": None,
        "entry_points": [],
        "lds_size": None,
        "scratch_memory_size": None,
        "sgpr_count": None,
        "vgpr_count": None,
        "wavefront_size": None,
        "spill_threshold": None,
        "user_data_limit": None,
        "api": None,
        "internal_pipeline_hash": None,
        "api_shader_hash": None,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "metadata_source": "readelf_text_fallback",
        "metadata_status": "fallback",
        "metadata_issues": [],
        "pipeline_count": 1 if proc.returncode == 0 else 0,
        "stages": [],
        "stage_entry_points": {},
        "stage_resources": {},
        "is_compute_pipeline": False,
        "is_graphics_pipeline": False,
    }
    for key, pattern in RESOURCE_PATTERNS.items():
        match = pattern.search(proc.stdout)
        if not match:
            continue
        value = match.group(1)
        parsed[key] = int(value) if value.isdigit() else value
    if parsed["entry_point"]:
        parsed["entry_points"] = [parsed["entry_point"]]
    pipeline_hash_match = PIPELINE_HASH_PATTERN.search(proc.stdout)
    if pipeline_hash_match:
        parsed["internal_pipeline_hash"] = [
            int(pipeline_hash_match.group(1)),
            int(pipeline_hash_match.group(2)),
        ]
    api_shader_hash_match = API_SHADER_HASH_PATTERN.search(proc.stdout)
    if api_shader_hash_match:
        parsed["api_shader_hash"] = [
            int(api_shader_hash_match.group(1)),
            int(api_shader_hash_match.group(2)),
        ]
    return parsed


def extract_resource_metadata(
    report: dict[str, Any], tool: str | None = None, limit: int = 10
) -> list[dict[str, Any]]:
    """Extract static per-stage resources from embedded code objects.

    The MessagePack ``NT_AMDGPU_METADATA`` note is preferred because it keeps
    every hardware stage of a graphics pipeline. The historical ``readelf -n``
    text path remains as a fallback for captures whose note cannot be decoded.
    """

    records = _collect_code_object_records(report)[:limit]
    results: list[dict[str, Any]] = []
    readelf: str | None = None

    with tempfile.TemporaryDirectory(prefix="rgp-analyzer-note-") as tmpdir:
        tmpdir_path = Path(tmpdir)
        for record in records:
            metadata = extract_stage_metadata(report, record)
            if metadata.get("status") == "ok" and metadata.get("pipelines"):
                results.append(_flat_from_metadata(record, metadata))
                continue
            if readelf is None:
                readelf = _pick_readelf(tool)
            results.append(_readelf_item(report, record, readelf, tmpdir_path))

    return results
