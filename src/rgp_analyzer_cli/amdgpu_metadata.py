"""AMDGPU code-object metadata extraction for RADV `.rgp` captures.

Mesa embeds a ``NT_AMDGPU_METADATA`` ELF note in every code object. The note is
MessagePack and describes the pipeline as a whole plus each hardware stage:

* ``.shaders`` maps API stages (``.vertex``, ``.pixel``, ``.compute``, ...) to
  their ``.api_shader_hash`` and ``.hardware_mapping``.
* ``.hardware_stages`` maps hardware stages (``.gs``, ``.ps``, ``.cs``, ...) to
  ``.entry_point`` and the static resource counts (VGPR, SGPR, LDS, scratch,
  wavefront size).
* ``.internal_pipeline_hash`` is the key used by ``PSO_CORRELATION``.

This is the reliable source for per-graphics-stage resource facts. The older
``readelf -n`` text path only exposed the pipeline-level ``.entry_point`` and
silently lost the pixel stage of a VS+PS pipeline.
"""

from __future__ import annotations

from typing import Any

from .msgpack_min import MsgpackError, unpack_with_trailing


NT_AMDGPU_METADATA = 32
METADATA_NOTE_NAME = "AMDGPU"

HARDWARE_STAGE_ORDER = ["vs", "ls", "hs", "es", "gs", "ps", "cs"]
API_STAGE_NAMES = {
    ".vertex": "vertex",
    ".pixel": "pixel",
    ".compute": "compute",
    ".geometry": "geometry",
    ".hull": "hull",
    ".domain": "domain",
    ".mesh": "mesh",
    ".amplification": "amplification",
    ".raygen": "raygen",
    ".anyhit": "anyhit",
    ".closesthit": "closesthit",
    ".miss": "miss",
    ".intersection": "intersection",
    ".callable": "callable",
}


def _stage_name(value: str) -> str:
    return value[1:] if value.startswith(".") else value


def find_metadata_note(record: dict[str, Any]) -> dict[str, Any] | None:
    elf = record.get("elf") or {}
    for note in elf.get("notes", []):
        if note.get("name") == METADATA_NOTE_NAME and note.get("type") == NT_AMDGPU_METADATA:
            return note
    return None


def decode_pipeline_metadata(report: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Decode the AMDGPU metadata note of one code-object record.

    Returns a structured result instead of raising so callers can report a
    malformed note without losing the rest of the capture.
    """

    result: dict[str, Any] = {
        "code_object_index": record.get("index"),
        "status": "missing",
        "issues": [],
        "pipelines": [],
        "source": "amdgpu_note_msgpack",
    }
    note = find_metadata_note(record)
    if note is None:
        result["issues"].append("No NT_AMDGPU_METADATA note found in the ELF.")
        return result

    payload_offset = int(record.get("payload_offset", 0)) + int(note.get("desc_offset", 0))
    payload_size = int(note.get("desc_size", 0))
    blob = report.get("_blob") or b""
    if payload_size <= 0 or payload_offset < 0 or payload_offset + payload_size > len(blob):
        result["status"] = "invalid"
        result["issues"].append(
            f"Metadata note range is invalid: offset={payload_offset} size={payload_size}"
        )
        return result

    try:
        # ELF note payloads are 4-byte aligned; Mesa's MessagePack document can
        # be followed by up to three padding bytes inside desc_size.
        payload = blob[payload_offset : payload_offset + payload_size].rstrip(b"\x00")
        document, trailing = unpack_with_trailing(payload, max_trailing=3)
        if trailing:
            result["issues"].append(
                f"Metadata note has {trailing} trailing padding bytes after the MessagePack document."
            )
    except MsgpackError as exc:
        result["status"] = "invalid"
        result["issues"].append(f"Metadata note is not valid MessagePack: {exc}")
        return result

    if not isinstance(document, dict):
        result["status"] = "invalid"
        result["issues"].append("Metadata root is not a map.")
        return result

    pipelines = document.get("amdpal.pipelines")
    if not isinstance(pipelines, list):
        result["status"] = "invalid"
        result["issues"].append("Metadata has no amdpal.pipelines array.")
        return result

    for pipeline in pipelines:
        if isinstance(pipeline, dict):
            result["pipelines"].append(pipeline)

    result["status"] = "ok" if result["pipelines"] else "empty"
    if not result["pipelines"]:
        result["issues"].append("amdpal.pipelines is empty.")
    return result


def _normalize_stage_resources(stage: dict[str, Any]) -> dict[str, Any]:
    return {
        "entry_point": stage.get(".entry_point"),
        "vgpr_count": stage.get(".vgpr_count"),
        "sgpr_count": stage.get(".sgpr_count"),
        "lds_size": stage.get(".lds_size"),
        "scratch_memory_size": stage.get(".scratch_memory_size"),
        "wavefront_size": stage.get(".wavefront_size"),
    }


def summarize_pipeline(pipeline: dict[str, Any]) -> dict[str, Any]:
    """Turn one raw ``amdpal.pipelines`` entry into a stable report shape."""

    shaders = pipeline.get(".shaders") if isinstance(pipeline.get(".shaders"), dict) else {}
    hardware_stages = (
        pipeline.get(".hardware_stages")
        if isinstance(pipeline.get(".hardware_stages"), dict)
        else {}
    )

    api_stage_by_hardware: dict[str, dict[str, Any]] = {}
    for api_stage_key, shader in shaders.items():
        if not isinstance(shader, dict):
            continue
        mapping = shader.get(".hardware_mapping")
        if not isinstance(mapping, list):
            continue
        for hardware_stage in mapping:
            if isinstance(hardware_stage, str):
                api_stage_by_hardware.setdefault(
                    _stage_name(hardware_stage),
                    {
                        "api_stage": API_STAGE_NAMES.get(api_stage_key, _stage_name(api_stage_key)),
                        "api_shader_hash": shader.get(".api_shader_hash"),
                    },
                )

    stages: list[dict[str, Any]] = []
    for hardware_stage_key, stage in hardware_stages.items():
        if not isinstance(stage, dict):
            continue
        hardware_stage = _stage_name(hardware_stage_key)
        api_info = api_stage_by_hardware.get(hardware_stage, {})
        entry = {
            "hardware_stage": hardware_stage,
            "api_stage": api_info.get("api_stage"),
            "api_shader_hash": api_info.get("api_shader_hash"),
            **_normalize_stage_resources(stage),
            "scope": "code_object_stage",
        }
        stages.append(entry)

    stages.sort(
        key=lambda item: (
            HARDWARE_STAGE_ORDER.index(item["hardware_stage"])
            if item["hardware_stage"] in HARDWARE_STAGE_ORDER
            else len(HARDWARE_STAGE_ORDER),
            item["hardware_stage"],
        )
    )

    return {
        "internal_pipeline_hash": pipeline.get(".internal_pipeline_hash"),
        "api": pipeline.get(".api"),
        "spill_threshold": pipeline.get(".spill_threshold"),
        "user_data_limit": pipeline.get(".user_data_limit"),
        "stages": stages,
        "stage_count": len(stages),
        "has_compute_stage": any(stage["hardware_stage"] == "cs" for stage in stages),
        "has_graphics_stages": any(
            stage["hardware_stage"] in {"vs", "ls", "hs", "es", "gs", "ps"} for stage in stages
        ),
    }


def extract_stage_metadata(report: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    decoded = decode_pipeline_metadata(report, record)
    pipelines = [summarize_pipeline(pipeline) for pipeline in decoded.get("pipelines", [])]
    return {
        "code_object_index": record.get("index"),
        "status": decoded.get("status"),
        "source": decoded.get("source"),
        "issues": decoded.get("issues", []),
        "pipelines": pipelines,
        "pipeline_count": len(pipelines),
    }


def collect_stage_metadata(report: dict[str, Any], limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for database in report.get("code_object_databases", []):
        records.extend(database.get("records", []))
    if limit is not None:
        records = records[:limit]
    return [extract_stage_metadata(report, record) for record in records]
