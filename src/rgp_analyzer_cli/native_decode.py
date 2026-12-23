from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .decode_bridge import decoder_bridge, find_code_object_record
from .pal_elf import PAL_ADAPTER_VERSION, PalElfError, adapt_pal_elf, summarize_adaptation
from .parser import materialize_code_object_payload
from .pc_coverage import PC_COVERAGE_SCHEMA_VERSION, summarize_pc_coverage
from .sqtt_stitch import stitch_hotspots


#: Bump when the native helper's JSON schema or decode behaviour changes.
DECODER_HELPER_VERSION = 2


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def file_identity(path: Path | None) -> dict[str, Any] | None:
    """Return a cheap identity for a binary, or None when it does not exist."""
    if path is None or not path.exists():
        return None
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def decode_cache_signature(helper: Path | None, decoder_lib_dir: Path | None) -> dict[str, Any]:
    """Inputs that must invalidate a cached decode when they change."""
    decoder_lib = None
    if decoder_lib_dir is not None:
        decoder_lib = decoder_lib_dir / "librocprof-trace-decoder.so"
    return {
        "pal_adapter_version": PAL_ADAPTER_VERSION,
        "pc_coverage_schema_version": PC_COVERAGE_SCHEMA_VERSION,
        "decoder_helper_version": DECODER_HELPER_VERSION,
        "helper": file_identity(helper),
        "decoder_lib": file_identity(decoder_lib),
    }


def build_native_helper(repo_root_path: Path) -> Path:
    build_script = repo_root_path / "native" / "rocm_sqtt_decoder_helper" / "build.sh"
    proc = subprocess.run([str(build_script)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"failed to build helper\n{proc.stdout}\n{proc.stderr}")
    helper = repo_root_path / "native" / "rocm_sqtt_decoder_helper" / "build" / "rocm-sqtt-decoder-helper"
    if not helper.exists():
        raise RuntimeError(f"helper build succeeded but executable was not found at {helper}")
    return helper


def default_decoder_lib_dir() -> Path | None:
    candidates = []
    env = os.environ.get("RGP_ANALYZER_DECODER_LIB_DIR")
    if env:
        candidates.append(Path(env))
    candidates.extend(
        [
            repo_root() / ".cache" / "deps" / "decoder",
            Path("/home/taowen/projects/rocprof-trace-decoder/releases/linux_glibc_2_28_x86_64"),
            Path("/opt/rocm/lib"),
        ]
    )
    for candidate in candidates:
        if (candidate / "librocprof-trace-decoder.so").exists():
            return candidate
    return None


def resolve_helper_path(repo_root_path: Path, helper: Path | None, build_helper_flag: bool) -> Path:
    resolved = helper or (repo_root_path / "native" / "rocm_sqtt_decoder_helper" / "build" / "rocm-sqtt-decoder-helper")
    if build_helper_flag or not resolved.exists():
        resolved = build_native_helper(repo_root_path)
    return resolved


def prepare_decode_artifacts(
    report: dict[str, Any],
    *,
    temp_root: Path,
    stream_limit: int,
    adapt_pal: bool = True,
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    bridge = decoder_bridge(report)
    code_dir = temp_root / "code-objects"
    sqtt_dir = temp_root / "sqtt"
    code_dir.mkdir(parents=True, exist_ok=True)
    sqtt_dir.mkdir(parents=True, exist_ok=True)

    manifest_lines = [
        "# manifest for rocm_sqtt_decoder_helper",
        "# type<TAB>fields...",
    ]

    adaptation_results: list[dict[str, Any]] = []
    for item in bridge["entries"]:
        record = find_code_object_record(report, item["code_object_index"])
        if record is None:
            continue
        text_section = next(
            (section for section in record.get("elf", {}).get("sections", []) if section.get("name") == ".text"),
            None,
        )
        if text_section is not None:
            item["text_vaddr"] = int(text_section.get("addr", 0) or 0)
            item["text_size"] = int(text_section.get("size", 0) or 0)
            item["text_offset"] = int(text_section.get("offset", 0) or 0)
        path = code_dir / f"code-object-{item['bridge_index']:03d}.elf"
        payload = materialize_code_object_payload(report, record, pad_elf=True)
        if adapt_pal:
            try:
                payload, info = adapt_pal_elf(payload)
            except PalElfError as exc:
                adaptation_results.append(
                    {"index": item["code_object_index"], "error": str(exc)}
                )
                # Keep the original payload so the decoder still reports its own
                # rejection instead of silently dropping the object.
            else:
                adaptation_results.append({"index": item["code_object_index"], **info})
                item["text_vaddr"] = int(info.get("text_vaddr", item.get("text_vaddr", 0)) or 0)
                item["text_size"] = int(info.get("text_size", item.get("text_size", 0)) or 0)
                item["text_offset"] = int(info.get("text_offset", item.get("text_offset", 0)) or 0)
        path.write_bytes(payload)
        manifest_lines.append(
            "\t".join(
                [
                    "CO",
                    str(item["load_id"]),
                    str(item["load_addr"]),
                    str(item["load_size"]),
                    str(path),
                ]
            )
        )

    count = len(report["sqtt_data_chunks"])
    if stream_limit and stream_limit > 0:
        count = min(count, stream_limit)

    for index in range(count):
        desc = report["sqtt_descs"][index] if index < len(report["sqtt_descs"]) else {}
        chunk = report["sqtt_data_chunks"][index]
        path = sqtt_dir / f"sqtt-{index:03d}.bin"
        path.write_bytes(report["_blob"][chunk["payload_offset"] : chunk["payload_end"]])
        manifest_lines.append(
            "\t".join(
                [
                    "SQTT",
                    str(index),
                    str(desc.get("shader_engine_index", -1)),
                    str(desc.get("compute_unit_index", -1)),
                    str(path),
                ]
            )
        )

    manifest_path = temp_root / "decoder-manifest.tsv"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    return bridge, manifest_path, summarize_adaptation(adaptation_results)


def run_decode_helper(
    report: dict[str, Any],
    *,
    helper: Path,
    decoder_lib_dir: Path | None,
    stream_limit: int,
    hotspot_limit: int,
    strict: bool,
    as_json: bool,
    keep_temp: bool,
) -> dict[str, Any]:
    temp_root = Path(tempfile.mkdtemp(prefix="rgp-analyzer-decode-"))
    try:
        bridge, manifest_path, pal_adaptation = prepare_decode_artifacts(
            report, temp_root=temp_root, stream_limit=stream_limit
        )
        cmd = [str(helper), "--manifest", str(manifest_path), "--hotspot-limit", str(hotspot_limit)]
        if decoder_lib_dir is not None:
            cmd.extend(["--decoder-lib-dir", str(decoder_lib_dir)])
        if as_json:
            cmd.append("--json")
        if strict:
            cmd.append("--strict")

        env = dict(os.environ)
        if decoder_lib_dir is not None:
            env["ROCPROFILER_TRACE_DECODER_LIB_PATH"] = str(decoder_lib_dir)
            existing = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = str(decoder_lib_dir) if not existing else f"{decoder_lib_dir}:{existing}"

        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        parsed_json = None
        if as_json and proc.stdout.strip():
            parsed_json = json.loads(proc.stdout)
            stitched = stitch_hotspots(report, parsed_json)
            if stitched is not None:
                parsed_json["stitched"] = stitched
            parsed_json["bridge"] = bridge
            parsed_json["pal_adaptation"] = pal_adaptation
            parsed_json["hotspot_limit"] = hotspot_limit
            parsed_json["decode_scope"] = "sqtt_data_format"
            parsed_json["stitch_status"] = "unvalidated"
            parsed_json["pc_coverage"] = summarize_pc_coverage(parsed_json, bridge["entries"])
            resolved = int(parsed_json["pc_coverage"].get("resolved_observed_instructions", 0) or 0)
            observed = int(parsed_json["pc_coverage"].get("observed_hotspot_instructions", 0) or 0)
            if resolved > 0:
                parsed_json["stitch_status"] = "pc_attributed"
            elif observed > 0:
                parsed_json["stitch_status"] = "no_pc_attribution"
            parsed_json["pc_attribution_status"] = parsed_json["stitch_status"]
        return {
            "bridge": bridge,
            "pal_adaptation": pal_adaptation,
            "manifest_path": manifest_path,
            "temp_root": temp_root,
            "command": cmd,
            "decoder_lib_dir": str(decoder_lib_dir) if decoder_lib_dir else None,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "json": parsed_json,
            "kept_temp": keep_temp,
        }
    finally:
        if not keep_temp:
            shutil.rmtree(temp_root, ignore_errors=True)
