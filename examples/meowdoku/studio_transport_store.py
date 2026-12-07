"""Read-only view of completed per-object native Studio transport archives."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_RUN = re.compile(r"[0-9]{13}-[0-9a-f]{32}\Z")


def runs_for_object(root: Path, digest: str) -> list[dict]:
    if not _DIGEST.fullmatch(digest):
        raise ValueError("invalid saved object digest")
    folder = Path(root) / digest / "runs"
    if not folder.is_dir():
        return []
    out = []
    for run in sorted(folder.iterdir(), reverse=True):
        if not run.is_dir() or not _RUN.fullmatch(run.name):
            continue
        manifest = run / "manifest.json"
        if not manifest.is_file() or manifest.stat().st_size > 65536:
            continue
        try:
            value = json.loads(manifest.read_text(encoding="utf-8"))
            if (value.get("schema") != "studio-object-native-history-v1"
                    or value.get("receipt", {}).get("object_digest") != digest
                    or not isinstance(value.get("counts"), dict)):
                continue
            out.append({"run": run.name, "receipt": value["receipt"],
                        "counts": value["counts"],
                        "transform": value.get("transform")})
        except (OSError, ValueError, TypeError):
            continue
    return out


def manifest_for_run(root: Path, digest: str, run_name: str) -> bytes:
    if not _DIGEST.fullmatch(digest) or not _RUN.fullmatch(run_name):
        raise ValueError("invalid optical transform run")
    path = Path(root) / digest / "runs" / run_name / "manifest.json"
    raw = path.read_bytes()
    if len(raw) > 65536:
        raise ValueError("optical transform receipt exceeds limit")
    value = json.loads(raw)
    if (value.get("schema") != "studio-object-native-history-v1"
            or value.get("receipt", {}).get("object_digest") != digest):
        raise ValueError("optical transform receipt belongs to another object")
    return raw


def transform_for_run(root: Path, digest: str, run_name: str) -> tuple[Path, int]:
    """Locate and verify the saved native boundary point graph."""
    manifest = json.loads(manifest_for_run(root, digest, run_name))
    info = manifest.get("transform")
    if (not isinstance(info, dict)
            or info.get("schema") not in {
                "studio-boundary-input-to-exit-points-v1",
                "studio-boundary-points-graph-v2",
                "studio-boundary-point-edges-v3",
            }
            or info.get("file") != "transform-rows.jsonl"
            or not _DIGEST.fullmatch(str(info.get("sha256", "")))
            or type(info.get("bytes")) is not int or info["bytes"] < 0):
        raise ValueError("run has no paired optical transform")
    path = Path(root) / digest / "runs" / run_name / "transform-rows.jsonl"
    digest_check = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            digest_check.update(block)
    if size != info["bytes"] or digest_check.hexdigest() != info["sha256"]:
        raise ValueError("paired optical transform checksum mismatch")
    return path, size
