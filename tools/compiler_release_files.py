"""Collect explicitly selected, already written compiler outputs for a public program bundle."""
import hashlib
import json
from pathlib import Path

from src.compiler.application_product import ProductFile, SCHEMA


def collect(application=None, reductions=(), llvm_files=()):
    artifacts = {}
    entries = []

    def add(path, name, role, expected=None):
        if name in artifacts:
            raise ValueError(f"duplicate selected product path: {name}")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f"published file differs from its application manifest: {name}")
        artifacts[name] = data
        entries.append({"path": name, "kind": role, "bytes": len(data), "sha256": digest})

    if application is not None:
        manifest_path = Path(application).resolve(strict=True)
        manifest = json.loads(manifest_path.read_bytes())
        if manifest.get("schema") != SCHEMA:
            raise ValueError("select a turing.application-product.v1 application.json")
        root = manifest_path.parent
        refs = [(manifest["program"]["api"], "Program ABI")]
        for target, product in manifest["targets"].items():
            execution = product["execution"]
            refs.append((execution["artifact"], target + " " + execution["kind"]))
            if "manifest" in execution:
                refs.append((execution["manifest"], target + " execution manifest"))
            presentation = product.get("presentation")
            if presentation:
                refs.extend((presentation[key], target + " " + key) for key in ("deployment", "artifact"))
        add(manifest_path, "application/application.json", "Application manifest")
        for record, role in refs:
            ref = ProductFile(**record)
            path = (root / ref.path).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("selected application asset is outside its directory")
            name = "application/" + ref.path
            if name in artifacts:
                if hashlib.sha256(artifacts[name]).hexdigest() != ref.sha256:
                    raise ValueError("conflicting digests for one application path")
                continue
            add(path, name, role, ref.sha256)
    for selected, prefix, suffix, role in (
        (reductions, "numpy", ".py", "NumPy source"),
        (llvm_files, "llvm", ".ll", "LLVM IR"),
    ):
        for item in selected:
            path = Path(item)
            if path.suffix.lower() != suffix:
                raise ValueError(f"{role} selection needs a {suffix} file")
            add(path, prefix + "/" + path.name, role)
    return artifacts, entries
