"""Durable products for the compiled regions the source tree declares.

Every ``@compiled_region`` / ``compiled_module`` marker
(``src.compiled_regions``) is a boundary of
``whole_program_compiler_bootstrap.BOUNDARIES``.  This module brings each
one to a current product and keeps it:

* a region's VERSION is its declared contract plus the bytes of its source
  file.  The compiler toolchain is recorded but is NOT part of the version:
  a product is rebuilt only when its own source changed.  Correctness across
  compiler changes is the activation's job -- every product is re-verified
  against its receipt before it is installed
  (``compiler_bootstrap_runtime``), and a refused product leaves the
  authored Python running;
* a current product is never recompiled; older versions are pruned only
  after the new one exists (``build_product_retention``);
* each region kind goes to the builder that already owns it, never a second
  path:

  ``native-foundation``
      ``native_compiler_accelerators.install_compiler_accelerator``: the
      kernel's own content-addressed installation, loaded without lowering
      when it matches, compiled once when it does not.  Its key, not a
      region receipt, decides currency;
  ``compiled-region``
      the project product route: ``compile_project_product`` for the one
      marked call, ``verify_project_units_automatically``, then
      ``publish_compiler_bootstrap_products`` into the registry every
      compile activates at start;
  ``blocking-first-unit``, ``outer-partition``, ``frontend-partition``
      the whole-program bootstrap's own schedule (reported, not built here);
  ``rejected-boundary``
      never built: negative evidence.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

REPOSITORY = Path(__file__).resolve().parents[2]
PRODUCTS = REPOSITORY / "build" / "compiled-regions"
SCHEMA = "turing.compiled-region-product.v1"


@dataclass(frozen=True)
class RegionStatus:
    """What became of one region in one pass."""

    name: str
    kind: str
    version: str
    status: str  # current|built|refused|held|scheduled-elsewhere|rejected
    detail: str = ""
    product: str = ""


def region_version(boundary: Any, repository: Path | None = None) -> str:
    """The declared contract plus the region's source bytes: nothing else."""
    source = ((repository or REPOSITORY) / boundary.source).read_bytes()
    contract = {field: getattr(boundary, field) for field in (
        "name", "kind", "source", "entrypoint", "semantic", "consumes",
        "produces", "disposition")}
    return hashlib.sha256(json.dumps({
        "schema": SCHEMA, "contract": contract,
        "source_sha256": hashlib.sha256(source).hexdigest(),
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _receipt_path(root: Path) -> Path:
    return root / "region.json"


def _current(root: Path, version: str, retry_refused: bool) -> dict | None:
    path = _receipt_path(root)
    if not path.is_file():
        return None
    receipt = json.loads(path.read_text(encoding="utf-8"))
    settled = {"built"} if retry_refused else {"built", "refused"}
    if receipt.get("version") != version or receipt.get("status") not in settled:
        return None
    return receipt


def _write_receipt(root: Path, receipt: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    temporary = _receipt_path(root).with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(_receipt_path(root))


def _install_foundation(boundary, progress) -> tuple[str, str, str]:
    from .native_compiler_accelerators import install_compiler_accelerator

    try:
        provider = install_compiler_accelerator(boundary.semantic, progress=progress)
    except RuntimeError as error:  # its version's lease is held elsewhere
        return "held", str(error), ""
    except Exception as error:
        return "refused", f"{type(error).__name__}: {error}"[:2000], ""
    loaded = bool(provider.metadata.get("loaded_without_compilation"))
    return ("current" if loaded else "built",
            f"{getattr(provider, 'name', provider)!r}",
            str(provider.metadata.get("installation", "")))


def _build_project_region(boundary, root: Path, progress, jobs: int | None) -> str:
    from .project_compilation_product import compile_project_product
    from .whole_program_compiler_bootstrap import BOOTSTRAP_EXPANSION_POLICY

    product = root / "product"
    manifest = compile_project_product(
        REPOSITORY / boundary.source, product, entries=(boundary.entrypoint,),
        emit_native=True, expansion_policy=BOOTSTRAP_EXPANSION_POLICY, jobs=jobs,
        progress=progress,
    )
    results = manifest.get("automatic_native_verification", ())
    verified = [
        record for record in results
        if record.get("qualified_name") == boundary.entrypoint
        and record.get("status") == "verified"
        and record.get("native_probe_count", 0) > 0
        and record.get("probe_count") == record["native_probe_count"]
        and record.get("fallback_probe_count") == 0
    ]
    if not verified:
        reasons = "; ".join(f"{r.get('qualified_name')}: {r.get('status')} "
                            f"{r.get('reason', '')}" for r in results)
        raise ValueError(f"{boundary.entrypoint} did not verify: {reasons or 'no units'}")
    return f"verified {verified[0].get('native_probe_count', 0)} native probe(s)"


def build_compiled_regions(names: Iterable[str] | None = None, *,
                           retry_refused: bool = False,
                           jobs: int | None = None,
                           progress: Callable[[Any], None] | None = None,
                           ) -> tuple[RegionStatus, ...]:
    """Bring the named regions (all by default) to current products.

    A refusal is a settled result for its version, like a product: it is not
    retried until the region's source changes, unless ``retry_refused`` asks
    (after a compiler fix the region was waiting on).
    """

    from .build_product_retention import (
        compiler_product_lease, prune_stale_fingerprint_products,
    )
    from .project_compilation_product import compiler_toolchain_fingerprint
    from .whole_program_compiler_bootstrap import collected_boundaries

    if jobs is not None and jobs < 1:
        raise ValueError("project compilation jobs must be positive")
    selected = None if names is None else set(map(str, names))
    toolchain = compiler_toolchain_fingerprint()["sha256"]
    statuses: list[RegionStatus] = []
    for boundary in collected_boundaries():
        if selected is not None and boundary.name not in selected:
            continue
        version = region_version(boundary)
        root = PRODUCTS / boundary.name / version
        if boundary.kind == "rejected-boundary":
            statuses.append(RegionStatus(boundary.name, boundary.kind, version, "rejected",
                                         boundary.disposition))
            continue
        if boundary.kind not in {"native-foundation", "compiled-region"}:
            statuses.append(RegionStatus(boundary.name, boundary.kind, version,
                                         "scheduled-elsewhere", "whole-program bootstrap"))
            continue
        if boundary.kind == "native-foundation":
            status, detail, product = _install_foundation(boundary, progress)
            statuses.append(RegionStatus(boundary.name, boundary.kind, version,
                                         status, detail, product))
            continue
        current = _current(root, version, retry_refused)
        if current is not None:
            settled = "current" if current["status"] == "built" else "refused"
            statuses.append(RegionStatus(boundary.name, boundary.kind, version, settled,
                                         current.get("detail", ""), root.as_posix()))
            continue
        with compiler_product_lease(root):
            try:
                detail = _build_project_region(boundary, root, progress, jobs)
                status = "built"
            except Exception as error:  # kept as the region's receipt
                detail, status = f"{type(error).__name__}: {error}"[:2000], "refused"
            _write_receipt(root, {
                "schema": SCHEMA, "name": boundary.name, "kind": boundary.kind,
                "version": version, "source": boundary.source,
                "entrypoint": boundary.entrypoint, "semantic": boundary.semantic,
                "status": status, "detail": detail,
                "compiler_toolchain_sha256": toolchain,
            })
        if status == "built":
            prune_stale_fingerprint_products(root.parent, version)
        statuses.append(RegionStatus(boundary.name, boundary.kind, version, status,
                                     detail, root.as_posix()))
    _publish_project_regions()
    return tuple(statuses)


def _publish_project_regions() -> Path | None:
    """Pin every current, verified project-region product in the registry."""

    from .compiler_bootstrap_runtime import publish_compiler_bootstrap_products

    products = []
    for receipt_path in sorted(PRODUCTS.glob("*/*/region.json")):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("kind") == "compiled-region" and receipt.get("status") == "built":
            products.append(receipt_path.parent / "product")
    if not products:
        return None
    return publish_compiler_bootstrap_products(products)


__all__ = ["PRODUCTS", "RegionStatus", "build_compiled_regions", "region_version"]
