"""Versioned native partitions of the compiler's existing outer stages.

The abandoned v1 experiment tried to replace the compiler with one DLL rooted
at ``compile_program``. That erased the useful boundaries already proved by
the compiler and made one enormous Python-object interface the prerequisite
for every gain. This module now describes one composition instead:

* the complete provenance core compiles and installs before any outer unit;
* a fresh interpreter selects the whole native book module once;
* existing native foundations are named, versioned boundary components;
* authored pieces, followed by the whole outer compiler stage, are submitted
  as a source list through the public compiler used by ordinary programs.

Every component version includes its authored source, its declared boundary
contract and the compiler toolchain fingerprint. Source changes therefore
select a new versioned product directory and can flow into later compiles;
stale native code is never silently selected for a changed source tree.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from .native_compiler_accelerators import (
    BROADCAST_SHAPES, DEAD_METADATA_ORDER, DEPENDENCY_LEVELS, METADATA_COPY,
    READ_ONLY_MODULE, TOPOLOGICAL_ORDER,
)


BOOTSTRAP_SCHEMA = "turing.partitioned-compiler-bootstrap.v2"
STRATEGY = "versioned-native-boundary-composition"
# First Pythonic bootstrap preserves ordinary loops and callable boundaries.
BOOTSTRAP_EXPANSION_POLICY = {"unroll_depth": 0, "inline_depth": 0,
                              "custom_version_depth": 0}


@dataclass(frozen=True)
class CompilerBoundary:
    """One coarse compiler boundary or an existing native foundation."""

    name: str
    kind: str
    source: str
    entrypoint: str
    semantic: str
    consumes: str
    produces: str
    disposition: str = "available"

    def receipt(self, repository: Path, toolchain: Mapping[str, Any],
                expansion_policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
        source_path = repository / self.source
        source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
        contract = {
            "name": self.name,
            "kind": self.kind,
            "source": self.source,
            "entrypoint": self.entrypoint,
            "semantic": self.semantic,
            "consumes": self.consumes,
            "produces": self.produces,
            "disposition": self.disposition,
        }
        if expansion_policy is not None:
            contract["expansion_policy"] = dict(expansion_policy)
        version = hashlib.sha256(json.dumps({
            "contract": contract,
            "source_sha256": source_sha256,
            "compiler_toolchain_sha256": toolchain["sha256"],
        }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        return {
            **contract,
            "source_sha256": source_sha256,
            "compiler_toolchain_sha256": toolchain["sha256"],
            "version": version,
        }


# The boundaries are DECLARED ON THE CODE THEY NAME, by the compiled-region
# marker (``src.compiled_regions``): ``@compiled_region(...)`` on a function,
# ``compiled_module(__name__, ...)`` for a whole-module compartment.  This
# list is the collected view of those markers, not a second registry.  The
# native foundations' semantics must be ``native_compiler_accelerators``
# semantics (checked below).  The metadata copier stays declared as negative
# evidence: versioned, but not an admitted component, because its frequently
# crossed object boundary lost decisively.
_KIND_ORDER = ("blocking-first-unit", "native-foundation", "rejected-boundary",
               "outer-partition", "frontend-partition", "compiled-region")
_FOUNDATION_SEMANTICS = frozenset({
    TOPOLOGICAL_ORDER, DEPENDENCY_LEVELS, DEAD_METADATA_ORDER,
    BROADCAST_SHAPES, READ_ONLY_MODULE, METADATA_COPY,
})
_COLLECTED: tuple[CompilerBoundary, ...] | None = None


def collected_boundaries() -> tuple[CompilerBoundary, ...]:
    """Every compiled region in the source tree, as its boundary record."""

    global _COLLECTED
    if _COLLECTED is None:
        from src.compiled_regions import collect_compiled_regions

        repository = Path(__file__).resolve().parents[2]
        regions = collect_compiled_regions(repository)
        unknown = [region.kind for region in regions if region.kind not in _KIND_ORDER]
        if unknown:
            raise ValueError(f"compiled regions of undeclared kinds: {sorted(set(unknown))}")
        for region in regions:
            if (region.kind in {"native-foundation", "rejected-boundary"}
                    and region.semantic not in _FOUNDATION_SEMANTICS):
                raise ValueError(
                    f"compiled region {region.name!r} names semantic "
                    f"{region.semantic!r}, which no compiler accelerator implements")
        ordered = sorted(enumerate(regions),
                         key=lambda item: (_KIND_ORDER.index(item[1].kind), item[0]))
        _COLLECTED = tuple(
            CompilerBoundary(region.name, region.kind, region.source, region.qualname,
                             region.semantic, region.consumes, region.produces,
                             disposition=region.disposition)
            for _index, region in ordered)
    return _COLLECTED


def __getattr__(name: str):
    if name == "BOUNDARIES":
        return collected_boundaries()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class WholeProgramCompilerProduct:
    """A canonical partitioned product for one versioned outer partition."""

    boundary: Mapping[str, Any]
    product: Mapping[str, Any]
    manifest: Path


def compiler_boundary_receipts(expansion_policy=None) -> tuple[dict[str, Any], ...]:
    from .project_compilation_product import compiler_toolchain_fingerprint

    repository = Path(__file__).resolve().parents[2]
    toolchain = compiler_toolchain_fingerprint()
    return tuple(boundary.receipt(repository, toolchain, expansion_policy)
                 for boundary in collected_boundaries())


def plan_whole_program_compiler(
    directory: str | Path,
    *,
    progress: Callable[[str], None] | None = None,
    expansion_policy: Mapping[str, Any] | None = None,
    **_legacy_options: Any,
) -> dict[str, Any]:
    """Publish the versioned composition without launching a compiler build."""

    destination = Path(directory).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    from .work_contract import active_contract, with_expansion_policy
    from .work_contract import expansion_policy as describe_expansion
    policy = describe_expansion(with_expansion_policy(active_contract(),
        BOOTSTRAP_EXPANSION_POLICY if expansion_policy is None else
        {**BOOTSTRAP_EXPANSION_POLICY, **expansion_policy}))
    boundaries = compiler_boundary_receipts(policy)
    target = next(
        boundary for boundary in boundaries
        if boundary["name"] == "provenance-core"
    )
    outer = next(boundary for boundary in boundaries
                 if boundary["name"] == "process-graph-lowering")
    receipt = {
        "schema": BOOTSTRAP_SCHEMA,
        "stage": "planned",
        "strategy": STRATEGY,
        "semantic_authority": "python-coordinator-and-identity-book",
        "expansion_policy": policy,
        "boundaries": list(boundaries),
        "next_partition": target,
        "outer_partition": outer,
        "bootstrap_schedule": [
            {"boundary": "provenance-core", "exclusive": True,
             "must_complete": ["compile", "verify", "install", "restart"]},
            {"boundary": "process-graph-lowering", "after": "provenance-core",
             "requires_backend": "native-provenance"},
        ],
        "source_update_policy": (
            "source-or-toolchain changes select a new versioned product; "
            "only receipt-verified matching products may activate"
        ),
        "product_retention_policy": (
            "keep the active fingerprint for every declared boundary; prune "
            "only inactive sibling directories named by 64 lowercase hex "
            "digits; preserve locked products for a later invocation"
        ),
    }
    path = destination / "plan.json"
    path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    if progress is not None:
        progress(
            "compiler-bootstrap: planned versioned boundary composition; "
            f"next={target['name']} version={target['version'][:12]}"
        )
    return receipt


def bootstrap_provenance_core(
    directory: str | Path,
    *,
    expansion_policy: Mapping[str, Any] | None = None,
    jobs: int | None = None,
    schedule_options: Mapping[str, Any] | None = None,
    stop_after_failure: bool = True,  # fast-fail by default, as ensure_native_provenance_core and the CLI do
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Complete the bootstrap's blocking provenance stage and nothing later."""

    destination = Path(directory).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    plan = plan_whole_program_compiler(destination, progress=progress,
                                       expansion_policy=expansion_policy)
    from .build_product_retention import (
        compiler_product_lease,
        prune_abandoned_product_temporaries,
        prune_stale_fingerprint_products,
    )
    for boundary in plan["boundaries"]:
        removed = prune_stale_fingerprint_products(
            destination / "products" / boundary["name"],
            boundary["version"],
        )
        if removed and progress is not None:
            progress(
                "compiler-bootstrap: pruned "
                f"{len(removed)} stale {boundary['name']} fingerprint "
                f"product{'s' if len(removed) != 1 else ''}; "
                f"active={boundary['version'][:12]}"
            )
    first = plan["next_partition"]
    active_product = (
        destination / "products" / first["name"] / first["version"]
    )
    from .compiler_bootstrap_runtime import ensure_native_provenance_core
    with compiler_product_lease(active_product):
        removed_temporaries = prune_abandoned_product_temporaries(
            active_product
        )
        if removed_temporaries and progress is not None:
            progress(
                "compiler-bootstrap: pruned "
                f"{len(removed_temporaries)} abandoned temporary "
                f"artifact{'s' if len(removed_temporaries) != 1 else ''} "
                "inside the active fingerprint"
            )
        core = ensure_native_provenance_core(
            active_product, jobs=jobs,
            schedule_options=dict(schedule_options or {}),
            stop_after_failure=bool(stop_after_failure), progress=progress)
    if core.get("backend") != "native":
        raise RuntimeError("outer compiler schedule requires native provenance core")
    return plan, core


def build_whole_program_compiler(
    directory: str | Path,
    *,
    expansion_policy: Mapping[str, Any] | None = None,
    jobs: int | None = None,
    minimum_worker_jobs: int = 1,
    source_compilation: str = "auto",
    max_total_resident_bytes: int | None = 10 << 30,
    minimum_total_resident_bytes: int = 2 << 30,
    system_reserve_bytes: int = 2 << 30,
    adaptive_memory_ceiling: bool = True,
    worker_resident_reservation_bytes: int = 2 << 30,
    max_worker_memory_bytes: int | None = 10 << 30,
    worker_elastic_available_percent: int = 75,
    progress: Callable[[str], None] | None = None,
) -> WholeProgramCompilerProduct:
    """Bootstrap the complete ProcessGraph-to-AOT outer partition.

    Bootstrap uses the same public source-list compiler entry as every other
    program. This function only selects the existing outer seam and gives the
    resulting product a source/toolchain-derived version directory; it owns no
    compilation, memory, timeout, or fallback policy of its own.
    """

    from .fortran_c_shell import lower_ast_source_to_ssa
    from .project_compilation_product import (DEFAULT_PROJECT_EXTRACTION_CONTRACT,
        discover_authored_calls, dependency_ordered_authored_calls)

    destination = Path(directory).resolve()
    plan, _core = bootstrap_provenance_core(
        destination, progress=progress, expansion_policy=expansion_policy, jobs=jobs,
        schedule_options={
            "max_total_resident_bytes": max_total_resident_bytes,
            "minimum_total_resident_bytes": minimum_total_resident_bytes,
            "system_reserve_bytes": system_reserve_bytes,
            "adaptive_memory_ceiling": adaptive_memory_ceiling,
            "worker_resident_reservation_bytes": worker_resident_reservation_bytes,
            "max_worker_memory_bytes": max_worker_memory_bytes,
            "worker_elastic_available_percent": worker_elastic_available_percent,
        })
    boundary = dict(plan["outer_partition"])
    repository = Path(__file__).resolve().parents[2]
    product_root = (
        destination / "products" / boundary["name"] / boundary["version"]
    )

    source_path = repository / boundary["source"]
    partitioned_options = {
        "max_total_resident_bytes": max_total_resident_bytes,
        "minimum_total_resident_bytes": minimum_total_resident_bytes,
        "system_reserve_bytes": system_reserve_bytes,
        "adaptive_memory_ceiling": adaptive_memory_ceiling,
        "worker_resident_reservation_bytes": worker_resident_reservation_bytes,
        "max_worker_memory_bytes": max_worker_memory_bytes,
        "worker_elastic_available_percent": (
            worker_elastic_available_percent
        ),
        "minimum_worker_jobs": minimum_worker_jobs,
    }
    if jobs is not None:
        partitioned_options["jobs"] = jobs
    source = source_path.read_text(encoding="utf-8")
    entry = boundary["entrypoint"]
    # Preserve the bootstrap's authored pieces -> outer-call schedule. This
    # list belongs to the caller; auto inside each compile makes no such list.
    pieces = tuple(call.qualified_name for call in discover_authored_calls(source)
                   if call.qualified_name.startswith(entry + ".<locals>."))
    schedule = dependency_ordered_authored_calls(source, (*pieces, entry))
    schedule = (*tuple(name for name in schedule if name != entry), entry)
    requests = [{"label": name, "entrypoint": name, "source_path": source_path,
                 "product_directory": product_root / "product", "authored_call": True,
                 "after": pieces if name == entry else (),
                 "extraction_contract": DEFAULT_PROJECT_EXTRACTION_CONTRACT,
                 "expansion_policy": plan["expansion_policy"]}
                for name in schedule]
    from .build_product_retention import (
        compiler_product_lease, prune_abandoned_product_temporaries,
    )
    with compiler_product_lease(product_root):
        removed_temporaries = prune_abandoned_product_temporaries(product_root)
        if removed_temporaries and progress is not None:
            progress(
                "compiler-bootstrap: pruned "
                f"{len(removed_temporaries)} abandoned outer-product "
                f"temporary artifact"
                f"{'s' if len(removed_temporaries) != 1 else ''}"
            )
        lower_ast_source_to_ssa(requests,
            source_compilation="parallel" if source_compilation == "auto" else source_compilation,
            partitioned_options=partitioned_options,
        )
        product_manifest = product_root / "product" / "manifest.json"
        product = json.loads(product_manifest.read_text(encoding="utf-8"))
    records = product.get("units", ())
    if records:
        complete = all(record.get("status") == "complete"
                       and record.get("native_status") == "complete"
                       and record.get("native_verification_status") == "verified"
                       for record in records)
        product["status"] = "sealed" if complete else "partial"
    manifest_value = {
        "schema": BOOTSTRAP_SCHEMA,
        "stage": "built" if product.get("status") == "sealed" else "incomplete",
        "expansion_policy": plan["expansion_policy"],
        "strategy": STRATEGY,
        "boundary": boundary,
        "product": product,
        "product_directory": product_root.as_posix(),
    }
    manifest = destination / "manifest.json"
    manifest.write_text(
        json.dumps(manifest_value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    return WholeProgramCompilerProduct(boundary, product, manifest)


__all__ = [
    "BOOTSTRAP_SCHEMA",
    "BOUNDARIES",
    "CompilerBoundary",
    "STRATEGY",
    "WholeProgramCompilerProduct",
    "bootstrap_provenance_core",
    "build_whole_program_compiler",
    "compiler_boundary_receipts",
    "plan_whole_program_compiler",
]
