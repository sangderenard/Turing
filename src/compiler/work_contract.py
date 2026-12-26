"""The work contract: what a compilation is for, stated once, as presets.

The pipeline has accumulated independent switches that all answer the same
question -- "how faithful must this artifact be, and to whom?" -- from
different corners:

* the identity policy (``ir_identities``: exact-only vs the bit-changing set),
* multiply-add contraction (``ssa_llvm_backend``: ``contract`` + host target),
* emission register reuse (the slot-keyed cache: evaporate redundant loads),
* the fusion level (``fusion_levels``: REGIONS vs FUSED honored today),
* the diagnostic channels (``watch``/``history``/``text_sink``: values that
  must stay observable in real storage).

Any one of these chosen alone is a local decision; together they are a
CONTRACT for the work, and the combinations that make sense are few. This
module names them. A preset is a complete, internally consistent answer, so a
caller states intent ("prove", "develop", "deploy", "fast") instead of
recalling which five switches cooperate.

The presets
-----------

``prove``    Conservative equality-proving form. Every value lives in and is
             re-read from its pool slot; no register reuse, no identity that
             changes bits, no contraction; the planner derives a callee copy
             per callsite (``callsite_descriptor_reuse="callsite"``). This is
             the shape you diff two backends over, value by value.
``develop``  The default. In-place pool composition with same-block register
             reuse and the EXACT identity set only -- bit-identical to
             ``prove`` by construction, measured 6x faster on the fluid
             flagship. Diagnostics fully available (stores never evaporate).
``deploy``   ``develop`` plus the inexact identity set (sqrt family). Changes
             bits within documented bounds (the fluid's mass_err <= 1e-15
             gate held); still no contraction, so results are stable across
             hosts. The binary is tuned for this host (-march=native); the
             portable lanes are WASM and WebGL/WebGPU.
``fast``     Everything: inexact identities, multiply-add contraction, host
             target named. Bit-stability across machines is explicitly
             surrendered (fma availability differs by CPU). ~10x measured.

Diagnostics are compatible with every preset TODAY because the register
cache only evaporates loads -- every store still lands in its slot, so
``watch``/``history`` read truthful storage under all four. Any future mode
that evaporates STORES must consult the watch set here first; that is a
contract change, not a flag.

The full surface, audited 2026-08-19
------------------------------------

Beyond the three performance switches, the contract carries or names every
policy axis the pipeline already has a home for. Wired today (a field here
reaches a real consumer):

* ``compiler`` / ``compiler_flags`` — toolchain specification and flag
  passthrough, consumed by both zig cc invocations (LLVM and C shells).
* ``resolver_epsilon`` — precision bound for baked resolver tables
  (``bounded_constants.materialize_pi`` and series terms).
* ``loops`` — the loop-optimization subcontract. It centralizes the low-priority
  unroll threshold and register-block width; semantic recurrence/effect
  preservation remains a mandatory veto above those preferences.
* ``shaders`` — the shader-identity subcontract. The GEMM tiler reads it once
  and defaults to the optimized cooperative GLSL identity; the direct humble
  source lowering remains an explicit proof/profiling choice.
* ``extraction`` — the WHOLE ingestion/native-pursual policy, embedded: an
  ``ExtractionContract`` (or path to one). That object already decides
  python-call allowance (INGEST_PYTHON / PYTHON_HOST_CALL), native pursuit
  (USE_NATIVE), binary decompilation (DECOMPILE_MACHINE) and refusal
  (REJECT) per subject -- which is also where external-linking policy
  lives. ``None`` preserves the historical default: the gate is DISABLED
  (recorded hazard: an absent contract silently permits everything;
  2026-08-17 crash). ``lower_ast_source_to_ssa`` consults this when its own
  ``extraction_contract`` argument is None, so per-call still wins.

Deployment execution policy:

* ``deployment`` — ``"serial"`` retains the source schedule; ``"auto"`` lets
  general C SSA emission discover proven disjoint-store iterations and use
  the existing concorded outliner/native pool. Backend strategy selection
  supplies the worker budget; the caller participates. Explicit authored
  threads retain their separate progress/synchronization contracts.

Other axes declared with a single honored value (asking for anything else refuses,
same doctrine as ``fusion_levels`` -- these become real when their layer
is wired):

* ``destination`` — only ``"native"``; destination-language and shell
  options (``source_language``, ``shell_language``) remain per-call
  parameters until routed through here.
* ``constant_arguments`` — the precise list of entry arguments that MAY be
  baked to constants. Nothing bakes arguments yet, so a non-empty list
  refuses rather than pretending.
* ``symbolic_arguments`` — the precise list that MUST remain symbolic
  (the fluid's runtime-extent loops are the canonical members). Recorded
  and vacuously honored today -- no pass bakes arguments -- and every
  future specializer must treat this list as a veto.

Horizon, named so it has an address when it arrives: syscall routing --
letting a native artifact's OS interactions be described and redirected
through the contract rather than linked ambiently.

Resolution order: an explicit ``set_active_contract`` wins; else the
``TURING_WORK_CONTRACT`` environment variable names a preset; else
``develop``. The two legacy variables ``TURING_POW_INEXACT`` and
``TURING_FMA_CONTRACT`` remain honored as single-field overrides on top of
the resolved preset, so every measurement recorded against them still means
what it meant.
"""
from __future__ import annotations

import dataclasses
import os
from contextvars import ContextVar
from typing import Any

_HONORED_DEPLOYMENT = ("serial", "auto")
_SCOPED_CONTRACT = ContextVar("compiler_work_contract", default=None)


def scoped_work_contract(contract):
    """A source worker's policy; never change another worker's active contract."""
    from contextlib import contextmanager
    @contextmanager
    def scoped():
        token = _SCOPED_CONTRACT.set(contract)
        try:
            yield contract
        finally:
            _SCOPED_CONTRACT.reset(token)
    return scoped()
_HONORED_COMPILER = ("zig-cc",)
_HONORED_DESTINATION = ("native",)
_HONORED_GLSL_GEMM = ("glslblas_gemm", "source_algorithm")
#: ``callsite_descriptor_reuse``: how the planner's callsite tensor
#: specialization derives a callee's return descriptors
#: (``glsl_deployment_strategy._propagate_callsite_tensor_specializations``).
#: ``signature`` -- the first callsite of a fixed-point round with a given
#: (callee, argument descriptors, aggregate descriptors, literal
#: specializations, record ABI) signature derives the callee copy and every
#: later same-signature callsite of that round reads its answer; the copy's
#: own rows are posted once and the reusing callsites' member publications
#: derive from the same callee return cells.  ``callsite`` -- a copy per
#: callsite per round, as every round was derived before.  The choice is a
#: ``compile_policy`` row on the book and every callsite's decision a
#: ``callsite_descriptor_reuse`` row.
_HONORED_CALLSITE_DESCRIPTOR_REUSE = ("signature", "callsite")
# The register width the native CPU lanes (LLVM, C) compute a float32 SCALAR
# in.  ``float32``: a float32 value is computed in float32, as GLSL and every
# float32 lane define it.  ``float64``: the earlier lane convention -- the
# scalar is held and computed in a double register and rounded at its store,
# so a chain of float32 operations rounds once (more accurate, not float32).
_HONORED_FLOAT32_SCALAR_REGISTER = ("float32", "float64")
#: ``transcendentals``: ``None`` leaves the numeric mode's policy
#: (``ssa_call_input_adapters.transcendental_policy``) as it is;
#: ``signal_cores`` makes every float exp/log/trig the repository's own
#: compiled cores under this contract whatever the mode, never the host's
#: math library (``ir_identities.lower_transcendentals_to_signal_cores``).
_HONORED_TRANSCENDENTALS = (None, "signal_cores")


def _validate_depth(name, value):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"{name} must be a non-negative int or None")


@dataclasses.dataclass(frozen=True)
class FunctionExpansionContract:
    """Optional body expansion; source discovery and ABI adaptation stay live."""

    inline_depth: int | None = None
    custom_version_depth: int | None = None

    def __post_init__(self):
        _validate_depth("inline_depth", self.inline_depth)
        _validate_depth("custom_version_depth", self.custom_version_depth)


@dataclasses.dataclass(frozen=True)
class LoopOptimizationContract:
    """Priorities and tunable parameters for loop identities."""

    # Unrolling is a low-priority representation identity.  Semantic
    # preservation closures (carried recurrence, effects, publication) veto it.
    unroll_limit: int = 8
    # Optional expansion nesting, separate from trip count. Zero retains loops.
    unroll_depth: int | None = None
    # Number of adjacent unit-stride outputs held as one recurrence vector.
    register_block_width: int = 4

    def __post_init__(self) -> None:
        _validate_depth("unroll_depth", self.unroll_depth)
        if int(self.unroll_limit) < 1:
            raise ValueError("loop unroll_limit must be positive")
        if int(self.register_block_width) < 1:
            raise ValueError("register_block_width must be positive")


@dataclasses.dataclass(frozen=True)
class ShaderOptimizationContract:
    """Backend-identity choices for shader compilation.

    ``glslblas_gemm`` is the performance default. ``source_algorithm`` is the
    deliberately humble lowering of the same canonical BLAS role and exists
    for proof, profiling, and driver-comparison work.
    """

    blas_gemm: str = "glslblas_gemm"

    def __post_init__(self) -> None:
        if self.blas_gemm not in _HONORED_GLSL_GEMM:
            raise ValueError(
                f"shader blas_gemm={self.blas_gemm!r} is not honored; "
                f"honored: {_HONORED_GLSL_GEMM}"
            )


@dataclasses.dataclass(frozen=True)
class WorkContract:
    """One complete answer to "how faithful, and to whom?"."""

    name: str
    # Emission keeps a same-block register for a slot's known content.
    register_reuse: bool
    # ir_identities may fire the bit-changing reductions (sqrt family).
    inexact_identities: bool
    # Multiply-add contraction: `contract` flags + host target named.
    contract_multiply_add: bool
    # --- wired policy axes (see module docstring) ---
    compiler: str = "zig-cc"
    compiler_flags: tuple[str, ...] = ()
    resolver_epsilon: float = 1.0e-12
    # ExtractionContract instance or path; None = historical no-gate default.
    extraction: Any = None
    # Repository-SSA deployment policy. ``auto`` consumes the module's
    # proved Deploy/Join frames and selects real backend executors; ``serial``
    # preserves the recorded linear schedule.
    deployment: str = "serial"
    destination: str = "native"
    constant_arguments: tuple[str, ...] = ()
    symbolic_arguments: tuple[str, ...] = ()
    # Compile-complementary loop policy.  This is a subcontract so identity
    # parameters have one authority without bloating every work preset.
    functions: FunctionExpansionContract = dataclasses.field(
        default_factory=FunctionExpansionContract,
    )
    loops: LoopOptimizationContract = dataclasses.field(
        default_factory=LoopOptimizationContract,
    )
    # Shader backend identity policy. The optimized identity is the default
    # for every preset; a caller must explicitly request the source algorithm.
    shaders: ShaderOptimizationContract = dataclasses.field(
        default_factory=ShaderOptimizationContract,
    )
    # Planner callsite tensor specialization: derive a callee copy once per
    # (callee, signature) per round (``signature``) or once per callsite
    # (``callsite``).  See ``_HONORED_CALLSITE_DESCRIPTOR_REUSE``.
    callsite_descriptor_reuse: str = "signature"
    # The register width of a float32 scalar on the native CPU lanes (LLVM,
    # C); see ``_HONORED_FLOAT32_SCALAR_REGISTER``.  Spans are float32
    # storage under both.  Owner, 2026-11-27: the double register "is too
    # quirky to be the default" -- float32 is computed as float32 unless a
    # contract asks for the wider register.
    float32_scalar_register: str = "float32"
    # What computes a float exp/log/sin/... in native code; see
    # ``_HONORED_TRANSCENDENTALS``. ``None``: the numeric mode decides.
    transcendentals: str | None = None
    # Who defines the repository tensor kernels in native products:
    # ``repository`` (the authored, compensated kernels) or ``eigen``
    # (Eigen's GEMM linked in; a different numerical contract).  See
    # ``tensor_kernel_lanes``.
    tensor_kernel_lane: str = "repository"
    # Resident-set budget for one compile, in bytes; ``None`` = explicitly
    # unregulated. Ordinary compilation starts fully decoded and fast. Only
    # after crossing this default 10 GiB limit does memory regulation escalate
    # through cold-tail disk, compressed RAM, and a minimum working set.
    # At stage boundaries ``memory_regulation`` reads the process resident
    # set and, above the budget, releases RECOMPUTABLE items in declared order
    # (each a ``memory_release_receipt`` row on the book) until it is under
    # it.  Nothing is killed or refused, and the compile's output does not
    # depend on it: a release only drops what a later read recomputes.
    memory_budget_bytes: int | None = 10 << 30
    # A decoded compiler cache elastically applies this percentage of signed
    # system headroom (available RAM minus the reserve) to the process budget.
    # The allowance is resampled, so low availability can lower the ceiling
    # while the disposable decoded front's compressed backing stays exact.
    memory_elastic_available_percent: int = 75
    memory_system_reserve_bytes: int = 2 << 30
    # Cold-page spill (``identity_spill``): at every stage boundary the
    # identity book writes the pages no later stage reads out to its spill
    # file and drops them from RAM, whether or not the process is over
    # ``memory_budget_bytes`` (over the budget, a boundary spills them as one
    # of its releases anyway).  A read or write of a spilled page reads it
    # back, so the compile's output does not depend on it; each spill and
    # reload is a ``page_spill_receipt`` row derived from the policy cell.
    spill_cold_pages: bool = False
    # Independent of disk spill: cold tables remain compressed IN RAM and
    # ordinary identity-page reads decode only matching tiles. Mutations
    # explicitly promote the target page. Both policies together are refused.
    compress_cold_pages: bool = True
    # Stronger disk compression of the SAME tiles when the declared process
    # budget is exceeded. This is not legacy whole-page spill; reads stay local.
    compressed_tile_disk: bool = True
    # Shared live graph/control/deployment/SSA decoded storage cache. Cold
    # records use the SAME compression/disk codecs as concordance tiles.
    live_tile_rows: int = 64
    live_resident_tiles: int = 4096
    live_bucket_rows: int = 64
    live_decoded_budget_bytes: int = 128 << 20
    # Tile-codec workers. The repository codec (octet_codec) runs Python
    # under the GIL: 16 tiles coded in 0.46 s serially and 0.52 s on four
    # threads, byte-identical. One worker codes on the caller with no pool;
    # more than one uses the bounded worker pool.
    live_compression_workers: int = 1
    # Compile-wide bound on cached dispatch topologies, not a promise about
    # source graphs, SSA, or the process RSS. None preserves eager residency.
    graph_resident_regions: int | None = 8
    # Dependency-only region scheduling. Publication remains coordinator-owned.
    # More than one worker bootstraps the authored native graph foundation
    # through our public source compiler before opening the program's book.
    graph_workers: int = 1
    # The existing dependency/control graph partitioner bounds each flat
    # dispatch. Indivisible semantic groups retain their own veto.
    graph_region_node_limit: int = 256
    # Canonical expanded/planning instruction snapshots share one bounded
    # cache per control lowering. This does NOT bound final SSA bodies or RSS.
    ssa_resident_regions: int | None = 8

    def __post_init__(self) -> None:
        if type(self.compressed_tile_disk) is not bool:
            raise ValueError("compressed_tile_disk must be a bool")
        if type(self.compress_cold_pages) is not bool:
            raise ValueError("compress_cold_pages must be a bool")
        if self.compress_cold_pages and self.spill_cold_pages:
            raise ValueError("choose compressed RAM or disk spill, not both")
        for label, value, optional in (
            ("live_tile_rows", self.live_tile_rows, False),
            ("live_resident_tiles", self.live_resident_tiles, False),
            ("live_bucket_rows", self.live_bucket_rows, False),
            ("live_decoded_budget_bytes", self.live_decoded_budget_bytes, False),
            ("live_compression_workers", self.live_compression_workers, False),
            ("graph_resident_regions", self.graph_resident_regions, True),
            ("graph_workers", self.graph_workers, False),
            ("graph_region_node_limit", self.graph_region_node_limit, False),
            ("ssa_resident_regions", self.ssa_resident_regions, True),
        ):
            if not (optional and value is None) and not (
                isinstance(value, int) and not isinstance(value, bool) and value > 0
            ):
                raise ValueError(f"{label} must be a positive int" + (" or None" if optional else ""))
        if not isinstance(self.spill_cold_pages, bool):
            raise ValueError(
                f"spill_cold_pages must be a bool, got {self.spill_cold_pages!r}"
            )
        if self.memory_budget_bytes is not None and not (
            isinstance(self.memory_budget_bytes, int)
            and not isinstance(self.memory_budget_bytes, bool)
            and self.memory_budget_bytes > 0
        ):
            raise ValueError(
                "memory_budget_bytes must be a positive int or None, got "
                f"{self.memory_budget_bytes!r}"
            )
        if not (
            isinstance(self.memory_elastic_available_percent, int)
            and not isinstance(self.memory_elastic_available_percent, bool)
            and 0 <= self.memory_elastic_available_percent <= 100
        ):
            raise ValueError(
                "memory_elastic_available_percent must be an int from 0 to "
                f"100, got {self.memory_elastic_available_percent!r}"
            )
        if not (
            isinstance(self.memory_system_reserve_bytes, int)
            and not isinstance(self.memory_system_reserve_bytes, bool)
            and self.memory_system_reserve_bytes >= 0
        ):
            raise ValueError(
                "memory_system_reserve_bytes must be a non-negative int, "
                f"got {self.memory_system_reserve_bytes!r}"
            )
        from .tensor_kernel_lanes import HONORED_LANES as _HONORED_LANES
        if self.tensor_kernel_lane not in _HONORED_LANES:
            raise ValueError(
                f"tensor_kernel_lane={self.tensor_kernel_lane!r} is not "
                f"honored; honored: {_HONORED_LANES}"
            )
        if self.float32_scalar_register not in _HONORED_FLOAT32_SCALAR_REGISTER:
            raise ValueError(
                f"float32_scalar_register={self.float32_scalar_register!r} is "
                f"not honored; honored: {_HONORED_FLOAT32_SCALAR_REGISTER}"
            )
        if self.transcendentals not in _HONORED_TRANSCENDENTALS:
            raise ValueError(
                f"transcendentals={self.transcendentals!r} is not honored; "
                f"honored: {_HONORED_TRANSCENDENTALS}"
            )
        if self.callsite_descriptor_reuse not in _HONORED_CALLSITE_DESCRIPTOR_REUSE:
            raise ValueError(
                f"callsite_descriptor_reuse={self.callsite_descriptor_reuse!r} "
                f"is not honored; honored: {_HONORED_CALLSITE_DESCRIPTOR_REUSE}"
            )
        # Refuse, never fall back (fusion_levels doctrine): a contract
        # naming behavior no layer honors must fail at construction, not
        # quietly compile something else.
        if self.deployment not in _HONORED_DEPLOYMENT:
            raise ValueError(
                f"deployment={self.deployment!r} is not honored; "
                f"honored: {_HONORED_DEPLOYMENT}"
            )
        if self.compiler not in _HONORED_COMPILER:
            raise ValueError(
                f"compiler={self.compiler!r} is not honored yet; "
                f"honored: {_HONORED_COMPILER}"
            )
        if self.destination not in _HONORED_DESTINATION:
            raise ValueError(
                f"destination={self.destination!r} is not honored yet; "
                f"honored: {_HONORED_DESTINATION}"
            )
        if self.constant_arguments:
            raise ValueError(
                "constant_arguments is declared but nothing bakes arguments "
                "yet; an accepted list would be a silent lie"
            )
        if not float(self.resolver_epsilon) > 0.0:
            raise ValueError("resolver_epsilon must be positive")

    def describe(self) -> str:
        held = [
            f"register_reuse={'on' if self.register_reuse else 'off'}",
            f"identities={'inexact' if self.inexact_identities else 'exact-only'}",
            f"fma={'contract' if self.contract_multiply_add else 'none'}",
            f"unroll<={self.loops.unroll_limit}",
            f"expansion={expansion_policy(self)}",
            f"register-block={self.loops.register_block_width}",
            f"glsl-gemm={self.shaders.blas_gemm}",
            f"deployment={self.deployment}",
            f"callsite-descriptor-reuse={self.callsite_descriptor_reuse}",
            f"float32-scalar-register={self.float32_scalar_register}",
            f"transcendentals={self.transcendentals or 'numeric-mode'}",
            f"graph-resident-regions={self.graph_resident_regions}",
            f"graph-workers={self.graph_workers}",
        ]
        return f"{self.name}: " + ", ".join(held)


EXPANSION_ENV = {
    "unroll_depth": "TURING_UNROLL_DEPTH",
    "inline_depth": "TURING_INLINE_DEPTH",
    "custom_version_depth": "TURING_CUSTOM_VERSION_DEPTH",
}


def expansion_policy(contract=None):
    contract = active_contract() if contract is None else contract
    return {"unroll_depth": contract.loops.unroll_depth,
            "inline_depth": contract.functions.inline_depth,
            "custom_version_depth": contract.functions.custom_version_depth}


def with_expansion_policy(contract, policy):
    unknown = set(policy) - set(EXPANSION_ENV)
    if unknown:
        raise ValueError(f"unknown expansion policy: {sorted(unknown)}")
    effective = {**expansion_policy(contract), **policy}
    return dataclasses.replace(contract,
        loops=dataclasses.replace(contract.loops, unroll_depth=effective["unroll_depth"]),
        functions=FunctionExpansionContract(effective["inline_depth"],
                                            effective["custom_version_depth"]))


PRESETS: dict[str, WorkContract] = {
    "prove": WorkContract(
        "prove", register_reuse=False, inexact_identities=False,
        contract_multiply_add=False,
        # The planner derives every callsite's callee copy itself: the form
        # whose rows and answers every other preset's reuse is diffed against.
        callsite_descriptor_reuse="callsite",
    ),
    "develop": WorkContract(
        "develop", register_reuse=True, inexact_identities=False,
        contract_multiply_add=False,
        # Native products target this host under the ordinary exact preset
        # too. CPU tuning is not permission for fast-math or inexact laws.
        compiler_flags=("-march=native",),
    ),
    "deploy": WorkContract(
        "deploy", register_reuse=True, inexact_identities=True,
        contract_multiply_add=False,
        # -O3 raises the optimizer's effort without changing semantics.
        # Native code is tuned for THIS host (user, 2026-10-02: "let native be
        # fully optimized"; portability comes from the WASM and WebGL/WebGPU
        # lanes, not from a portable native target). `zig cc` already targets
        # the host CPU when no target is named (verified: AVX-512, AVX2 and
        # FMA enabled with no flag on Zen 4); -march=native states it so the
        # intent is written, not implied by a toolchain default. Contraction
        # stays off here, so tuning does not change results.
        compiler_flags=("-O3", "-march=native"),
        deployment="auto",
        # Owner, 2026-12-09: deploy uses our own compiled exp (and every
        # other float transcendental with a signal core), on every lane --
        # not the host's libm or the page's Math.exp. Faithful 1-limb cores,
        # as the inexact identities license (fortran_c_shell's lowering).
        transcendentals="signal_cores",
    ),
    "eigen": WorkContract(
        "eigen", register_reuse=True, inexact_identities=False,
        contract_multiply_add=False,
        # The deploy preset's toolchain answer with the tensor kernels
        # defined by Eigen instead of the authored compensated kernels.
        compiler_flags=("-O3", "-march=native"),
        tensor_kernel_lane="eigen",
    ),
    "fast": WorkContract(
        "fast", register_reuse=True, inexact_identities=True,
        contract_multiply_add=True,
        # -ffast-math is the toolchain spelling of what this preset
        # already licenses (inexact identities + FMA contraction);
        # -march=native arrives via the contraction switch itself in
        # compile_artifact, so it is not restated here.
        compiler_flags=("-O3", "-ffast-math"),
        deployment="auto",
    ),
}

_active: WorkContract | None = None


def set_active_contract(contract: WorkContract | str | None) -> None:
    """Pin the contract for this process; ``None`` returns to resolution."""

    global _active
    if isinstance(contract, str):
        contract = _named(contract)
    _active = contract


def _named(name: str) -> WorkContract:
    preset = PRESETS.get(str(name).strip().lower())
    if preset is None:
        # Refuse, never fall back: a caller who asked for a contract and
        # silently got another is the failure shape this module exists to
        # prevent (same doctrine as fusion_levels).
        raise ValueError(
            f"unknown work contract {name!r}; presets: {sorted(PRESETS)}"
        )
    return preset


def _flag(variable: str) -> bool | None:
    raw = os.environ.get(variable)
    if raw is None or raw == "":
        return None
    return raw not in ("0",)


def active_contract() -> WorkContract:
    """The contract in force: pinned, else named by environment, else develop.

    Legacy single-field overrides (``TURING_POW_INEXACT``,
    ``TURING_FMA_CONTRACT``) apply on top, so a measurement script that sets
    only one of them gets exactly the historical meaning.
    """

    contract = _SCOPED_CONTRACT.get() or _active
    if contract is None:
        named = os.environ.get("TURING_WORK_CONTRACT")
        contract = _named(named) if named else PRESETS["develop"]

    # The budget is a regulation of THIS process, not a fidelity choice: it
    # does not rename the contract (the name keys caches of its products).
    budget = os.environ.get("TURING_MEMORY_BUDGET_BYTES")
    if budget:
        contract = dataclasses.replace(
            contract, memory_budget_bytes=int(budget),
        )
    elastic = os.environ.get("TURING_MEMORY_ELASTIC_AVAILABLE_PERCENT")
    if elastic:
        contract = dataclasses.replace(
            contract, memory_elastic_available_percent=int(elastic),
        )
    system_reserve = os.environ.get("TURING_MEMORY_SYSTEM_RESERVE_BYTES")
    if system_reserve:
        contract = dataclasses.replace(
            contract, memory_system_reserve_bytes=int(system_reserve),
        )
    # Likewise the spill policy: a regulation of this process, not a fidelity
    # choice, so it does not rename the contract.
    spill = _flag("TURING_SPILL_COLD_PAGES")
    compressed = _flag("TURING_COMPRESS_COLD_PAGES")
    if spill is not None or compressed is not None:
        contract = dataclasses.replace(
            contract,
            spill_cold_pages=contract.spill_cold_pages if spill is None else spill,
            compress_cold_pages=(contract.compress_cold_pages
                                 if compressed is None else compressed),
        )

    for variable, field in (
        ("TURING_LIVE_TILE_ROWS", "live_tile_rows"),
        ("TURING_LIVE_RESIDENT_TILES", "live_resident_tiles"),
        ("TURING_LIVE_BUCKET_ROWS", "live_bucket_rows"),
        ("TURING_LIVE_DECODED_BUDGET_BYTES", "live_decoded_budget_bytes"),
        ("TURING_LIVE_COMPRESSION_WORKERS", "live_compression_workers"),
        ("TURING_GRAPH_RESIDENT_REGIONS", "graph_resident_regions"),
        ("TURING_GRAPH_WORKERS", "graph_workers"),
        ("TURING_GRAPH_REGION_NODE_LIMIT", "graph_region_node_limit"),
        ("TURING_SSA_RESIDENT_REGIONS", "ssa_resident_regions"),
    ):
        raw = os.environ.get(variable)
        if raw:
            contract = dataclasses.replace(contract, **{field: int(raw)})

    depths = {name: int(os.environ[variable]) for name, variable in EXPANSION_ENV.items()
              if os.environ.get(variable)}
    if depths:
        contract = with_expansion_policy(contract, depths)

    # A fidelity choice (it changes float32 results), so it renames the
    # contract as the legacy single-field overrides below do.
    register = os.environ.get("TURING_FLOAT32_SCALAR_REGISTER")
    if register and register != contract.float32_scalar_register:
        contract = dataclasses.replace(
            contract,
            name=f"{contract.name}+float32-scalar-{register}",
            float32_scalar_register=register,
        )

    inexact = _flag("TURING_POW_INEXACT")
    fma = _flag("TURING_FMA_CONTRACT")
    if inexact is None and fma is None:
        return contract
    return dataclasses.replace(
        contract,
        name=f"{contract.name}+overrides",
        inexact_identities=(
            contract.inexact_identities if inexact is None else inexact
        ),
        contract_multiply_add=(
            contract.contract_multiply_add if fma is None else fma
        ),
    )
