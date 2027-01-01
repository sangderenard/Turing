"""Exhaustive, declarative policy for program-source extraction boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from fnmatch import fnmatchcase
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import sysconfig
import threading
from typing import Any, Iterable, Mapping
import types
from importlib.machinery import BuiltinImporter, FrozenImporter
import yaml


class ExtractionAction(str, Enum):
    INGEST_PYTHON = "ingest_python"
    INTRINSIC = "intrinsic"
    PYTHON_HOST_CALL = "python_host_call"
    USE_NATIVE = "use_native"
    DECOMPILE_MACHINE = "decompile_machine"
    REJECT = "reject"


EXTRACTION_CLASSES = (
    "authored_python",
    "repository_python",
    "third_party_python",
    "stdlib_python",
    "builtin",
    "native_extension",
    "dynamic_library",
    "unknown",
)


@dataclass(frozen=True, slots=True)
class ExecutionContract:
    """Whole-program execution semantics surrounding extraction choices."""

    host_runtime: str
    dependency_search: str
    native_lowering: str
    dispatch_unit: str
    unlowered_behavior: str
    require_full_native: bool
    backward_source: str
    python_callbacks: str
    numeric_semantics: str
    scalar_promotion: str
    #: ``Class.field`` stored callables the contract names as Python host
    #: callbacks.  Only a named field is ever lowered as one, and only under
    #: ``host_runtime: python`` with ``python_callbacks: contract_only``.
    python_callback_whitelist: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, raw: Any) -> "ExecutionContract":
        if not isinstance(raw, Mapping):
            raise ExtractionContractError("execution must be a mapping")
        required = {
            "host_runtime", "dependency_search", "native_lowering",
            "dispatch_unit", "unlowered_behavior", "require_full_native",
            "backward_source", "python_callbacks",
            "numeric_semantics", "scalar_promotion",
        }
        missing = sorted(required - set(raw))
        extra = sorted(set(raw) - required - {"python_callback_whitelist"})
        if missing or extra:
            raise ExtractionContractError(
                "execution must define exactly the execution-mode fields; "
                f"missing={missing}, extra={extra}"
            )
        choices = {
            "host_runtime": {"python", "native"},
            "dependency_search": {"reachable", "none"},
            "native_lowering": {"opportunistic", "required"},
            "dispatch_unit": {"isolated_numeric_subgraph", "whole_program"},
            "unlowered_behavior": {"execute_in_python", "reject"},
            "backward_source": {"process_graph", "authored_python"},
            "python_callbacks": {"contract_only", "reject"},
            "numeric_semantics": {"abstract_tensor", "python_scalar"},
            "scalar_promotion": {"all_numeric", "tensor_context_only", "none"},
        }
        values = {name: str(raw[name]) for name in choices}
        for name, allowed in choices.items():
            if values[name] not in allowed:
                raise ExtractionContractError(
                    f"execution.{name} must be one of {sorted(allowed)}"
                )
        require_full_native = raw["require_full_native"]
        if not isinstance(require_full_native, bool):
            raise ExtractionContractError(
                "execution.require_full_native must be boolean"
            )
        if (
            values["native_lowering"] == "opportunistic"
            and require_full_native
        ):
            raise ExtractionContractError(
                "opportunistic native lowering cannot require full native coverage"
            )
        if (
            values["unlowered_behavior"] == "execute_in_python"
            and values["host_runtime"] != "python"
        ):
            raise ExtractionContractError(
                "execute_in_python fallback requires host_runtime: python"
            )
        whitelist = raw.get("python_callback_whitelist") or ()
        if isinstance(whitelist, str) or not all(
            isinstance(item, str) and item.count(".") >= 1 and all(
                part.isidentifier() for part in item.split(".")
            )
            for item in whitelist
        ):
            raise ExtractionContractError(
                "execution.python_callback_whitelist must list Class.field names"
            )
        whitelist = tuple(dict.fromkeys(whitelist))
        if whitelist and (
            values["python_callbacks"] != "contract_only"
            or values["host_runtime"] != "python"
            or require_full_native
        ):
            raise ExtractionContractError(
                "execution.python_callback_whitelist names Python host "
                "callbacks, which only host_runtime: python with "
                "python_callbacks: contract_only and require_full_native: "
                "false can run"
            )
        return cls(
            **values,
            require_full_native=require_full_native,
            python_callback_whitelist=whitelist,
        )

    def receipt(self) -> dict[str, Any]:
        return {
            "host_runtime": self.host_runtime,
            "dependency_search": self.dependency_search,
            "native_lowering": self.native_lowering,
            "dispatch_unit": self.dispatch_unit,
            "unlowered_behavior": self.unlowered_behavior,
            "require_full_native": self.require_full_native,
            "backward_source": self.backward_source,
            "python_callbacks": self.python_callbacks,
            "python_callback_whitelist": list(self.python_callback_whitelist),
            "numeric_semantics": self.numeric_semantics,
            "scalar_promotion": self.scalar_promotion,
        }


def llvm_piece_of(value: Any) -> Any | None:
    """The LLVM piece a callable declares itself to be, or None.

    A piece is recognised by what it DECLARES: an ``artifact`` that is an
    ``LLVMFunctionArtifact`` together with the ``argument_ids`` and
    ``output_ids`` that bind a positional call to that artifact's buffers.
    An installed authored fallback retains that exact declaration through
    ``__turing_deployed_callable__``. Nothing is inferred from names, runtime
    verification flags, or ``__wrapped__`` (which points at Python source).
    """

    artifact = getattr(value, "artifact", None)
    if artifact is None:
        # deployed_with_authored_fallback(authored, piece) retains the piece
        # by identity, but the installed function has no artifact of its own.
        # Previously decide() classified that wrapper as Python and source
        # pursuit called inspect.getsource on the fallback instead of linking
        # the already accepted callee. Follow ONLY the installer's existing
        # deployed edge, then apply the ordinary declared-ABI checks below.
        deployed = getattr(value, "__turing_deployed_callable__", None)
        if deployed is None:
            return None
        seen = {id(value)}
        while artifact is None:
            if id(deployed) in seen:
                return None
            value = deployed
            seen.add(id(value))
            artifact = getattr(value, "artifact", None)
            if artifact is None:
                deployed = getattr(value, "__turing_deployed_callable__", None)
                if deployed is None:
                    return None
    from .external_functions import ExternalSlotABI
    from .ssa_llvm_backend import LLVMFunctionArtifact

    # A declared external (``external_functions.ExternalFunction``) is the
    # same piece-shaped leaf with a slot ABI in place of a compiled artifact.
    if not isinstance(artifact, (LLVMFunctionArtifact, ExternalSlotABI)):
        return None
    if not hasattr(value, "argument_ids") or not hasattr(value, "output_ids"):
        return None
    if not hasattr(value, "output_names") or not hasattr(value, "argument_names"):
        return None
    return value


@dataclass(frozen=True, slots=True)
class ExtractionSubject:
    module: str
    qualname: str
    kind: str
    occurrence: str
    origin: str
    classification: str
    source_available: bool

    @property
    def identity(self) -> str:
        return f"{self.module}.{self.qualname}".strip(".")


@dataclass(frozen=True, slots=True)
class ExtractionDecision:
    subject: ExtractionSubject
    action: ExtractionAction
    rule_id: str
    parameters: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ingest_parent(self) -> bool:
        return self.action in {
            ExtractionAction.INGEST_PYTHON,
            ExtractionAction.DECOMPILE_MACHINE,
        } or (
            self.action is ExtractionAction.INTRINSIC
            and self.subject.source_available
            and bool(self.parameters.get("ingest_fallback_source", False))
        )

    def receipt(self) -> dict[str, Any]:
        return {
            "identity": self.subject.identity,
            "module": self.subject.module,
            "qualname": self.subject.qualname,
            "kind": self.subject.kind,
            "occurrence": self.subject.occurrence,
            "origin": self.subject.origin,
            "classification": self.subject.classification,
            "source_available": self.subject.source_available,
            "action": self.action.value,
            "rule_id": self.rule_id,
            "parameters": dict(self.parameters),
        }


class ExtractionContractError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ProgramABIField:
    """Physical field promised by the source-program boundary."""

    storage: str
    dtype: str | None = None
    rank: int = 0
    mutable: bool = False
    default: Any = None
    has_default: bool = False
    #: Concrete extents, when the boundary can state them.
    #:
    #: ``rank`` says how many axes a span has; ``shape`` says how long they
    #: are. The distinction is load-bearing rather than cosmetic: the
    #: scalar-versus-tensor decision (``hierarchical_plan`` -- an operation is
    #: spelled with its SCALAR opcode when the result and every operand have
    #: an EMPTY shape) reads extents, not rank. A parameter that never states
    #: its extents is therefore indistinguishable from a rank-0 scalar and its
    #: arithmetic is compiled as scalar arithmetic, which is the wrong program
    #: for a tensor and reports no shortfall while being so.
    shape: tuple[int, ...] | None = None
    # Exact schema named by ``storage: record``.  A nested record is a
    # structural correlation, not an opaque Python reference: its leaf fields
    # remain the physical values that cross the native boundary.
    record: str | None = None
    # Interpretation of a keyed field's int64 key column.  Words use the
    # repository string-token path; deterministic graph/value identities are
    # already integers and must pass through without hashing or renumbering.
    key_encoding: str | None = None
    # Optional schema of each keyed value row.  The keyed value column then
    # carries row handles into this record table rather than opaque objects.
    value_record: str | None = None
    # Ordered, exact vocabulary for a scalar that carries one token from a
    # token chain.  The native value is its one-based position (zero is
    # reserved for absence), so it is compact, deterministic, reversible from
    # the receipt, and has no hash/collision path.
    token_vocabulary: tuple[str, ...] | None = None
    # A deterministic-identity keyed record can use its key as the selected
    # row identity, eliminating a redundant value/slot column.
    value_identity: str | None = None
    # Ordered physical columns for a variable-length row table.  When nested
    # under a keyed value record, the deterministic row identity selects a
    # slice from each flattened column arena.
    table_columns: tuple[Mapping[str, Any], ...] | None = None
    # Exact record schema carried by every row of ``storage: table``.  This is
    # the columnar counterpart of ``value_record`` on keyed storage: the row
    # object is a correlation over the record's flattened physical columns,
    # never an opaque Python object or a second allocation.
    row_record: str | None = None
    # Optional values cross a native boundary as an explicit Boolean presence
    # cell plus the ordinary typed payload cell.  The payload is never used to
    # infer absence, so zero, NaN, and every finite value remain valid data.
    optional: bool = False
    # The value's number type, beside its rank and shape.  ``precision`` is
    # the limb count (1: one ordinary element); ``complex`` and ``rational``
    # are the algebra layers; ``scale`` is the power-of-two exponent carried
    # with the value (0: none); ``encoding`` names a non-binary element
    # encoding (None: ordinary binary).
    encoding: str | None = None
    scale: int = 0
    precision: int = 1
    complex: bool = False
    rational: bool = False
    # The field is a program CONTROL: a shell fills it before each round from
    # the named semantic action (``primary-action``, ``move-forward``,
    # ``pointer-cell-row`` -- the viewport control-binding vocabulary) or
    # shell resource (``pointer.x`` -- the shell IO vocabulary).  This is the
    # one place a program says how a shell fills a value; the host contracts
    # (``NativeSystem.layout``, ``core_contract``) publish it per slot.  See
    # docs/COMMON_CONTROL_RECORD_2026-11-05.md.
    control: str | None = None
    # The field is a CONSTANT of this compiled program: its ``default`` is
    # its value, fixed when the program compiles.  A configuration (the dt
    # system's ``rollback``) is defined on the contract member, and every
    # read of the field is that literal.  Explicit, because a source-derived
    # schema's ``default`` is only a constructor default and stays runtime.
    constant: bool = False
    # The span's runtime length as its record's constructor allocates it:
    # ``(parameter, multiplier)`` for ``zeros((parameter * multiplier,))``.
    # Derived, never authored: a record declaring ``template`` submits its
    # constructor to reduction, and every field the constructor sizes from
    # one parameter receives it here.  Fields of one record value naming the
    # same extent share one runtime geometry.
    extent: tuple[str, int] | None = None

    @classmethod
    def from_mapping(cls, location: str, raw: Any) -> "ProgramABIField":
        if not isinstance(raw, Mapping):
            raise ExtractionContractError(f"{location} must be a mapping")
        allowed = {
            "storage", "dtype", "rank", "mutable", "default", "shape",
            "record",
            "key_encoding",
            "value_record",
            "token_vocabulary",
            "value_identity",
            "columns",
            "row_record",
            "optional",
            "encoding",
            "scale",
            "precision",
            "complex",
            "rational",
            "control",
            "constant",
            "extent",
        }
        extra = sorted(set(raw) - allowed)
        if raw.get("constant") and "default" not in raw:
            raise ExtractionContractError(
                f"{location}.constant requires a default: the value it is fixed to"
            )
        if raw.get("constant") and raw.get("mutable"):
            raise ExtractionContractError(
                f"{location} cannot be both constant and mutable"
            )
        if extra:
            raise ExtractionContractError(
                f"{location} has unknown fields {extra}"
            )
        storage = str(raw.get("storage") or "")
        if storage not in {
            "scalar", "span", "record", "reference", "keyed", "table",
        }:
            raise ExtractionContractError(
                f"{location}.storage must be scalar, span, record, reference, "
                "keyed, or table"
            )
        dtype = raw.get("dtype")
        if storage in {"scalar", "span", "keyed"} and not dtype:
            raise ExtractionContractError(
                f"{location}.dtype is required for {storage} storage"
            )
        if dtype is not None:
            from src.transmogrifier.dtype_layout import resolve as resolve_dtype

            layout = resolve_dtype(dtype)
            if layout is not None and str(dtype) != "opaque_ref":
                # c621's u64 contract is the catalogue's uint64 type. Publish
                # that identity here, before tensor laws call NumPy dtype
                # promotion; carrying the alias as a second type key made
                # the static-span remainder fail while uint64 worked.
                # opaque_ref retains its existing semantic handle spelling.
                dtype = layout.name
            # Program c621: a uint64 span remainder kept uint64 in SSA, but
            # C allocated double and LLVM emitted frem double. All native
            # lanes now consume the declared unsigned layout; Fortran's
            # actual compiler capability is checked at compilation. Keep a
            # future unsigned layout without a native kind refused rather
            # than silently replacing it with a floating default.
            if layout is not None and layout.kind == "uint" and layout.fortran_kind is None:
                raise ExtractionContractError(
                    f"{location}.dtype {dtype!r} has no exact native "
                    "C/LLVM/Fortran unsigned lane"
                )
        if storage == "reference" and dtype is None:
            # ``reference`` has one repository-level physical type.  Publish
            # it in the normalized contract so source-derived record fields
            # and ProgramABI-materialized fields cannot spell the same slot
            # as ``opaque_ref`` and ``None`` respectively.
            dtype = "opaque_ref"
        nested_record = raw.get("record")
        if storage == "record":
            if not nested_record:
                raise ExtractionContractError(
                    f"{location}.record is required for record storage"
                )
        elif nested_record is not None:
            raise ExtractionContractError(
                f"{location}.record is only valid for record storage"
            )
        key_encoding = raw.get("key_encoding")
        value_record = raw.get("value_record")
        value_identity = raw.get("value_identity")
        if storage == "keyed":
            key_encoding = str(key_encoding or "string_token")
            if key_encoding not in {"string_token", "integer_identity"}:
                raise ExtractionContractError(
                    f"{location}.key_encoding must be string_token or "
                    "integer_identity"
                )
            if value_record is not None:
                value_record = str(value_record)
            if value_identity is not None:
                value_identity = str(value_identity)
                if value_identity != "key":
                    raise ExtractionContractError(
                        f"{location}.value_identity must be key"
                    )
                if key_encoding != "integer_identity" or value_record is None:
                    raise ExtractionContractError(
                        f"{location}.value_identity key requires an "
                        "integer_identity keyed value_record"
                    )
        elif key_encoding is not None:
            raise ExtractionContractError(
                f"{location}.key_encoding is only valid for keyed storage"
            )
        elif value_record is not None:
            raise ExtractionContractError(
                f"{location}.value_record is only valid for keyed storage"
            )
        elif value_identity is not None:
            raise ExtractionContractError(
                f"{location}.value_identity is only valid for keyed storage"
            )
        raw_vocabulary = raw.get("token_vocabulary")
        token_vocabulary = None
        if raw_vocabulary is not None:
            if storage != "scalar" or str(dtype) != "int64":
                raise ExtractionContractError(
                    f"{location}.token_vocabulary requires scalar int64 "
                    "storage"
                )
            if not isinstance(raw_vocabulary, (list, tuple)) or not all(
                isinstance(token, str) and token
                for token in raw_vocabulary
            ):
                raise ExtractionContractError(
                    f"{location}.token_vocabulary must be non-empty strings"
                )
            token_vocabulary = tuple(map(str, raw_vocabulary))
            if len(token_vocabulary) != len(set(token_vocabulary)):
                raise ExtractionContractError(
                    f"{location}.token_vocabulary contains duplicate tokens"
                )
        raw_columns = raw.get("columns")
        row_record = raw.get("row_record")
        table_columns = None
        if storage == "table":
            if row_record is not None:
                row_record = str(row_record)
                if not row_record:
                    raise ExtractionContractError(
                        f"{location}.row_record must name a record"
                    )
            if row_record is None and (
                not isinstance(raw_columns, (list, tuple)) or not raw_columns
            ):
                raise ExtractionContractError(
                    f"{location} requires row_record or a non-empty columns "
                    "list for table storage"
                )
            columns = []
            for position, raw_column in enumerate(raw_columns or ()):
                column_location = f"{location}.columns[{position}]"
                if not isinstance(raw_column, Mapping):
                    raise ExtractionContractError(
                        f"{column_location} must be a mapping"
                    )
                extra_column = sorted(
                    set(raw_column) - {
                        "name", "dtype", "token_vocabulary", "shape", "rank",
                    }
                )
                if extra_column:
                    raise ExtractionContractError(
                        f"{column_location} has unknown fields {extra_column}"
                    )
                name = raw_column.get("name")
                column_dtype = raw_column.get("dtype")
                if not isinstance(name, str) or not name or not column_dtype:
                    raise ExtractionContractError(
                        f"{column_location} requires name and dtype"
                    )
                from src.transmogrifier.dtype_layout import resolve as resolve_dtype
                column_layout = resolve_dtype(column_dtype)
                if column_layout is not None and str(column_dtype) != "opaque_ref":
                    column_dtype = column_layout.name
                column_vocabulary = raw_column.get("token_vocabulary")
                if column_vocabulary is not None and (
                    not isinstance(column_vocabulary, (list, tuple))
                    or not all(
                        isinstance(token, str) and token
                        for token in column_vocabulary
                    )
                ):
                    raise ExtractionContractError(
                        f"{column_location}.token_vocabulary must contain "
                        "non-empty strings"
                    )
                column_shape = raw_column.get("shape")
                if column_shape is not None and (
                    not isinstance(column_shape, (list, tuple))
                    or not all(
                        isinstance(extent, int)
                        and not isinstance(extent, bool)
                        and extent >= 0
                        for extent in column_shape
                    )
                ):
                    raise ExtractionContractError(
                        f"{column_location}.shape must contain non-negative "
                        "integer extents"
                    )
                column_rank = raw_column.get(
                    "rank", len(column_shape or ())
                )
                if (
                    not isinstance(column_rank, int)
                    or isinstance(column_rank, bool)
                    or column_rank < 0
                    or (
                        column_shape is not None
                        and column_rank != len(column_shape)
                    )
                ):
                    raise ExtractionContractError(
                        f"{column_location}.rank disagrees with its shape"
                    )
                columns.append({
                    "name": name,
                    "dtype": str(column_dtype),
                    "rank": int(column_rank),
                    **({} if column_shape is None else {
                        "shape": tuple(map(int, column_shape)),
                    }),
                    **({} if column_vocabulary is None else {
                        "token_vocabulary": tuple(map(str, column_vocabulary)),
                    }),
                })
            names = tuple(column["name"] for column in columns)
            if len(names) != len(set(names)):
                raise ExtractionContractError(
                    f"{location}.columns contains duplicate names"
                )
            table_columns = tuple(columns) or None
        elif raw_columns is not None:
            raise ExtractionContractError(
                f"{location}.columns is only valid for table storage"
            )
        elif row_record is not None:
            raise ExtractionContractError(
                f"{location}.row_record is only valid for table storage"
            )
        rank = raw.get("rank", 0)
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
            raise ExtractionContractError(
                f"{location}.rank must be a non-negative integer"
            )
        if storage == "scalar" and rank != 0:
            raise ExtractionContractError(
                f"{location}.rank must be zero for scalar storage"
            )
        if storage == "span" and rank == 0:
            raise ExtractionContractError(
                f"{location}.rank must be positive for span storage"
            )
        if storage == "table" and rank not in {0, 1}:
            raise ExtractionContractError(
                f"{location}.rank must be zero or one for table storage"
            )
        # A keyed field lowers to parallel int64-key/value vectors plus a
        # length. Word keys use universal string tokens; deterministic integer
        # identities (such as canonical SSA node ids) pass through unchanged.
        # Its rank is the vector's, which is always one -- the mapping is flat.
        if storage == "keyed" and rank not in {0, 1}:
            raise ExtractionContractError(
                f"{location}.rank must be zero or one for keyed storage"
            )
        mutable = raw.get("mutable", False)
        if not isinstance(mutable, bool):
            raise ExtractionContractError(
                f"{location}.mutable must be boolean"
            )
        optional = raw.get("optional", False)
        if not isinstance(optional, bool):
            raise ExtractionContractError(
                f"{location}.optional must be boolean"
            )
        if optional and storage not in {"scalar", "reference", "record"}:
            raise ExtractionContractError(
                f"{location}.optional requires scalar, reference, or record storage"
            )
        number_type = {
            key: raw[key]
            for key in ("encoding", "scale", "precision", "complex", "rational")
            if key in raw
        }
        if number_type and storage not in {"scalar", "span"}:
            raise ExtractionContractError(
                f"{location} declares a number type {sorted(number_type)} "
                "but only scalar or span storage holds numbers"
            )
        encoding = raw.get("encoding")
        if encoding is not None and (not isinstance(encoding, str) or not encoding):
            raise ExtractionContractError(
                f"{location}.encoding must be a non-empty string"
            )
        scale = raw.get("scale", 0)
        if not isinstance(scale, int) or isinstance(scale, bool):
            raise ExtractionContractError(f"{location}.scale must be an integer")
        precision = raw.get("precision", 1)
        if (
            not isinstance(precision, int) or isinstance(precision, bool)
            or precision < 1
        ):
            raise ExtractionContractError(
                f"{location}.precision must be a positive integer"
            )
        for layer in ("complex", "rational"):
            if not isinstance(raw.get(layer, False), bool):
                raise ExtractionContractError(
                    f"{location}.{layer} must be boolean"
                )
        control = raw.get("control")
        if control is not None:
            if not isinstance(control, str) or not control:
                raise ExtractionContractError(
                    f"{location}.control must name a semantic action or shell resource"
                )
            if storage not in {"scalar", "span"}:
                raise ExtractionContractError(
                    f"{location}.control requires scalar or span storage: a "
                    "shell writes numbers into a control slot"
                )
        raw_shape = raw.get("shape")
        shape: tuple[int, ...] | None = None
        if raw_shape is not None:
            if not isinstance(raw_shape, (list, tuple)):
                raise ExtractionContractError(
                    f"{location}.shape must be a list of extents"
                )
            extents = []
            for position, extent in enumerate(raw_shape):
                if not isinstance(extent, int) or isinstance(extent, bool):
                    raise ExtractionContractError(
                        f"{location}.shape[{position}] must be an integer"
                    )
                # A zero extent is a deterministic shape (an empty span
                # whose rank and other extents are known); only a negative
                # extent is malformed.  Refusing empty spans made every
                # parameter of a profile with no structural edges shapeless
                # in every callee, instead of folding the authored
                # ``if edge_nodes.shape[0] == 0`` arm.
                if extent < 0:
                    raise ExtractionContractError(
                        f"{location}.shape[{position}] must not be negative"
                    )
                extents.append(int(extent))
            shape = tuple(extents)
            # rank and shape are two statements about the same axes; letting
            # them disagree would leave the boundary describing two different
            # values, so the disagreement is the diagnostic.
            if len(shape) != rank:
                raise ExtractionContractError(
                    f"{location}.shape has {len(shape)} extents but rank is "
                    f"{rank}"
                )
        raw_extent = raw.get("extent")
        extent: tuple[str, int] | None = None
        if raw_extent is not None:
            if (
                not isinstance(raw_extent, (list, tuple)) or len(raw_extent) != 2
                or not isinstance(raw_extent[0], str) or not raw_extent[0]
                or not isinstance(raw_extent[1], int)
                or isinstance(raw_extent[1], bool) or raw_extent[1] < 1
            ):
                raise ExtractionContractError(
                    f"{location}.extent must be [constructor parameter, "
                    "positive multiplier]"
                )
            if storage != "span" or rank != 1 or shape is not None:
                raise ExtractionContractError(
                    f"{location}.extent requires a rank-1 span with no shape: "
                    "the constructor parameter is its length"
                )
            extent = (str(raw_extent[0]), int(raw_extent[1]))
        return cls(
            storage,
            None if dtype is None else str(dtype),
            rank,
            mutable,
            raw.get("default"),
            "default" in raw,
            shape,
            None if nested_record is None else str(nested_record),
            None if key_encoding is None else str(key_encoding),
            None if value_record is None else str(value_record),
            token_vocabulary,
            value_identity,
            table_columns,
            row_record,
            optional,
            encoding,
            scale,
            precision,
            bool(raw.get("complex", False)),
            bool(raw.get("rational", False)),
            None if control is None else str(control),
            bool(raw.get("constant", False)),
            extent,
        )

    def receipt(self) -> dict[str, Any]:
        result = {
            "storage": self.storage,
            "dtype": self.dtype,
            "rank": self.rank,
            "mutable": self.mutable,
        }
        if self.shape is not None:
            result["shape"] = list(self.shape)
        if self.has_default:
            result["default"] = self.default
        if self.record is not None:
            result["record"] = self.record
        if self.key_encoding is not None:
            result["key_encoding"] = self.key_encoding
        if self.value_record is not None:
            result["value_record"] = self.value_record
        if self.token_vocabulary is not None:
            result["token_vocabulary"] = list(self.token_vocabulary)
        if self.value_identity is not None:
            result["value_identity"] = self.value_identity
        if self.table_columns is not None:
            result["columns"] = [
                {
                    **dict(column),
                    **(
                        {"token_vocabulary": list(
                            column["token_vocabulary"]
                        )}
                        if column.get("token_vocabulary") is not None
                        else {}
                    ),
                }
                for column in self.table_columns
            ]
        if self.row_record is not None:
            result["row_record"] = self.row_record
        if self.optional:
            result["optional"] = True
        if self.control is not None:
            result["control"] = self.control
        if self.encoding is not None:
            result["encoding"] = self.encoding
        if self.scale:
            result["scale"] = self.scale
        if self.precision != 1:
            result["precision"] = self.precision
        if self.complex:
            result["complex"] = True
        if self.rational:
            result["rational"] = True
        if self.constant:
            result["constant"] = True
        if self.extent is not None:
            result["extent"] = list(self.extent)
        return result


@dataclass(frozen=True, slots=True)
class ProgramABIRecord:
    identity: str
    fields: Mapping[str, ProgramABIField]
    #: The record's constructor method submitted for reduction (``__init__``).
    #: Its reduction supplies each span field's ``extent``; the record is then
    #: a template over the constructor parameters that size its spans.
    template: str | None = None

    def receipt(self) -> dict[str, Any]:
        return {
            "identity": self.identity,
            "fields": {
                name: field.receipt() for name, field in self.fields.items()
            },
            **({} if self.template is None else {"template": self.template}),
        }


@dataclass(frozen=True, slots=True)
class ProgramABIBinding:
    function: str
    parameter: str
    record: str

    def receipt(self) -> dict[str, str]:
        return {
            "function": self.function,
            "parameter": self.parameter,
            "record": self.record,
        }


@dataclass(frozen=True, slots=True)
class ProgramABIValueBinding:
    """Physical ABI and source-language type for one function parameter."""

    function: str
    parameter: str
    field: ProgramABIField
    python_type: str
    type_expectations: tuple[str, ...] = ()

    @property
    def admitted_types(self) -> tuple[str, ...]:
        """Canonical semantic alternatives admitted at this API input."""

        return self.type_expectations or (self.python_type,)

    def receipt(self) -> dict[str, Any]:
        receipt = {
            "function": self.function,
            "parameter": self.parameter,
            **self.field.receipt(),
        }
        if len(self.admitted_types) == 1:
            receipt["python_type"] = self.admitted_types[0]
        else:
            receipt["type_expectations"] = list(self.admitted_types)
        return receipt


def binding_names_function(
    pattern: str, function_name: str, method_owner: str | None = None,
) -> bool:
    """Whether a contract binding's ``function`` pattern names this function.

    A method is named either bare (``_value``) or qualified by its owning
    class (``SSAReferenceEvaluator._value``); the qualified spelling is the
    only one that does not also select every same-named function elsewhere.
    """

    if fnmatchcase(str(function_name), str(pattern)):
        return True
    return method_owner is not None and fnmatchcase(
        f"{method_owner}.{function_name}", str(pattern)
    )


def record_row_columns(
    records: Mapping[str, Mapping[str, Any]],
    record_name: str,
    *,
    prefix: str = "",
    active: tuple[str, ...] = (),
) -> tuple[Mapping[str, Any], ...]:
    """Lower one declared row record to logical shaped SoA columns."""

    if record_name in active:
        raise ExtractionContractError(
            "program_abi table row_record cycle: "
            + " -> ".join((*active, record_name))
        )
    columns: list[Mapping[str, Any]] = []
    record = records[record_name]
    for field_name, row_field in dict(record.get("fields") or {}).items():
        name = f"{prefix}{field_name}"
        if bool(row_field.get("optional")):
            columns.append({"name": f"{name}.__present", "dtype": "bool"})
        if row_field.get("storage", "scalar") in {"scalar", "reference"}:
            column = {
                "name": name,
                "dtype": str(row_field.get("dtype") or "opaque_ref"),
                # Column descriptors normalize rank explicitly.  The
                # table-field parser does the same for an authored
                # column without a shape, so the derived row-record
                # view must retain the scalar's exact rank as well.
                # Otherwise ``receipt()`` cannot be consumed again:
                # parsing adds rank 0 and the strict row-record join
                # then sees two spellings of the same schema.
                "rank": int(row_field.get("rank", 0)),
            }
            if row_field.get("token_vocabulary") is not None:
                column["token_vocabulary"] = row_field.get("token_vocabulary")
            columns.append(column)
            continue
        if row_field.get("storage", "scalar") == "span":
            column = {
                "name": name,
                "dtype": str(row_field.get("dtype")),
                "rank": int(row_field.get("rank", 0)),
            }
            if row_field.get("shape") is not None:
                column["shape"] = tuple(map(int, row_field.get("shape")))
            columns.append(column)
            continue
        if row_field.get("storage", "scalar") == "record":
            columns.extend(record_row_columns(
                records, str(row_field.get("record")),
                prefix=f"{name}.",
                active=(*active, record_name),
            ))
            continue
        if row_field.get("storage", "scalar") == "table":
            # A child table in a record row is represented by the
            # row's exact int64 handle.  Its columns, lengths and
            # stride remain in the incumbent child-table pool named
            # by the field's row_record; they are not flattened into
            # the parent row or replaced by an opaque object.
            columns.append({
                "name": name,
                "dtype": "int64",
                "rank": 0,
            })
            continue
        raise ExtractionContractError(
            "program_abi table row record "
            f"{record_name}.{field_name} uses unsupported "
            f"{row_field.get('storage', 'scalar')!r} storage"
        )
    names = tuple(str(column["name"]) for column in columns)
    if len(names) != len(set(names)):
        raise ExtractionContractError(
            f"program_abi table row record {record_name} has duplicate "
            "flattened column names"
        )
    return tuple(columns)


@dataclass(frozen=True, slots=True)
class ProgramABIKernelLibrary:
    """Informed consent to compile an entry's whole type matrix.

    Owner's rule (2026-11-26): a vague entry type is never silently
    compiled as every type.  An author who does want the kernel library
    states it here, with the exact number of versions per lane the matrix
    requires (``versions: {llvm: 12, c: 11, fortran: 7}`` for one untyped
    parameter); a count that disagrees with the matrix is refused.
    """

    function: str
    versions: Mapping[str, int]

    def receipt(self) -> dict[str, Any]:
        return {"function": self.function, "versions": dict(self.versions)}


@dataclass(frozen=True, slots=True)
class ProgramABITensorIndexDispatch:
    """The concrete source implementation admitted for vector subscripting."""

    function: str
    factory: str
    backend: str
    getitem: str
    result: str

    def __post_init__(self) -> None:
        if not self.function or not all(part.isidentifier() for part in self.function.split(".")):
            raise ExtractionContractError("tensor index dispatch requires an exact function")
        if (
            self.factory != "src.common.tensors.compression.octet_lz._tensor"
            or self.backend != "src.common.tensors.numpy_backend.NumPyTensorOperations"
            or self.getitem != "src.common.tensors.abstraction.AbstractTensor.__getitem__"
            or self.result != "owned_rank_one_int64_tensor"
        ):
            raise ExtractionContractError("unsupported source tensor index dispatch contract")

    def receipt(self) -> dict[str, str]:
        return {
            "function": self.function,
            "factory": self.factory,
            "backend": self.backend,
            "getitem": self.getitem,
            "result": self.result,
        }


@dataclass(frozen=True, slots=True)
class ProgramABIContract:
    """Typed host/native boundary independent of Python object identity."""

    records: Mapping[str, ProgramABIRecord] = field(default_factory=dict)
    bindings: tuple[ProgramABIBinding, ...] = ()
    values: tuple[ProgramABIValueBinding, ...] = ()
    kernel_libraries: tuple[ProgramABIKernelLibrary, ...] = ()
    tensor_index_dispatch: tuple[ProgramABITensorIndexDispatch, ...] = ()

    @classmethod
    def from_mapping(cls, raw: Any) -> "ProgramABIContract":
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ExtractionContractError("program_abi must be a mapping")
        extra = sorted(set(raw) - {
            "records", "bindings", "values", "kernel_libraries", "tensor_index_dispatch",
        })
        if extra:
            raise ExtractionContractError(
                f"program_abi has unknown fields {extra}"
            )
        raw_records = raw.get("records", {})
        if not isinstance(raw_records, Mapping):
            raise ExtractionContractError("program_abi.records must be a mapping")
        records: dict[str, ProgramABIRecord] = {}
        for name, record_raw in raw_records.items():
            location = f"program_abi.records.{name}"
            if not isinstance(record_raw, Mapping):
                raise ExtractionContractError(f"{location} must be a mapping")
            extra_record = sorted(
                set(record_raw) - {"identity", "fields", "template"}
            )
            template = record_raw.get("template")
            if template is not None and (
                not isinstance(template, str) or not template.isidentifier()
            ):
                raise ExtractionContractError(
                    f"{location}.template must name the constructor method"
                )
            if extra_record:
                raise ExtractionContractError(
                    f"{location} has unknown fields {extra_record}"
                )
            raw_fields = record_raw.get("fields", {})
            if not isinstance(raw_fields, Mapping) or not raw_fields:
                raise ExtractionContractError(
                    f"{location}.fields must be a non-empty mapping"
                )
            fields = {
                str(field_name): ProgramABIField.from_mapping(
                    f"{location}.fields.{field_name}", field_raw,
                )
                for field_name, field_raw in raw_fields.items()
            }
            identity = str(record_raw.get("identity") or name)
            records[str(name)] = ProgramABIRecord(
                identity, fields, None if template is None else str(template),
            )
        for record_name, record in records.items():
            for field_name, field in record.fields.items():
                if field.record is not None and field.record not in records:
                    raise ExtractionContractError(
                        "program_abi.records."
                        f"{record_name}.fields.{field_name}.record names "
                        f"unknown record {field.record!r}"
                    )
                if (
                    field.value_record is not None
                    and field.value_record not in records
                ):
                    raise ExtractionContractError(
                        "program_abi.records."
                        f"{record_name}.fields.{field_name}.value_record names "
                        f"unknown record {field.value_record!r}"
                    )
                if (
                    field.row_record is not None
                    and field.row_record not in records
                ):
                    raise ExtractionContractError(
                        "program_abi.records."
                        f"{record_name}.fields.{field_name}.row_record names "
                        f"unknown record {field.row_record!r}"
                    )

        # Resolve the schema edge once, at contract construction.  Every
        # downstream consumer then sees the same row identity and the same
        # physical column order; none needs a private reconstruction cache.
        normalized_records: dict[str, ProgramABIRecord] = {}
        for record_name, record in records.items():
            fields = {}
            for field_name, abi_field in record.fields.items():
                if abi_field.row_record is None:
                    fields[field_name] = abi_field
                    continue
                derived_columns = record_row_columns(
                    {name: value.receipt() for name, value in records.items()},
                    str(abi_field.row_record),
                )
                if (
                    abi_field.table_columns is not None
                    and tuple(abi_field.table_columns) != derived_columns
                ):
                    raise ExtractionContractError(
                        "program_abi.records."
                        f"{record_name}.fields.{field_name}.columns disagrees "
                        f"with row_record {abi_field.row_record!r}"
                    )
                fields[field_name] = replace(
                    abi_field, table_columns=derived_columns,
                )
            normalized_records[record_name] = ProgramABIRecord(
                record.identity, fields, record.template,
            )
        records = normalized_records
        raw_bindings = raw.get("bindings", ())
        if not isinstance(raw_bindings, list):
            raise ExtractionContractError("program_abi.bindings must be a list")
        bindings = []
        for index, binding_raw in enumerate(raw_bindings):
            location = f"program_abi.bindings[{index}]"
            if not isinstance(binding_raw, Mapping):
                raise ExtractionContractError(f"{location} must be a mapping")
            if set(binding_raw) != {"function", "parameter", "record"}:
                raise ExtractionContractError(
                    f"{location} must define exactly function, parameter, record"
                )
            binding = ProgramABIBinding(
                str(binding_raw["function"]),
                str(binding_raw["parameter"]),
                str(binding_raw["record"]),
            )
            if binding.record not in records:
                raise ExtractionContractError(
                    f"{location}.record names unknown record {binding.record!r}"
                )
            bindings.append(binding)
        raw_values = raw.get("values", ())
        if not isinstance(raw_values, list):
            raise ExtractionContractError("program_abi.values must be a list")
        values = []
        for index, value_raw in enumerate(raw_values):
            location = f"program_abi.values[{index}]"
            if not isinstance(value_raw, Mapping):
                raise ExtractionContractError(f"{location} must be a mapping")
            required = {"function", "parameter", "storage"}
            if not required.issubset(value_raw) or not any(
                key in value_raw
                for key in ("python_type", "type_expectations")
            ):
                raise ExtractionContractError(
                    f"{location} must define function, parameter, storage, "
                    "and python_type or type_expectations"
                )
            if (
                "python_type" in value_raw
                and "type_expectations" in value_raw
            ):
                raise ExtractionContractError(
                    f"{location} cannot define both python_type and "
                    "type_expectations"
                )
            field_raw = {
                key: value
                for key, value in value_raw.items()
                if key not in {
                    "function", "parameter", "python_type",
                    "type_expectations",
                }
            }
            field = ProgramABIField.from_mapping(location, field_raw)
            raw_expectations = value_raw.get("type_expectations")
            if raw_expectations is None:
                expectations = (str(value_raw.get("python_type") or ""),)
            elif not isinstance(raw_expectations, (list, tuple)):
                raise ExtractionContractError(
                    f"{location}.type_expectations must be a non-empty list"
                )
            else:
                expectations = tuple(dict.fromkeys(map(str, raw_expectations)))
            if not expectations or any(not identity for identity in expectations):
                raise ExtractionContractError(
                    f"{location} type expectations must be qualified identities"
                )
            values.append(ProgramABIValueBinding(
                str(value_raw["function"]),
                str(value_raw["parameter"]),
                field,
                expectations[0],
                expectations,
            ))
        raw_libraries = raw.get("kernel_libraries", [])
        if not isinstance(raw_libraries, list):
            raise ExtractionContractError("program_abi.kernel_libraries must be a list")
        libraries = []
        for index, library_raw in enumerate(raw_libraries):
            location = f"program_abi.kernel_libraries[{index}]"
            if not isinstance(library_raw, Mapping) or set(library_raw) != {
                "function", "versions",
            }:
                raise ExtractionContractError(
                    f"{location} must define exactly function and versions"
                )
            versions_raw = library_raw["versions"]
            if not isinstance(versions_raw, Mapping) or not versions_raw or any(
                not isinstance(count, int) or isinstance(count, bool) or count <= 0
                for count in versions_raw.values()
            ):
                raise ExtractionContractError(
                    f"{location}.versions must map each lane to its positive "
                    "number of versions"
                )
            libraries.append(ProgramABIKernelLibrary(
                str(library_raw["function"]),
                {str(lane): int(count) for lane, count in versions_raw.items()},
            ))
        raw_index_dispatch = raw.get("tensor_index_dispatch", [])
        if not isinstance(raw_index_dispatch, list):
            raise ExtractionContractError("program_abi.tensor_index_dispatch must be a list")
        index_dispatch = []
        for item in raw_index_dispatch:
            if not isinstance(item, Mapping) or set(item) != {
                "function", "factory", "backend", "getitem", "result",
            } or any(not isinstance(value, str) for value in item.values()):
                raise ExtractionContractError(
                    "tensor index dispatch requires function, factory, backend, getitem and result strings"
                )
            index_dispatch.append(ProgramABITensorIndexDispatch(**item))
        if len({item.function for item in index_dispatch}) != len(index_dispatch):
            raise ExtractionContractError("duplicate source function in tensor index dispatch")
        return cls(records, tuple(bindings), tuple(values), tuple(libraries), tuple(index_dispatch))

    def kernel_library_for(
        self, function_name: str, *, method_owner: str | None = None,
    ) -> ProgramABIKernelLibrary | None:
        """The entry's kernel-library consent, if the contract states one."""

        found = tuple(
            library for library in self.kernel_libraries
            if binding_names_function(library.function, function_name, method_owner)
        )
        if len(found) > 1:
            raise ExtractionContractError(
                f"program_abi.kernel_libraries names {function_name!r} more than once"
            )
        return found[0] if found else None

    def records_for_function(
        self,
        function_name: str,
        *,
        method_owner: str | None = None,
        parameters: Iterable[str] = (),
    ) -> dict[str, ProgramABIRecord]:
        result = {}
        for binding in self.bindings:
            if binding_names_function(
                binding.function, function_name, method_owner,
            ):
                result[binding.parameter] = self.records[binding.record]
        # An instance method's receiver already has an exact source-level
        # class identity.  Let that identity select the matching record ABI
        # instead of requiring every contract to repeat ``parameter: self``
        # for every method.  This is schema correlation only: ambiguity is
        # left unresolved and no Python class is constructed or inspected.
        parameter_names = set(map(str, parameters))
        if (
            method_owner is not None
            and "self" in parameter_names
            and "self" not in result
        ):
            owner = str(method_owner)
            candidates = tuple(
                record
                for name, record in self.records.items()
                if (
                    str(name) == owner
                    or str(record.identity) == owner
                    or str(record.identity).rsplit(".", 1)[-1] == owner
                )
            )
            if len(candidates) == 1:
                result["self"] = candidates[0]
        return result

    def values_for_function(
        self, function_name: str, *, method_owner: str | None = None,
    ) -> dict[str, ProgramABIValueBinding]:
        result = {}
        for binding in self.values:
            if binding_names_function(
                binding.function, function_name, method_owner,
            ):
                result[binding.parameter] = binding
        return result

    def receipt(self) -> dict[str, Any]:
        return {
            "records": {
                name: record.receipt() for name, record in self.records.items()
            },
            "bindings": [binding.receipt() for binding in self.bindings],
            "values": [binding.receipt() for binding in self.values],
            **({"kernel_libraries": [
                library.receipt() for library in self.kernel_libraries
            ]} if self.kernel_libraries else {}),
            **({"tensor_index_dispatch": [
                item.receipt() for item in self.tensor_index_dispatch
            ]} if self.tensor_index_dispatch else {}),
        }


class ExtractionContract:
    """Resolve every callable to one explicit extraction disposition."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path).resolve()
        raw_text = self.path.read_text(encoding="utf-8")
        raw = yaml.safe_load(raw_text)
        if not isinstance(raw, Mapping):
            raise ExtractionContractError("extraction contract must be a mapping")
        if int(raw.get("version", 0)) != 1:
            raise ExtractionContractError("extraction contract version must be 1")
        if raw.get("mode") != "exhaustive":
            raise ExtractionContractError("extraction contract mode must be exhaustive")
        defaults = raw.get("defaults")
        if not isinstance(defaults, Mapping):
            raise ExtractionContractError("defaults must be a mapping")
        missing = sorted(set(EXTRACTION_CLASSES) - set(defaults))
        extra = sorted(set(defaults) - set(EXTRACTION_CLASSES))
        if missing or extra:
            raise ExtractionContractError(
                f"defaults must cover exactly all extraction classes; missing={missing}, extra={extra}"
            )
        self.defaults = {
            name: self._normalize_choice(f"default:{name}", choice)
            for name, choice in defaults.items()
        }
        # Preserve the extraction-choice validation order: an unsafe or
        # incomplete disposition table remains the first reported defect.
        # The execution model surrounds those choices; it does not obscure
        # them.
        self.execution = ExecutionContract.from_mapping(raw.get("execution"))
        self.program_abi = ProgramABIContract.from_mapping(raw.get("program_abi"))
        rules = raw.get("rules", ())
        if not isinstance(rules, list):
            raise ExtractionContractError("rules must be a list")
        self.rules = []
        seen = set()
        for ordinal, rule in enumerate(rules):
            if not isinstance(rule, Mapping):
                raise ExtractionContractError(f"rule {ordinal} must be a mapping")
            rule_id = str(rule.get("id") or "")
            if not rule_id or rule_id in seen:
                raise ExtractionContractError(f"rule {ordinal} has missing/duplicate id")
            seen.add(rule_id)
            match = rule.get("match", {})
            if not isinstance(match, Mapping):
                raise ExtractionContractError(f"rule {rule_id} match must be a mapping")
            choice = self._normalize_choice(rule_id, rule)
            self.rules.append((rule_id, dict(match), choice))
        roots = raw.get("roots", {})
        self.authored_roots = self._roots(roots.get("authored", ()))
        self.repository_roots = self._roots(roots.get("repository", ()))
        #: resolved file path -> module name, from ``with_sources``: the
        #: selective admission of source that lives outside every root.
        self.declared_sources: dict[Path, str] = {}
        self.stdlib_root = Path(sysconfig.get_paths()["stdlib"]).resolve()
        self.limits = dict(raw.get("limits") or {})
        self.fingerprint = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        self._lock = threading.Lock()
        self._decisions: dict[
            tuple[str, ...], ExtractionDecision
        ] = {}
        self._source_origins: set[Path] = set()
        self._source_bytes = 0
        self._source_availability: dict[
            tuple[int, str, str, str], tuple[Any, bool]
        ] = {}
        # The project worker receives a sheet path, not the audit's in-memory
        # with_sources object. Preserve those same exact module/path admissions
        # when Token Orchard's authored entry crosses that fresh-process seam.
        sources = raw.get("sources", ())
        if not isinstance(sources, (list, tuple)):
            raise ExtractionContractError("sources must be a list")
        if sources:
            resolved_sources = []
            for entry in sources:
                if not isinstance(entry, Mapping):
                    raise ExtractionContractError("each declared source must be a name/path mapping")
                path = entry.get("path")
                if path is not None:
                    path = Path(str(path))
                    if not path.is_absolute():
                        path = self.path.parent / path
                resolved_sources.append({"name": entry.get("name"), "path": path})
            self._declare_sources(resolved_sources)

    def with_program_abi(
        self, program_abi: ProgramABIContract | Mapping[str, Any],
    ) -> "ExtractionContract":
        """Return the same extraction policy with a declared program ABI.

        Program extents are compilation-input facts, so they may be authored
        after the repository extraction policy is loaded.  The derived
        fingerprint includes that exact receipt and its decision ledger starts
        empty; mutating ``program_abi`` in place would make both claims false.
        """

        derived = self._derive()
        derived.program_abi = (
            program_abi
            if isinstance(program_abi, ProgramABIContract)
            else ProgramABIContract.from_mapping(program_abi)
        )
        receipt = json.dumps(
            derived.program_abi.receipt(),
            sort_keys=True,
            separators=(",", ":"),
        )
        derived.fingerprint = hashlib.sha256(
            f"{self.fingerprint}:{receipt}".encode("utf-8")
        ).hexdigest()
        return derived

    def with_sources(
        self,
        sources: Iterable[
            tuple[str, str | os.PathLike[str]] | Mapping[str, Any]
        ],
    ) -> "ExtractionContract":
        """Return the same policy admitting named source files from elsewhere.

        Classification is by origin path: a definition under an authored or
        repository root is ingested by the sheet's defaults; one under no
        root is ``unknown`` and rejected ``provenance_not_declared``.  A
        program beside the repository (engine_toy beside turing) imports
        classes from its own directory, and the first symptom is far
        downstream: a loop-body call on a field holding such an object
        resolves its method and then cannot be pursued, so the effect stays
        opaque and the loop refuses.

        This is the selective form of the declaration, and deliberately not
        a directory root: each entry names ONE module by name and by file
        path, ``("ordnance", ".../engine_toy/ordnance.py")`` or
        ``{"name": ..., "path": ...}``, and a definition is admitted as
        ``authored_python`` only when its origin is that exact file AND its
        module name is that exact name.  A sibling file in the same
        directory stays ``unknown``; a file that is on the list under a
        different module name stays ``unknown``.  What a declared module
        itself imports is not admitted by this entry: pursuit reaching it
        is reported with its origin, and the author declares it or not.

        Paths are resolved absolutely.  The derived contract keeps the
        program ABI and execution model, starts an empty decision ledger,
        and carries a fingerprint that includes the declared sources.
        """

        derived = self._derive()
        derived.fingerprint = self.fingerprint
        derived._declare_sources(sources)
        return derived

    def _declare_sources(self, sources) -> None:
        """Normalize and fingerprint the incumbent exact source admission."""
        declared = dict(self.declared_sources)
        for entry in sources:
            if isinstance(entry, Mapping):
                name, path = entry.get("name"), entry.get("path")
            else:
                name, path = entry
            if not name or path is None:
                raise ExtractionContractError(
                    "each declared source needs a module name and a path"
                )
            resolved = Path(str(path)).resolve()
            if resolved.suffix.casefold() != ".py":
                raise ExtractionContractError(
                    f"declared source {resolved} is not a Python source file"
                )
            previous = declared.get(resolved)
            if previous is not None and previous != str(name):
                raise ExtractionContractError(
                    f"declared source {resolved} is named both "
                    f"{previous!r} and {str(name)!r}"
                )
            declared[resolved] = str(name)
        self.declared_sources = declared
        receipt = json.dumps(
            self.sources_receipt(), sort_keys=True, separators=(",", ":"),
        )
        self.fingerprint = hashlib.sha256(
            f"{self.fingerprint}:sources:{receipt}".encode("utf-8")
        ).hexdigest()

    def sources_receipt(self) -> list[dict[str, str]]:
        """The foreign source files this contract admits, by name and path."""

        return [
            {"name": name, "path": str(path)}
            for path, name in sorted(
                self.declared_sources.items(), key=lambda item: str(item[0])
            )
        ]

    def _derive(self) -> "ExtractionContract":
        """A fresh copy of this policy: same sheet, ABI, execution, sources.

        Every ``with_*`` builder starts here so that builders compose in
        any order.  Re-reading the sheet alone dropped whatever an earlier
        builder had declared -- sources stated by ``with_sources`` vanished
        the moment ``with_program_abi`` ran after it.
        """

        derived = ExtractionContract(self.path)
        derived.execution = self.execution
        derived.program_abi = self.program_abi
        derived.declared_sources = dict(self.declared_sources)
        overlay = getattr(self, "execution_overlay_path", None)
        if overlay is not None:
            derived.execution_overlay_path = overlay
        return derived

    def with_execution(
        self, execution: ExecutionContract | Mapping[str, Any],
    ) -> "ExtractionContract":
        """Return the same extraction rules with a stricter execution model."""

        derived = self._derive()
        derived.execution = (
            execution
            if isinstance(execution, ExecutionContract)
            else ExecutionContract.from_mapping(execution)
        )
        receipt = json.dumps(
            derived.execution.receipt(),
            sort_keys=True,
            separators=(",", ":"),
        )
        derived.fingerprint = hashlib.sha256(
            f"{self.fingerprint}:{receipt}".encode("utf-8")
        ).hexdigest()
        return derived

    def with_execution_file(
        self, path: str | os.PathLike[str],
    ) -> "ExtractionContract":
        """Apply a named, fingerprinted execution overlay contract."""

        overlay_path = Path(path).resolve()
        raw_text = overlay_path.read_text(encoding="utf-8")
        raw = yaml.safe_load(raw_text)
        if not isinstance(raw, Mapping) or int(raw.get("version", 0)) != 1:
            raise ExtractionContractError(
                "execution overlay must be a version-1 mapping"
            )
        extra = sorted(set(raw) - {"version", "execution"})
        if extra:
            raise ExtractionContractError(
                f"execution overlay has unknown fields {extra}"
            )
        derived = self.with_execution(raw.get("execution"))
        derived.execution_overlay_path = overlay_path
        derived.fingerprint = hashlib.sha256(
            f"{derived.fingerprint}:{overlay_path.name}:{raw_text}".encode("utf-8")
        ).hexdigest()
        return derived

    def _roots(self, values: Any) -> tuple[Path, ...]:
        if not isinstance(values, list):
            raise ExtractionContractError("root groups must be lists")
        result = []
        for value in values:
            path = Path(str(value))
            if not path.is_absolute():
                path = self.path.parent / path
            result.append(path.resolve())
        return tuple(result)

    @staticmethod
    def _normalize_choice(rule_id: str, raw: Any) -> tuple[ExtractionAction, dict[str, Any]]:
        if isinstance(raw, str):
            action_text, parameters = raw, {}
        elif isinstance(raw, Mapping):
            action_text = raw.get("action")
            parameters = dict(raw.get("parameters") or {})
        else:
            raise ExtractionContractError(f"choice {rule_id} must be text or mapping")
        try:
            action = ExtractionAction(str(action_text))
        except ValueError as exc:
            raise ExtractionContractError(
                f"choice {rule_id} has unknown action {action_text!r}"
            ) from exc
        if action is ExtractionAction.DECOMPILE_MACHINE and not parameters.get("explicit_opt_in"):
            raise ExtractionContractError(
                f"choice {rule_id} enables decompilation without explicit_opt_in"
            )
        fallback_source = parameters.get("ingest_fallback_source", False)
        if not isinstance(fallback_source, bool):
            raise ExtractionContractError(
                f"choice {rule_id} parameter ingest_fallback_source must be boolean"
            )
        required = {
            ExtractionAction.INGEST_PYTHON: {"follow_reachable_calls"},
            ExtractionAction.INTRINSIC: {"lowering_namespace"},
            ExtractionAction.PYTHON_HOST_CALL: {"execution", "callbacks"},
            ExtractionAction.USE_NATIVE: {
                "loader", "symbol_resolution", "callbacks", "execution",
                "shell_capability", "shell_abi", "external_domain",
            },
            ExtractionAction.DECOMPILE_MACHINE: {
                "explicit_opt_in", "max_functions", "max_total_bytes",
                "max_dependency_depth",
            },
            ExtractionAction.REJECT: {"reason"},
        }[action]
        missing = sorted(required - set(parameters))
        if missing:
            raise ExtractionContractError(
                f"choice {rule_id} action {action.value} lacks parameters {missing}"
            )
        return action, parameters

    @staticmethod
    def _within(path: Path, roots: tuple[Path, ...]) -> bool:
        return any(path == root or root in path.parents for root in roots)

    def subject(self, value: Any) -> ExtractionSubject:
        target = value.__func__ if inspect.ismethod(value) else value
        occurrence = (
            "definition"
            if (
                inspect.isclass(target)
                or inspect.isfunction(target)
                or inspect.ismethod(value)
                or inspect.isbuiltin(target)
                or inspect.ismodule(target)
                or isinstance(target, (
                    types.MethodDescriptorType,
                    types.WrapperDescriptorType,
                    types.ClassMethodDescriptorType,
                    types.MethodWrapperType,
                    types.GetSetDescriptorType,
                    types.MemberDescriptorType,
                ))
            )
            else "instance"
        )
        definition_target = type(target) if occurrence == "instance" else target

        from .concordance_declarations import static_symbol_module

        module = str(static_symbol_module(definition_target) or "")
        qualname = str(getattr(
            definition_target,
            "__qualname__",
            getattr(definition_target, "__name__", ""),
        ))
        kind = (
            "class" if inspect.isclass(target)
            else "builtin" if inspect.isbuiltin(target)
            else "method" if inspect.ismethod(value)
            else "function" if inspect.isfunction(target)
            else type(target).__name__
        )
        try:
            origin = str(
                inspect.getsourcefile(definition_target)
                or inspect.getfile(definition_target)
                or ""
            )
        except (OSError, TypeError):
            defining_module = (
                inspect.getmodule(definition_target) or sys.modules.get(module)
            )
            origin = str(getattr(defining_module, "__file__", "") or "")
        suffix = Path(origin).suffix.casefold()
        # The bootstrap meets the same compiler definitions at many calls.
        # inspect.getsource reparses the defining module for a class even
        # when the disposition is already cached. Probe once per exact source
        # object in this contract; retained objects prevent recycled id hits.
        # Derived contracts start fresh, and occurrence/classification below
        # still come from this call rather than from another object's name.
        availability_key = (id(definition_target), module, qualname, origin)
        with self._lock:
            availability = self._source_availability.get(availability_key)
        if availability is None or availability[0] is not definition_target:
            try:
                inspect.getsource(definition_target)
                source_available = True
            except (OSError, TypeError):
                source_available = False
            with self._lock:
                # Bound this observational cache independently of source
                # closure size. It must not retain every encountered Python
                # definition after the compiler's managed graph releases it.
                if len(self._source_availability) >= 256:
                    self._source_availability.pop(next(iter(self._source_availability)))
                self._source_availability[availability_key] = (
                    definition_target, source_available,
                )
        else:
            source_available = availability[1]

        # A native module compiled into Python has no separate module file.
        # Use the loaded module's declared origin and loader as evidence.
        loaded_module = sys.modules.get(module)
        module_spec = getattr(loaded_module, "__spec__", None)
        native_builtin_module = (
            getattr(module_spec, "origin", None) == "built-in"
            and getattr(module_spec, "loader", None) is BuiltinImporter
        )
        # A frozen standard-library module (genericpath, ntpath, os, ...)
        # reports a pseudo-filename such as "<frozen genericpath>". That is
        # not a path: resolved against the working directory it lands inside
        # the repository root and the definition was classified as
        # repository_python with no source. The loaded spec is the evidence.
        frozen_stdlib_module = (
            getattr(module_spec, "origin", None) == "frozen"
            and getattr(module_spec, "loader", None) is FrozenImporter
        )

        resolved = Path(origin).resolve() if origin else None
        if module == "builtins":
            classification = "builtin"
        elif suffix in {".dll"}:
            classification = "dynamic_library"
        elif suffix in {".pyd", ".so", ".dylib"}:
            classification = "native_extension"
        elif inspect.isbuiltin(target):
            classification = "native_extension"
        elif not origin and native_builtin_module:
            classification = "native_extension"
        elif frozen_stdlib_module:
            classification = "stdlib_python"
        elif (
            resolved is not None
            and self.declared_sources.get(resolved) is not None
            and self.declared_sources[resolved] == module
        ):
            # Declared by name AND path (``with_sources``); either alone
            # is not the declaration.
            classification = "authored_python"
        elif resolved is not None and self._within(resolved, self.authored_roots):
            classification = "authored_python"
        elif resolved is not None and self._within(resolved, self.repository_roots):
            classification = "repository_python"
        elif resolved is not None and (
            "site-packages" in {part.casefold() for part in resolved.parts}
        ):
            classification = "third_party_python"
        elif resolved is not None and (resolved == self.stdlib_root or self.stdlib_root in resolved.parents):
            classification = "stdlib_python"
        else:
            classification = "unknown"
        return ExtractionSubject(
            module,
            qualname,
            kind,
            occurrence,
            origin,
            classification,
            source_available,
        )

    @staticmethod
    def _matches(subject: ExtractionSubject, match: Mapping[str, Any], *,
                 receiver_factory: str = "") -> bool:
        values = {
            "module": subject.module,
            "qualname": subject.qualname,
            "identity": subject.identity,
            "kind": subject.kind,
            "occurrence": subject.occurrence,
            "origin": subject.origin.replace("\\", "/"),
            "classification": subject.classification,
            "receiver_factory": receiver_factory,
        }
        for key, expected in match.items():
            if key == "source_available":
                if bool(expected) != subject.source_available:
                    return False
                continue
            if key not in values:
                raise ExtractionContractError(f"unknown match field {key!r}")
            patterns = expected if isinstance(expected, list) else [expected]
            if not any(fnmatchcase(values[key], str(pattern)) for pattern in patterns):
                return False
        return True

    def decide(self, value: Any, *, receiver_factory: Any = None) -> ExtractionDecision:
        piece = llvm_piece_of(value)
        if piece is not None:
            return self._decide_llvm_piece(piece)
        subject = self.subject(value)
        # A method on a freshly constructed receiver can have a different
        # native ABI from the same method on a stored, mutable object.
        factory = self.subject(receiver_factory).identity if receiver_factory is not None else ""
        key = (
            subject.module,
            subject.qualname,
            subject.occurrence,
            subject.origin,
            factory,
        )
        with self._lock:
            cached = self._decisions.get(key)
        if cached is not None:
            return cached
        rule_id = f"default:{subject.classification}"
        action, parameters = self.defaults[subject.classification]
        for candidate_id, match, choice in self.rules:
            if self._matches(subject, match, receiver_factory=factory):
                rule_id = candidate_id
                action, parameters = choice
                break
        if (
            self.execution.python_callbacks == "reject"
            and action is ExtractionAction.PYTHON_HOST_CALL
        ):
            action = ExtractionAction.REJECT
            parameters = {
                **dict(parameters),
                "reason": "execution_contract_rejects_python_callbacks",
                "rejected_extraction_rule": rule_id,
            }
            rule_id = "execution:python_callbacks_reject"
        if (
            self.execution.require_full_native
            and action is ExtractionAction.USE_NATIVE
            and (
                str(parameters.get("native_abi") or "") == "cpython-c-api"
                or any(
                    str(profile) in {"python", "cpython-c"}
                    for profile in parameters.get("shell_profiles") or ()
                )
            )
        ):
            # A CPython call ABI is never a full-native dependency, regardless
            # of whether the Python callable happens to be classified as a
            # native extension or as a Python/stdlib definition by source
            # discovery.  The ordinary extraction sheet keeps this explicit
            # product capability; only a full-native execution contract refuses
            # it and requires a separately declared non-Python ABI.
            action = ExtractionAction.REJECT
            native_extension = subject.classification == "native_extension"
            parameters = {
                **dict(parameters),
                "reason": (
                    "native_extension_requires_non_python_abi"
                    if native_extension else
                    "full_native_requires_non_python_abi"
                ),
                "rejected_extraction_rule": rule_id,
            }
            rule_id = (
                "execution:native_extension_abi_required"
                if native_extension else
                "execution:non_python_abi_required"
            )
        decision = ExtractionDecision(subject, action, rule_id, parameters)
        with self._lock:
            if action is ExtractionAction.INGEST_PYTHON and subject.origin:
                source_path = Path(subject.origin).resolve()
                if source_path not in self._source_origins:
                    limits = dict(self.limits.get("python_source") or {})
                    max_files = int(limits.get("max_files", 0))
                    max_bytes = int(limits.get("max_total_bytes", 0))
                    try:
                        source_bytes = source_path.stat().st_size
                    except OSError:
                        source_bytes = 0
                    if max_files and len(self._source_origins) + 1 > max_files:
                        raise ExtractionContractError(
                            f"python source file ceiling exceeded at {source_path}"
                        )
                    if max_bytes and self._source_bytes + source_bytes > max_bytes:
                        raise ExtractionContractError(
                            f"python source byte ceiling exceeded at {source_path}"
                        )
                    self._source_origins.add(source_path)
                    self._source_bytes += source_bytes
            self._decisions[key] = decision
        return decision

    def _decide_llvm_piece(self, piece: Any) -> ExtractionDecision:
        """An LLVM-compiled callable met at a call site: call its symbol.

        No rule table is consulted.  The piece declares its own ABI -- the
        artifact's buffer and extent order plus the value ids that map the
        call's arguments and results onto those buffers -- and that is the
        whole decision: the call lowers as an in-C call to the artifact's
        entry, and the C lane links the artifact's LLVM module in.
        """

        artifact = piece.artifact
        subject = ExtractionSubject(
            module="llvm", qualname=str(artifact.name), kind="llvm_piece",
            occurrence="", origin=str(getattr(artifact, "library_path", "") or ""),
            classification="dynamic_library", source_available=False,
        )
        key = (subject.module, subject.qualname, subject.occurrence, subject.origin)
        with self._lock:
            cached = self._decisions.get(key)
        if cached is not None:
            return cached
        buffer_order = tuple(int(v) for v in artifact.buffer_order)
        # A declared external is bound at load into the program's slot table
        # (``external_functions``): declared native code, and the program
        # makes no callback into the host beyond its declared slots.
        runtime_slot = str(getattr(piece, "binding", "static-link")) == "runtime-slot"
        parameters = {
            "loader": "runtime-slot" if runtime_slot else "static-link",
            "symbol_resolution": {
                "symbol": str(artifact.name),
                "llvm_ir": str(artifact.llvm_ir),
            },
            "callbacks": "reject" if runtime_slot else (),
            "execution": "native",
            "shell_capability": None,
            "shell_abi": None,
            "external_domain": "llvm-piece",
            "native_abi": "llvm-buffer",
            "piece_abi": {
                "buffer_order": buffer_order,
                "buffer_dtypes": tuple(str(d) for d in (artifact.buffer_dtypes or ())),
                "buffer_shapes": tuple(tuple(int(n) for n in s) for s in (artifact.buffer_shapes or ())),
                "extent_order": tuple(
                    (int(v), str(kind), None if axis is None else int(axis))
                    for v, kind, axis in artifact.extent_order),
                "argument_slots": tuple(
                    buffer_order.index(int(v)) for v in piece.argument_ids),
                "output_slots": tuple(
                    None if name not in piece.output_ids
                    else buffer_order.index(int(piece.output_ids[name]))
                    for name in piece.output_names),
                "constant_outputs": {
                    str(name): float(value)
                    for name, value in dict(piece.constant_outputs or {}).items()},
                "output_names": tuple(piece.output_names),
                "argument_names": tuple(piece.argument_names),
            },
        }
        decision = ExtractionDecision(subject, ExtractionAction.USE_NATIVE,
                                      "llvm_piece", parameters)
        with self._lock:
            self._decisions[key] = decision
        return decision

    def __call__(self, value: Any) -> bool:
        return self.decide(value).ingest_parent

    def receipts(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            decisions = tuple(self._decisions.values())
        return tuple(
            decision.receipt()
            for decision in sorted(decisions, key=lambda item: item.subject.identity)
        )

    def receipt_json(self) -> str:
        return json.dumps(self.receipts(), indent=2, sort_keys=True)


__all__ = [
    "EXTRACTION_CLASSES",
    "ExtractionAction",
    "ExtractionContract",
    "ExtractionContractError",
    "ExtractionDecision",
    "ExtractionSubject",
    "ExecutionContract",
    "ProgramABIBinding",
    "ProgramABIContract",
    "ProgramABIField",
    "ProgramABIRecord",
]
