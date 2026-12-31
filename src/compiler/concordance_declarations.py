"""The declared vocabulary of the concordance for migration steps 2 and 3.

Every page, stage, transform and reason that the ingestion roots (step 2,
``docs/concordance_census/60_plan_step2_ingestion_roots.md``) and the reducer
field state (step 3, ``70_plan_step3_reducer_field_state.md``) post with is
declared here once, as an object, so that writers in ``graph_express2``,
``topological_reducer``, ``function_table``, ``precompile_to_ssa``,
``fortran_c_shell`` and ``ssa_record_return_state`` import the SAME object and
no string decides anything at runtime (design section 6, decision 3).

Declarations are idempotent (``Registry`` returns the existing object for the
same name and shape and refuses a different shape), so importing this module
from several writers is safe.  Fact types are declared as frozen dataclasses
here when the plan names a structured fact; ``object`` when the plan leaves it
open.  Sections are owned by the lane that writes the pages; a lane edits only
its own section.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum
from typing import Any, NamedTuple

from .identity_concordance import (
    IdentityLogLevel,
    Ref,
    RowField,
    RowFieldKind as K,
    Unresolved,
    declare_page,
    declare_reason,
    declare_stage,
    declare_transform,
)

# ============================================================================
# Step 2: ingestion roots (plan 60, sections 1-2)
# ============================================================================

# -- stages ------------------------------------------------------------------
INGESTION = declare_stage("ingestion")
PURSUIT = declare_stage("pursuit")
REDUCTION = declare_stage("reduction")
CANONICAL_RELABEL = declare_stage("canonical_relabel")
FUNCTION_SUBGRAPH = declare_stage("function_subgraph")
FUNCTION_TABLE = declare_stage("function_table")
#: ``fork_read_scope``: a graph copy's read-scope rows, each DERIVED from
#: the cell it was forked from -- written when a write or a source reference
#: first reaches the row (copy-on-read: ``IdentityPage``), not at the fork.
READ_SCOPE_FORK = declare_stage("read_scope_fork")

# -- transforms (roots have no minted id: Novel writes the origin edge only) --
INGEST_SOURCE = declare_transform("ingest_source", 0)
CONTRACT_DEMAND = declare_transform("contract_demand", 0)

# -- reasons -----------------------------------------------------------------
SYNTHESIZED_NO_SOURCE = declare_reason("synthesized_no_source")
EXTERNAL_DECLARATION = declare_reason("external_declaration")
HELPER_CALLER_UNROUTED = declare_reason("helper_caller_unrouted")


# -- facts -------------------------------------------------------------------
@dataclass(frozen=True)
class SpanFact:
    """What a source span IS: its construct kind, positions and content hash.

    Positions are a fact, not a key: pursuit deep-copies nodes and
    ``fix_missing_locations`` makes spans collide (plan 60, section 1.4).
    """

    kind: str
    lineno: int
    col_offset: int
    end_lineno: int
    end_col_offset: int
    dump_sha256: str


@dataclass(frozen=True)
class DemandFact:
    record: Any = None


@dataclass(frozen=True)
class NodeFact:
    type: str
    op: str
    label: str


@dataclass(frozen=True)
class BindingFact:
    value_id: int
    authored: bool
    span_positions: tuple
    context_sha256: str


@dataclass(frozen=True)
class SourceGlyphUnionAlternative:
    """One exact semantic-union arm's resident representation.

    ``identity`` is the canonical identity used by ``VALUE_TYPE_ABI`` and
    ``sequence_value_id`` is the already-authored resident recipe for that
    arm.  The identity/source relation is validated against the value-union
    descriptor during SSA lowering; no dtype or spelling chooses an arm.
    """

    identity: str
    sequence_value_id: int
    source_cells: tuple[Ref, ...]


@dataclass(frozen=True)
class SourceGlyphComponent:
    """One ordered source component of a resident glyph-token sequence.

    Literal components carry their already-interned, single-character glyph
    tokens.  Formatted components instead name the exact value edge and its
    authored conversion/format-specification.  ``projection_kind`` and
    ``record_identity`` state only source facts already known at reduction;
    an absent record identity remains absent rather than being reconstructed
    from a later SSA shape.
    """

    kind: str
    component_value_id: int
    operand_value_id: int | None
    glyph_tokens: tuple
    conversion: int
    format_spec_value_id: int | None
    projection_kind: str
    record_identity: str | None
    projection_names: tuple = ()
    projection_value_ids: tuple = ()
    projection_components: tuple = ()
    #: The resident sequence returned by the authored formatter.  The source
    #: FormattedValue remains ``component_value_id``; generated execution
    #: never replaces that authored identity.
    formatted_sequence_value_id: int | None = None
    #: Exact authored Enum lookup table for an ``enum_name`` projection.
    #: The table's module identity must not be reconstructed from the glyph
    #: recipe row: dynamic recipes live in copy-local lexical-read scopes.
    enum_table_cell: Ref | None = None
    #: Exact per-arm recipes for a semantic value union.  The component's
    #: ``operand_value_id`` names the union whose native tag selects one.
    union_alternatives: tuple[SourceGlyphUnionAlternative, ...] = ()
    #: A source string operation may project glyphs from an earlier token
    #: while preserving the operation as part of the exact recipe.  For
    #: example ``token.strip()`` is rendered by a vocabulary keyed by
    #: ``projection_source_value_id`` whose rows contain stripped glyphs.
    projection_source_value_id: int | None = None
    projection_transform: str | None = None
    projection_operation_cell: Ref | None = None


@dataclass(frozen=True)
class SourceGlyphSequence:
    """The exact ordered source recipe for one dynamic string value."""

    components: tuple


@dataclass(frozen=True)
class SourceAggregateMember:
    """One ordered member of an authored aggregate layout.

    ``value_cell`` is the exact identity of the member value in the layout's
    current id space.  ``source_cells`` retain the authored operand slot, or
    for a conditional member the two arm-member and control cells which
    caused its member Phi.  The cells are part of the immutable fact so no
    later graph projection has to rediscover member order from node attrs.
    """

    value_id: int
    value_cell: Ref
    source_cells: tuple


@dataclass(frozen=True)
class SourceAggregateLayout:
    """The authoritative semantic layout of one source aggregate value."""

    aggregate_kind: str
    members: tuple
    conditional_cell: Ref | None = None
    arm_layout_cells: tuple = ()


@dataclass(frozen=True)
class SourceClosedAggregateLengths:
    """Closed tuple-arm lengths derived from two exact layouts and control."""

    aggregate_kind: str
    lengths: tuple[int, int]
    conditional_cell: Ref
    arm_layout_cells: tuple[Ref, Ref]


@dataclass(frozen=True)
class SourceClosedClassAlternatives:
    """Two exactly reached semantic classes; no native tagged ABI claim."""

    alternatives: tuple[tuple[str, int], tuple[str, int]]
    arm_value_cells: tuple[Ref, Ref]
    arm_class_cells: tuple[Ref, Ref]
    control_cell: Ref
    operand_cell: Ref


@dataclass(frozen=True)
class SourceKeyedRecordLookup:
    """An exact dictionary lookup with a record payload or Python None."""

    alternatives: tuple[str, str]
    mapping: Ref
    key: Ref
    declaration: Ref
    absent_handle: int


@dataclass(frozen=True)
class SourceKeyedRecordBirth:
    store: int
    mapping: int
    payload: int
    record_identity: str
    field_name: str


@dataclass(frozen=True)
class SourceBorrowedRowReturn:
    """One returned row borrows a collection already resident in the caller."""

    collection: Ref
    row: Ref
    optional: bool
    record: str


@dataclass(frozen=True)
class SourceClassUnionNativeGap:
    """An exact authored two-class merge with no physical constructor arms."""

    alternatives: tuple[str, str]
    closed_cell: Ref
    operand_cell: Ref
    arm_value_cells: tuple[Ref, Ref]


@dataclass(frozen=True)
class LoopNativeScalarUnionGap:
    """Exact loop-carried scalar arms awaiting a native header/exit projection."""

    operation: str
    binding_cell: Ref
    loop_cell: Ref
    initial_abi_cell: Ref
    updated_abi_cell: Ref


@dataclass(frozen=True)
class StructuralValue:
    """A recursive view of an existing value/descriptor, never a new identity.

    Children retain semantic positions, including repeated physical identities.
    Unknown physical types stay unknown until an authoritative row supplies
    them. The source cell names the existing record that owns this structure.
    """

    kind: str
    value_id: int
    source: Ref
    children: tuple = ()  # (semantic position/name, StructuralValue)
    dtype: str | None = None
    shape: tuple = ()
    storage: str | None = None
    mutable: bool | None = None
    # Stage 2 rule: the structural view carries the SSA fact's PHYSICAL fields
    # verbatim (None/False = not posted); ``storage`` stays the derived kind and
    # ``declared_storage`` is the fact's declared storage when set.
    physical_dtype: str | None = None
    rank: int | None = None
    arena: bool = False
    declared_storage: str | None = None

    def __post_init__(self):
        if self.kind not in {"scalar", "product", "record", "sequence",
                             "optional", "reference", "unresolved", "span", "record_link"}:
            raise ValueError(f"unknown structural kind {self.kind!r}")
        positions = tuple(position for position, _child in self.children)
        if len(set(positions)) != len(positions):
            raise ValueError("structural positions must be unique")

    def leaves(self, path: tuple = ()) -> tuple:
        if self.kind == "record_link" and not self.children:
            # A declared recursive/deferred link is not an empty record or
            # an opaque scalar. A physical consumer needs its actual layout.
            raise ValueError(f"record link has no materialized physical layout: {self.source!r}/{path!r}")
        if self.children:
            return tuple(leaf for position, child in self.children
                         for leaf in child.leaves((*path, position)))
        if self.kind in {"product", "record"}:
            return ()
        return ((path, self),)


@dataclass(frozen=True)
class BoundaryTransport:
    """Total correspondence of two declared structural surfaces.

    Every pair is an explicit producer path / consumer path relation. The
    endpoints are current structural descriptor cells; their physical leaf
    cells and storage contracts are recorded in ``members``.
    """

    producer: Ref
    consumer: Ref
    members: tuple
    bindings: tuple


STRUCTURAL_CONCORDANCE = declare_stage("structural_concordance")
STRUCTURAL_VALUE = declare_page("structural_value", (
    RowField("authority", K.SCOPE), RowField("value", K.VALUE_ID),
), StructuralValue)
BOUNDARY_TRANSPORT = declare_page("boundary_transport", (
    RowField("owner", K.SCOPE), RowField("boundary", K.LABEL),
), BoundaryTransport)
OPTIONAL_VALUE_STRUCTURE = declare_page("optional_value_structure", (
    RowField("function_scope", K.SCOPE), RowField("payload", K.VALUE_ID),
), tuple)  # exact payload/presence SSA identities from optional lowering
AGGREGATE_RETURN_LAYOUT = declare_page("aggregate_return_layout", (
    RowField("function_scope", K.SCOPE), RowField("output", K.VALUE_ID),
), tuple)  # ordered physical SSA identities, including repeated positions
# Program shape: a function whose authored outputs are consumed by position
# (``return a, b``; ``return row, column`` / ``None`` as one aggregate output).
# Wrong record: the physical-slot page ``function_output`` (Ret ABI slots 17,
# 18 of the aggregate whose root is 16) or a metadata tuple restated from
# structural recovery.  Rule: the REDUCER posts one row per authored output
# position, ``(scope, position) -> (name, output value id)``, DERIVED from the
# output value's cell (and the arms row when one exists); the physical slots
# of an aggregate output are named by AGGREGATE_RETURN_LAYOUT[output].
SEMANTIC_OUTPUT = declare_page("semantic_output", (
    RowField("function_scope", K.SCOPE), RowField("position", K.INDEX),
), tuple)                              # (name, output value id); CONCORD


@dataclass(frozen=True)
class SourcePageFactClass:
    """The declared fact class yielded by one named IdentityBook page."""

    page_name: str
    class_identity: str
    # Exact authored ``RowField`` order and kind spellings.  ``rows()``
    # yields these keys; consumers must not rediscover that tuple ABI from a
    # runtime row or from the page variable's local spelling.
    row_fields: tuple = ()


@dataclass(frozen=True)
class SourceEnumMember:
    """One authored Enum member's resident value/name token relation."""

    member_identity: str
    runtime_value: int
    name_token: int
    source_cell: Ref


@dataclass(frozen=True)
class SourceEnumGlyphTable:
    """Finite source-level lookup used to render an Enum member's name."""

    enum_identity: str
    base_identity: str
    members: tuple
    value_identities: tuple = ()


@dataclass(frozen=True)
class SourceOptionalGlyphArm:
    """One source arm of an optional resident glyph sequence.

    ``presence`` is ``True`` or ``False`` when the source proves that arm
    present or absent.  ``None`` means the arm continues an earlier optional
    carry, whose contract is ``presence_source``.  A present arm names its
    resident sequence; an absent arm deliberately does not invent one.
    """

    value_id: int
    presence: bool | None
    presence_source: Ref
    sequence_value_id: int | None


@dataclass(frozen=True)
class SourceOptionalGlyphCarry:
    """An exact conditional carry of glyph-sequence payload plus presence."""

    conditional_value_id: int
    true_value_id: int
    false_value_id: int
    initial_value_id: int | None
    merged_value_id: int
    true_arm: SourceOptionalGlyphArm
    false_arm: SourceOptionalGlyphArm
    initial_arm: SourceOptionalGlyphArm | None
    payload_sequence_value_id: int
    # A linked-stage optional formatter can use the same carry without an
    # authored Phi. These ids are the exact blocks that must remain inside
    # its present arm; empty tuples retain the original authored-Phi shape.
    present_callsite_ids: tuple[int, ...] = ()
    present_projection_sequence_ids: tuple[int, ...] = ()
    predicate_expect_true: bool = True
    owner_conditional_id: int | None = None


@dataclass(frozen=True)
class SourceSortContract:
    argument_kind: str
    argument_value_ids: tuple[int, ...]
    key_column: int | None
    reverse: bool
    destination_value_id: int | None = None
    operation: str = "sort"
    policy: str = "duplicates"
    source_value_id: int | None = None


@dataclass(frozen=True)
class ClassFact:
    class_name: str
    permissions: tuple


@dataclass(frozen=True)
class FieldFact:
    storage: str
    annotation: str
    permissions: tuple


@dataclass(frozen=True)
class MethodFact:
    """An authored method in its declaration row's module.

    ``graph_identity`` is the lexical qualname. Together with the row's
    module it names the FunctionTable's ``authored_function_identity``.
    The schema's Map IR method label is a separate navigation view and may
    include the module; it is not the method declaration's source key.
    """

    graph_identity: Any
    parameters: tuple
    return_annotation: str = ""


@dataclass(frozen=True)
class AnnotationFact:
    annotation: str
    value: str


@dataclass(frozen=True)
class StateMachineFact:
    marker: str
    bases: tuple
    transition_identity: Any


class DemandKind(Enum):
    RETAIN = "retain"
    PARAMETER_RECORD = "parameter_record"
    PURSUIT_ROOT = "pursuit_root"


class ValueKind(Enum):
    SCALAR = "scalar"


# -- pages (plan 60, table 2.1) ----------------------------------------------
SOURCE_SPAN = declare_page("source_span", (
    RowField("module", K.SCOPE), RowField("qualname", K.NAME),
    RowField("path", K.LABEL),
), SpanFact, rows_level=IdentityLogLevel.FULL)
# The authored target survives moves of its enclosing statement during AST normalization.
SOURCE_AUTHORED_ATTRIBUTE_STORE = declare_page("source_authored_attribute_store", (
    RowField("module", K.SCOPE), RowField("qualname", K.NAME),
    RowField("definition", K.LABEL), RowField("path", K.LABEL),
), str)
SOURCE_MODULE_FUTURE_FEATURE = declare_page("source_module_future_feature", (
    RowField("module", K.SCOPE), RowField("feature", K.NAME),
), Ref)
CONTRACT_DEMAND_PAGE = declare_page("contract_demand", (
    RowField("kind", K.LABEL), RowField("identity", K.NAME),
), DemandFact)
INGESTION_VALUE = declare_page("ingestion_value", (
    RowField("ingestion_scope", K.SCOPE), RowField("ingestion_id", K.VALUE_ID),
), NodeFact)
CANONICAL_VALUE = declare_page("canonical_value", (
    RowField("read_scope", K.SCOPE), RowField("canonical_id", K.VALUE_ID),
), tuple, rows_level=IdentityLogLevel.FULL)
NAME_BINDING = declare_page("name_binding", (
    RowField("read_scope", K.SCOPE), RowField("name", K.NAME),
    RowField("version", K.INDEX),
), BindingFact, rows_level=IdentityLogLevel.FULL)
NAME_BINDING_CAPTURE = declare_page("name_binding_capture", (
    RowField("read_scope", K.SCOPE), RowField("name", K.NAME),
    RowField("version", K.INDEX),
), tuple)  # (source binding, source version, owning loop or None); CONCORD
#: The loop whose body executes one name binding: ``(read scope, name,
#: version)`` -> the loop's node id, or None for a binding no loop owns.
#: CONCORD, DERIVED(the binding's ``name_binding`` cell, the loop's node
#: cell).  A record a loop's own body binds is a fresh object each
#: iteration of that loop (``record_built_in_loop``).
NAME_BINDING_LOOP_OWNER = declare_page("name_binding_loop_owner", (
    RowField("read_scope", K.SCOPE), RowField("name", K.NAME),
    RowField("version", K.INDEX),
), object)
SOURCE_CLOSURE_FREE_NAMES = declare_page("source_closure_free_names", (
    RowField("owner_scope", K.SCOPE), RowField("function_ref", K.INDEX),
), tuple)  # (definition span, function address, direct names, transported names)
SOURCE_CLOSURE_ENVIRONMENT = declare_page("source_closure_environment", (
    RowField("read_scope", K.SCOPE), RowField("function_ref", K.INDEX),
    RowField("name", K.NAME),
), tuple)  # (exact parent binding cell, definition span cell, function address cell)
SOURCE_CLOSURE_CAPTURE = declare_page("source_closure_capture", (
    RowField("read_scope", K.SCOPE), RowField("name", K.NAME),
    RowField("version", K.INDEX),
), tuple)  # (environment cell, exact parent binding cell, exact input binding cell)
#: A returned callable and its capture are sibling projections of one factory
#: activation. The actual is the original captured storage from that call.
SOURCE_RETURNED_CLOSURE_CAPTURE = declare_page("source_returned_closure_capture", (
    RowField("numeric_scope", K.SCOPE), RowField("call", K.VALUE_ID),
    RowField("activation", K.PAGE_REF), RowField("name", K.NAME),
), tuple)  # (actual projection, closure input binding, factory call)
SOURCE_EXTRACTION_IDENTITY = declare_page("source_extraction_identity", (
    RowField("source", K.PAGE_REF),
), str)  # exact external callable identity established by source extraction
SOURCE_CLOSURE_CALLABLE = declare_page("source_closure_callable", (
    RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), tuple)  # (exact callable identity, environment cell, parent binding, receiver cell)
THREAD_REGION_BUILD = declare_transform("thread_region_build", 1)
SOURCE_THREAD_REGION = declare_page("source_thread_region", (
    RowField("read_scope", K.SCOPE),
), tuple)  # (activation create/start/join source cells, status)
SOURCE_THREAD_REGION_MEMBER = declare_page("source_thread_region_member", (
    RowField("read_scope", K.SCOPE), RowField("node", K.VALUE_ID),
), tuple)  # (source node cell, activation create cell or None, source function ref)
SOURCE_THREAD_REGION_EDGE = declare_page("source_thread_region_edge", (
    RowField("read_scope", K.SCOPE), RowField("half", K.LABEL),
    RowField("source", K.VALUE_ID), RowField("target", K.VALUE_ID),
), tuple)  # (role or tuple of roles for shared endpoints, cause cells)
SOURCE_THREAD_REGION_SCHEDULE = declare_page("source_thread_region_schedule", (
    RowField("read_scope", K.SCOPE), RowField("preference", K.LABEL),
), tuple)  # (dependency levels, control levels); graph arrangements, not authored edges
SOURCE_THREAD_REGION_CONTROL = declare_page("source_thread_region_control", (
    RowField("read_scope", K.SCOPE), RowField("member", K.VALUE_ID),
), tuple)  # (source control IR, source binding, entry member, completion member)
SOURCE_THREAD_REGION_GAP = declare_page("source_thread_region_gap", (
    RowField("read_scope", K.SCOPE), RowField("member", K.VALUE_ID),
), tuple)  # (reason, exact source cells); prevents scheduling an incomplete region
SOURCE_SYNC_OPERATOR = declare_page("source_sync_operator", (
    RowField("read_scope", K.SCOPE), RowField("member", K.VALUE_ID),
), tuple)  # (source wait cell, activation, barrier object, execution scope, memory scope, semantics, status)
SOURCE_THREAD_BARRIER_POLICY = declare_page("source_thread_barrier_policy", (
    RowField("identity", K.LABEL),
), tuple)  # execution selector, memory-effect selector, ordering; no hardware scope
SOURCE_CONTROL_RENDEZVOUS = declare_page("source_control_rendezvous", (
    RowField("read_scope", K.SCOPE), RowField("barrier", K.PAGE_REF), RowField("phase", K.INDEX),
), tuple)  # (participant sync cells, authored party count, count operand cell)
SOURCE_CONTROL_IR = declare_page("source_control_ir", (
    RowField("read_scope", K.SCOPE),
), tuple)  # actual ControlProgram cell and its ingested operator/region/placement cells
SOURCE_CONTROL_OPERATOR = declare_page("source_control_operator", (
    RowField("read_scope", K.SCOPE), RowField("node", K.VALUE_ID),
), tuple)  # (ControlProgram, ControlBlock, placement, immutable DispatchBlock)
SOURCE_ACTIVITY_CUT = declare_page("source_activity_cut", (
    RowField("planning_scope", K.SCOPE), RowField("node", K.VALUE_ID),
), tuple)  # exact completed process boundaries constraining atomic region fusion
SOURCE_ACTIVITY_SCOPE = declare_page("source_activity_scope", (
    RowField("read_scope", K.SCOPE),
), tuple)  # declared source activity graph of this read scope; inherited by forks
SOURCE_ACTIVITY_NODE = declare_page("source_activity_node", (
    RowField("source_scope", K.SCOPE), RowField("occurrence", K.PAGE_REF), RowField("phase", K.LABEL),
), tuple)  # (source operation kind, exact control-owner/arm cells)
SOURCE_ACTIVITY_EDGE = declare_page("source_activity_edge", (
    RowField("source_scope", K.SCOPE), RowField("before", K.PAGE_REF),
    RowField("after", K.PAGE_REF), RowField("relation", K.LABEL),
), bool)  # source evaluation/control edges; repeat edges are region backedges
SOURCE_TERMINAL_RETURN = declare_page("source_terminal_return", (
    RowField("source_scope", K.SCOPE), RowField("return_occurrence", K.PAGE_REF),
), tuple)  # (Return enter, Return exit, exact owners); no normal successor
SOURCE_NORMAL_EXIT_DOMINATORS = declare_page("source_normal_exit_dominators", (
    RowField("source_scope", K.SCOPE),
), tuple)  # activity points traversed on every normal return or fallthrough
SOURCE_ACTIVITY_CHILD = declare_page("source_activity_child", (
    RowField("source_scope", K.SCOPE), RowField("owner", K.PAGE_REF), RowField("ordinal", K.INDEX),
), tuple)  # exact evaluation entry/completion of an authored display member
SOURCE_ACTIVITY_CALL = declare_page("source_activity_call", (
    RowField("source_scope", K.SCOPE), RowField("occurrence", K.PAGE_REF),
), tuple)  # authored positional arity and exact keyword names
SOURCE_ACTIVITY_BINDING = declare_page("source_activity_binding", (
    RowField("source_scope", K.SCOPE), RowField("process_node", K.PAGE_REF),
), tuple)  # (entry activity cell, completion activity cell)
SOURCE_ACTIVITY_POLICY = declare_page("source_activity_policy", (
    RowField("source_scope", K.SCOPE),
), str)
SOURCE_ACTIVITY_SCHEDULE = declare_page("source_activity_schedule", (
    RowField("source_scope", K.SCOPE), RowField("preference", K.LABEL),
), tuple)  # (exact activity cell/level pairs, existing scheduler provider)
SOURCE_OPERATOR_KIND = declare_page("source_operator_kind", (
    RowField("node", K.PAGE_REF),
), str)  # registered SSA semantic operator, captured at source-node ingestion
PROCESS_ESCAPE_CLASSIFICATION = declare_page("process_escape_classification", (
    RowField("operation", K.PAGE_REF),
), tuple)  # (typed graph semantic, classification); excludes diagnostic Python-call escape inference
PROCESS_GRAPH_OPERANDS = declare_page("process_graph_operands", (
    RowField("read_scope", K.SCOPE), RowField("consumer", K.VALUE_ID),
), tuple)  # ordered (operand identity cell, role) graph edges; one writer
SYNCHRONIZATION_LITERAL = declare_page("synchronization_literal", (
    RowField("operation", K.PAGE_REF),
), tuple)  # (registered SSA operator, exact operand cells, literal result)
SOURCE_SYNCHRONIZATION = declare_page("source_synchronization", (
    RowField("read_scope", K.SCOPE), RowField("callsite", K.VALUE_ID),
), tuple)  # (kind, roles, ordered projections, constants, operand cells, source cell)
SOURCE_PROCESS_OPERATION = declare_page("source_process_operation", (
    RowField("source", K.PAGE_REF),
), tuple)  # (operation, semantic operator, result dtype, exact Python identity, control scopes)
@dataclass(frozen=True)
class ProcessCallFact:
    source: Ref
    activation: Ref | None
    callsite: int
    semantic: str
    result_dtype: str
    argument_ids: tuple
    keyword_names: tuple
    capture_value_ids: tuple
    worker_arguments: tuple
    worker_argument_pack_expanded: bool


LOWERED_SOURCE_FUNCTION = declare_page("lowered_source_function", (
    RowField("symbol", K.NAME),
), tuple)  # (exact address cell, shape variant, entry block, capture binding cells)
SSA_PROCESS_CALL = declare_page("ssa_process_call", (
    RowField("result", K.PAGE_REF),
), ProcessCallFact)
SOURCE_FORMAL_ORDER = declare_page("source_formal_order", (
    RowField("source_scope", K.SCOPE),
), tuple)  # ordered authored parameter names; grammar captured at ingestion
SOURCE_KEYWORD_FORMALS = declare_page("source_keyword_formals", (
    RowField("source_scope", K.SCOPE),
), tuple)  # authored fixed parameters that accept named binding
SOURCE_PARAMETER_MEMORY_CONTRACT = declare_page("source_parameter_memory_contract", (
    RowField("source_scope", K.SCOPE), RowField("parameter", K.NAME),
), tuple)  # (selected ParameterContract,); proof edges add formal order/binding
SOURCE_THREAD_ARGUMENT_PACK = declare_page("source_thread_argument_pack", (
    RowField("activation", K.PAGE_REF),
), tuple)  # exact ordered SOURCE_THREAD_ARGUMENT binding cells (including empty pack)
SOURCE_THREAD_BODY = declare_page("source_thread_body", (
    RowField("address", K.PAGE_REF),
), tuple)  # (function ref, source node cells, exact closure capture cells)
THREAD_CONTEXT_BINDING = declare_transform("thread_context_binding", 1)
SOURCE_THREAD_ACTIVATION = declare_page("source_thread_activation", (
    RowField("create", K.PAGE_REF),
), tuple)  # (body cell, parent function ref, operand cells/roles, start cells, join cells, control scopes)
SOURCE_THREAD_CAPTURE_USE = declare_page("source_thread_capture_use", (
    RowField("activation", K.PAGE_REF), RowField("capture", K.PAGE_REF),
), tuple)  # (exact parent storage cell, worker input cell, worker may mutate)
SOURCE_THREAD_ARGUMENT = declare_page("source_thread_argument", (
    RowField("activation", K.PAGE_REF), RowField("position", K.INDEX),
), tuple)  # (actual source member cell, exact formal binding cell, aggregate layout cell)
NATIVE_EXCEPTION_CONTROL_GAP = declare_page("native_exception_control_gap", (
    RowField("source", K.PAGE_REF),
), tuple)  # (ingested operation kind, missing graph-edge contracts)
SSA_CONTROL_EDGE = declare_page("ssa_control_edge", (
    RowField("scope", K.SCOPE), RowField("function", K.NAME),
    RowField("before", K.PAGE_REF), RowField("after", K.PAGE_REF), RowField("arm", K.LABEL),
), bool)  # actual control-builder branch edge
SSA_ARM_CONTINUATION = declare_page("ssa_arm_continuation", (
    RowField("scope", K.SCOPE), RowField("function", K.NAME),
    RowField("entry", K.PAGE_REF), RowField("tip", K.PAGE_REF),
), bool)  # whether the arm's current tip is reachable from its entry
SOURCE_LOOP_CONTROL_SITE = declare_page("source_loop_control_site", (
    RowField("source", K.PAGE_REF),
), tuple)  # action, exact lexical (name, value identity) bindings, owner occurrence
SOURCE_LOOP_SITE_EDGE = declare_page("source_loop_site_edge", (
    RowField("loop", K.PAGE_REF), RowField("site", K.PAGE_REF),
), tuple)  # carried (initial, updated, site value) identity triples
SOURCE_LOOP_SITE_VIEW = declare_page("source_loop_site_view", (
    RowField("scope", K.SCOPE), RowField("site", K.VALUE_ID),
), tuple)  # exact source edge and its local (initial, updated, value) projection
SOURCE_LOOP_EXIT_READ = declare_page("source_loop_exit_read", (
    RowField("scope", K.SCOPE), RowField("value", K.VALUE_ID),
), tuple)  # exact loop operand snapshot(s) whose exit state this read consumes
SOURCE_LOOP_CONTROL_WORK = declare_page("source_loop_control_work", (
    RowField("scope", K.SCOPE), RowField("loop", K.VALUE_ID),
), tuple)  # exact terminal-site and process-operation facts retained without numerical regions
RESOURCE_CLEANUP_RESULT = declare_transform("resource_cleanup_result", 1)
SOURCE_ACTIVITY_ARM_RELATION = declare_page("source_activity_arm_relation", (
    RowField("scope", K.SCOPE), RowField("owner", K.PAGE_REF),
    RowField("before", K.LABEL), RowField("after", K.LABEL),
), str)  # declared ordered relationship between non-exclusive control arms
SOURCE_LAMBDA_NORMALIZATION = declare_page("source_lambda_normalization", (
    RowField("authored_lambda", K.PAGE_REF),
), tuple)  # generated FunctionDef and Return source spans from one authored Lambda
SOURCE_RESOURCE_CONVERSION = declare_page("source_resource_conversion", (
    RowField("source", K.PAGE_REF), RowField("item", K.INDEX),
), tuple)  # admitted context kind, acquire operation, cleanup operation
SOURCE_RESOURCE_SCOPE = declare_page("source_resource_scope", (
    RowField("source", K.PAGE_REF),
), tuple)  # conversion, exact entry-call occurrence, exact cleanup-call occurrence
SOURCE_RESOURCE_ADMISSION_DEMAND = declare_page("source_resource_admission_demand", (
    RowField("scope", K.SCOPE), RowField("source_node", K.VALUE_ID),
), tuple)  # With identity, activity owner, ordered (call, receiver, input) identities
SOURCE_RESOURCE_CONTROL = declare_page("source_resource_control", (
    RowField("scope", K.SCOPE), RowField("node", K.VALUE_ID),
), tuple)  # source scope, placed resource block, entry/cleanup source operations, receiver cell
SOURCE_EXCEPTION_INGESTION = declare_page("source_exception_ingestion", (
    RowField("source", K.PAGE_REF),
), tuple)  # exact source body, proposed primitive/control body, check count
#: One authored ``x.requires_grad_(flag)`` the gradient-tracking filter
#: (ast_control_normalization._filter_gradient_tracking_marks) replaced by its
#: receiver ``x``.  Row: the call's SOURCE_SPAN cell.  Fact: (the requires-grad
#: flag -- the literal bool, or None when the argument is not a literal --, the
#: receiver's SOURCE_SPAN cell).  ``requires_grad_`` returns its receiver and
#: only marks gradient ownership (operator_catalog.NON_OPERATOR_PUBLIC_API); a
#: reverse graph selects its differentiation inputs from these marks, as
#: abstract_nn.reverse_program selects ``wrt`` from ``requires_grad`` feeds.
SOURCE_GRADIENT_TRACKING_MARK = declare_page("source_gradient_tracking_mark", (
    RowField("call", K.PAGE_REF),
), tuple)
#: A compiled-region declaration (``src.compiled_regions``): the
#: ``@compiled_region(...)`` marker on a definition, or a module's
#: ``compiled_module(__name__, ...)``.  Row: the marked definition's
#: SOURCE_SPAN cell (the module's own cell for a module compartment).  Fact:
#: ``(name, semantic, kind, consumes, produces, disposition)``, DERIVED from
#: the definition's and the marker's spans.  The marker is a declaration,
#: not code: ingestion records it here and removes it from what is lowered.
SOURCE_COMPILED_REGION = declare_page("source_compiled_region", (
    RowField("definition", K.PAGE_REF),
), tuple)
#: A source identity wash: an authored construct rewritten into an exactly
#: equal one the compiler lowers.  Row: the rewritten construct's SOURCE_SPAN
#: cell.  Fact: (identity name, SOURCE_SPAN cells the identity reads), DERIVED
#: from those cells.  ``tensor_tuple_data_as_list``: ``AbstractTensor.tensor
#: ((a, b), ...)`` -> ``AbstractTensor.tensor([a, b], ...)``; fact cells are
#: (call span, data display span).
#: ``tensor_rect_literal_as_flat_reshape``: ``AbstractTensor.tensor(<R x C
#: constant literal>, ...)`` -> ``AbstractTensor.tensor(<flat>, ...).reshape(R, C)``;
#: fact cells are (call span, nested literal span).
SOURCE_IDENTITY_WASH = declare_page("source_identity_wash", (
    RowField("site", K.PAGE_REF),
), tuple)
SOURCE_EXCEPTION_NORMAL_BINDING = declare_page(
    "source_exception_normal_binding", (
        RowField("read_scope", K.SCOPE),
        RowField("barrier", K.VALUE_ID),
        RowField("producer", K.VALUE_ID),
    ), tuple,
)  # (name, NAME_BINDING, producer, Try, terminating handlers, barrier,
   #  exception_raise, ingestion, wrapper/producer/barrier/terminal activity,
   #  optional returning-handler guard activity, terminal return and flow)
SOURCE_EXCEPTION_NODE = declare_page("source_exception_node", (
    RowField("source", K.PAGE_REF),
), object)  # exact generated ingestion node -> exception conversion
SOURCE_EXCEPTION_OPERATION = declare_page("source_exception_operation", (
    RowField("source", K.PAGE_REF),
), tuple)  # (operation, exception type, message, code, explicit cause identity,
            #  cause argument position, suppress implicit context,
            #  process-operation origin cell, constructor payload: one
            #  (role "arg:i"/"kw:name", operand position, operand identity)
            #  per actual of a raised class called with more than one actual
            #  or with a keyword; () otherwise)
SOURCE_EXCEPTION_GUARD = declare_page("source_exception_guard", (
    RowField("source", K.PAGE_REF),
), tuple)  # (record name, protected, return-flag name or None): exception
            #  ingestion's declared guard If, keyed by its source occurrence
SOURCE_FAILURE_SITE = declare_page("source_failure_site", (
    RowField("source", K.PAGE_REF),
), tuple)  # (operator occurrences, exact lexical (name, value cell) bindings
            #  before the statement, loop occurrences inside the guard,
            #  innermost first, protected guard occurrence)
C_EXCEPTION_OPERATION = declare_page("c_exception_operation", (
    RowField("source", K.PAGE_REF), RowField("function", K.NAME), RowField("result", K.VALUE_ID),
), tuple)  # (semantic operator, input ids, materialization policy)
# The LLVM lane's materialization of the same SSA exception operators, keyed
# and valued exactly as C_EXCEPTION_OPERATION: both lanes link the one
# turing_validation_runtime packet ABI, so the policy vocabulary is shared.
LLVM_EXCEPTION_OPERATION = declare_page("llvm_exception_operation", (
    RowField("source", K.PAGE_REF), RowField("function", K.NAME), RowField("result", K.VALUE_ID),
), tuple)  # (semantic operator, input ids, materialization policy)
FORTRAN_EXCEPTION_OPERATION = declare_page("fortran_exception_operation", (
    RowField("source", K.PAGE_REF), RowField("function", K.NAME), RowField("result", K.VALUE_ID),
), tuple)  # (semantic operator, input ids, packet materialization policy)
C_FAILURE_EXIT = declare_page("c_failure_exit", (
    RowField("site", K.PAGE_REF), RowField("function", K.NAME), RowField("result", K.VALUE_ID),
), tuple)  # (semantic operator, input ids, materialization policy)
C_OPERATOR_SAFETY = declare_page("c_operator_safety", (
    RowField("result", K.PAGE_REF), RowField("function", K.NAME),
), tuple)  # (operator, exact input ids, fundamental failure arms, compile policy)
THREAD_CAPTURE_CONTRACT = declare_page("thread_capture_contract", (
    RowField("capture", K.PAGE_REF),
), tuple)  # (exact element class, source class cells); storage remains shared
THREAD_CAPTURE_COLUMNS = declare_page("thread_capture_columns", (
    RowField("contract", K.PAGE_REF),
), tuple)  # writer-checked physical column dtypes
SSA_THREAD_BODY = declare_page("ssa_thread_body", (
    RowField("body", K.PAGE_REF), RowField("function", K.NAME),
), tuple)  # (source function ref, closure formal ids, entry block)
SSA_THREAD_ACTIVATION = declare_page("ssa_thread_activation", (
    RowField("function", K.NAME), RowField("create", K.VALUE_ID),
), tuple)  # (source activation cell, handle id, argument ids, target body cells)
SSA_THREAD_CONTEXT = declare_page("ssa_thread_context", (
    RowField("activation", K.PAGE_REF), RowField("capture", K.PAGE_REF),
    RowField("function", K.NAME), RowField("worker", K.NAME),
), tuple)  # (parent storage id, worker input id, actual members, formal members, live/unused)
SSA_SYNCHRONIZATION = declare_page("ssa_synchronization", (
    RowField("function", K.NAME), RowField("block", K.NAME), RowField("site", K.INDEX),
), tuple)  # (source contract cell, operator, phase, roles, operand ids, result id)
SYNCHRONIZATION_TOKEN = declare_transform("synchronization_token", 1)
SSA_SYNCHRONIZATION_PROCEDURE = declare_page("ssa_synchronization_procedure", (
    RowField("source", K.PAGE_REF), RowField("function", K.NAME), RowField("entry", K.PAGE_REF),
), tuple)  # (kind, result id, exit block, exact primitive receipts, exact CFG edges)
C_SYNCHRONIZATION_POLICY = declare_page("c_synchronization_policy", (
    RowField("receipt", K.PAGE_REF),
), tuple)  # (intrinsic, C memory order, exact scope, exact semantics, domain)
C_SHELL_SECTION = declare_page("c_shell_section", (
    RowField("entry", K.NAME), RowField("function", K.NAME), RowField("backend", K.NAME),
), tuple)  # explicit approval, accepted geometry, native ABI and emission digest
C_SHELL_SECTION_DEMAND = declare_page("c_shell_section_demand", (
    RowField("entry", K.NAME), RowField("function", K.NAME), RowField("backend", K.NAME),
), tuple)  # explicit selection and exact accepted scalar SSA boundary
C_SHELL_SECTION_BUILD = declare_page("c_shell_section_build", (
    RowField("demand", K.PAGE_REF), RowField("part", K.NAME),
), tuple)  # source, command, destination and optional completed object hash
SSA_DEPLOYMENT_DISCOVERY = declare_page("ssa_deployment_discovery", (
    RowField("function", K.NAME), RowField("header", K.NAME),
), tuple)  # exact counted loop and interprocedural disjoint-store proof
SSA_DEPLOYMENT_OUTLINE = declare_page("ssa_deployment_outline", (
    RowField("function", K.NAME), RowField("region", K.INDEX),
), tuple)  # before/after topology and actual outlined function
C_DEPLOYMENT_POLICY = declare_page("c_deployment_policy", (
    RowField("function", K.NAME), RowField("region", K.INDEX),
), tuple)  # exact strategy/core budget/parked workers; caller also participates
C_THREAD_ACTIVATION = declare_page("c_thread_activation", (
    RowField("activation", K.PAGE_REF),
), tuple)  # (worker symbol, exact formal bindings, joined-lifetime policy)
C_THREAD_EXTENTS = declare_page("c_thread_extents", (
    RowField("activation", K.PAGE_REF),
), tuple)  # (caller, worker, borrowed invocation extent ABI, joined lifetime)
LOCK_BOX_ENTRY = declare_page("lock_box_entry", (
    RowField("mutex_identity", K.PAGE_REF),
), tuple)  # (reentrant or None, execution scope, runtime key, required state columns)
SOURCE_MUTEX_BINDING = declare_page("source_mutex_binding", (
    RowField("read_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), Ref)  # exact lock-box entry; aliases/captures consume the same entry
CLASS_DECLARATION = declare_page("class_declaration", (
    RowField("module", K.SCOPE), RowField("class_identity", K.NAME),
), ClassFact)
# A complete source class with literal slots and ordinary attribute lookup.
# A partial physical record layout cannot establish that an attribute is absent.
SOURCE_CLOSED_ATTRIBUTE_NAMES = declare_page("source_closed_attribute_names", (
    RowField("module", K.SCOPE), RowField("class_identity", K.NAME),
), tuple)
CLASS_SUBTYPE = declare_page("class_subtype", (
    RowField("derived_identity", K.NAME),
    RowField("base_identity", K.NAME),
), tuple)                              # DERIVED(class declarations) or declared builtin topology; CONCORD
CLASS_FIELD_DECLARATION = declare_page("class_field_declaration", (
    RowField("module", K.SCOPE), RowField("class_identity", K.NAME),
    RowField("field", K.NAME),
), FieldFact)
SOURCE_FIELD_FACTORY_RESULT = declare_page("source_field_factory_result", (
    RowField("module", K.SCOPE), RowField("class_identity", K.NAME),
    RowField("field", K.NAME),
), str)
SOURCE_FIELD_ANNOTATION_CLASS = declare_page("source_field_annotation_class", (
    RowField("module", K.SCOPE), RowField("class_identity", K.NAME),
    RowField("field", K.NAME), RowField("spelling", K.NAME),
), tuple)


def source_field_annotation(book: Any, declaration: Ref) -> tuple[str, Ref]:
    """Read the field's annotation or the concorded result of its writers."""
    field = book.page(CLASS_FIELD_DECLARATION).cell(declaration.row, declaration.column)
    if field.annotation:
        return field.annotation, declaration
    result = book.latest_ref(SOURCE_FIELD_FACTORY_RESULT, declaration.row)
    if result is None:
        return "", declaration
    return book.page(result.page).cell(result.row, result.column), result


#: The authored body order of fields in an admitted NamedTuple class.
#: Row is its exact CLASS_DECLARATION cell; fact is (NamedTuple base span,
#: ordered (field name, CLASS_FIELD_DECLARATION cell, AnnAssign span) members).
#: This is a class-schema facet, not a dtype or physical return layout.
SOURCE_NAMED_TUPLE_LAYOUT = declare_page("source_named_tuple_layout", (
    RowField("class_declaration", K.PAGE_REF),
), tuple)
SOURCE_RECORD_VIEW_SCHEMA = declare_page("source_record_view_schema", (
    RowField("module", K.SCOPE), RowField("class_identity", K.NAME),
), tuple)
#: A contract record declared ``template: <constructor>``: the constructor's
#: reduction (the class's SOURCE_RECORD_VIEW_SCHEMA) sized these span fields
#: from its parameters.  Row: the class declaration row ``(module, class)``,
#: the same row as its CLASS_DECLARATION and schema.  Fact:
#: ``(constructor, ((field, parameter, multiplier), ...))`` in field order,
#: DERIVED from the schema cell.  Fields of one record value naming the same
#: ``(parameter, multiplier)`` share one runtime geometry.
PROGRAM_ABI_RECORD_TEMPLATE = declare_page("program_abi_record_template", (
    RowField("module", K.SCOPE), RowField("class_identity", K.NAME),
), tuple)
#: One source value's exact record view after constructor arguments or a
#: returned-record call have specialized the class declaration.  The class
#: schema remains the declaration; this row is the correlational identity of
#: the particular value.  ``(shape scope, value id)`` -> ProgramABI record
#: receipt, REVISE, DERIVED from the value/call edge, the declared field rows,
#: and the exact field-value shape/literal rows.  An optional field may carry
#: ``present: bool`` only when its constructor actual is an exact literal; the
#: payload declaration remains intact because an absent ABI slot still has a
#: typed filler.
SOURCE_VALUE_RECORD_VIEW = declare_page("source_value_record_view", (
    RowField("shape_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), object)
CLASS_METHOD_DECLARATION = declare_page("class_method_declaration", (
    RowField("module", K.SCOPE), RowField("class_identity", K.NAME),
    RowField("method", K.NAME),
), MethodFact)
SOURCE_PROPERTY_READ = declare_page("source_property_read", (
    RowField("read_span", K.PAGE_REF),
), Ref)  # exact getter declaration
#: An admitted getter whose entire executable body reads one declared field
#: of its own receiver. The result is that projection of the caller's object.
SOURCE_PROPERTY_FIELD_PROJECTION = declare_page("source_property_field_projection", (
    RowField("property_read", K.PAGE_REF),
), Ref)
#: The exact conditional record whose selected presence a Boolean test reads.
SELECTED_RECORD_PRESENCE = declare_page("selected_record_presence", (
    RowField("test", K.PAGE_REF),
), Ref)
SOURCE_CALLABLE_ROW_DISPATCH = declare_page("source_callable_row_dispatch", (
    RowField("projection_span", K.PAGE_REF), RowField("tag", K.INDEX),
), tuple)  # (mapping binding, key, tuple position, callable declaration)
SOURCE_STATIC_CLOSURE_ENVIRONMENT = declare_page("source_static_closure_environment", (
    RowField("module", K.SCOPE), RowField("specialization", K.NAME),
), tuple)  # exact source declaration and immutable captured bindings
ANNOTATION_DECLARATION = declare_page("annotation_declaration", (
    RowField("module", K.SCOPE), RowField("owner_qualname", K.NAME),
    RowField("name", K.NAME),
), AnnotationFact)
STATE_MACHINE_DECLARATION = declare_page("state_machine_declaration", (
    RowField("module", K.SCOPE), RowField("class_name", K.NAME),
), StateMachineFact)
SCHEMA_NODE = declare_page("schema_node", (
    RowField("scope", K.SCOPE), RowField("id", K.VALUE_ID),
), bool)
PARAMETER_ANNOTATION = declare_page("parameter_annotation", (
    RowField("module", K.SCOPE), RowField("function_identity", K.NAME),
    RowField("parameter", K.NAME),
), str)
# Lane D, D2.  A free function's authored return annotation, DERIVED from
# its ``returns`` span (the method page above covers class members only).
FUNCTION_RETURN_ANNOTATION = declare_page("function_return_annotation", (
    RowField("module", K.SCOPE), RowField("function_identity", K.NAME),
), str)
METHOD_RETURN_ANNOTATION = declare_page("method_return_annotation", (
    RowField("module", K.SCOPE), RowField("class_identity", K.NAME),
    RowField("method", K.NAME),
), str)
#: One known call of a function, supplied from outside the source (the
#: root-call contract: a harness or host is the caller).  Fact: a tuple of
#: ``(formal, class)`` pairs, the exact Python class of each argument.
#: Novel(CONTRACT_DEMAND): the contract row is the only source.  Mode CONCORD.
ROOT_CALL_RECORD = declare_page("root_call_record", (
    RowField("function_identity", K.NAME), RowField("ordinal", K.INDEX),
), tuple)
#: What the CALLERS of a function pass for one formal.  The compiler takes
#: this inventory itself: every call record (an internal call edge's actual,
#: or a root-call contract row a caller of the entry supplies) that reaches
#: the formal contributes the exact Python class of its argument.  The fact
#: is exactly the classes found -- never wider; an empty inventory is a
#: named refusal at the reader, never a default.  ``selected`` is the one
#: class this lowering's specialized copy of the function is built for
#: (None while the inventory has a single class).  Mode REVISE.
@dataclass(frozen=True)
class CalledInventoryFact:
    classes: tuple          # exact class spellings, sorted, e.g. ("float", "int")
    selected: str | None    # the class this specialized copy lowers
    root: bool = False      # a root-call contract fed it: ingestion may type
                            # the formal from it (internal-edge inventories are
                            # provenance; callsite specialization types those)


#: One internal call edge's actual for one callee formal: the exact class the
#: caller's SOURCE_VALUE_CLASS cell states for the argument.  Derived from
#: that cell.  Mode REVISE.
CALL_EDGE_ACTUAL = declare_page("call_edge_actual", (
    RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
    RowField("formal", K.NAME),
), str)
#: ``called_inventory.post_call_edge_range``: the interval one internal call
#: edge's actual is proven to lie in, ``(caller scope, callsite id, formal)``
#: -> ``(low, high)``.  DERIVED from the actual's ``source_int_range`` (or
#: ``guarded_call_actual_range``) cell.  A callsite-specialized copy minted
#: for that interval reads it as its formal's interval.
CALL_EDGE_INT_RANGE = declare_page("call_edge_int_range", (
    RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
    RowField("formal", K.NAME),
), tuple)
CALLED_INVENTORY = declare_page("called_inventory", (
    RowField("function_identity", K.NAME), RowField("formal", K.NAME),
), CalledInventoryFact)
#: Past the custom-version limit: the class of the first call edge that
#: reached the formal, for which the callee's one generic body is built
#: (``called_inventory.post_call_edge_actual(claim_generic=True)``).  DERIVED
#: from that edge's ``call_edge_actual`` cell; posted once (CONCORD).  An
#: edge of another class gets a fanned copy.
CALLED_GENERIC_CLAIM = declare_page("called_generic_claim", (
    RowField("function_identity", K.NAME), RowField("formal", K.NAME),
), str)
SCALAR_PARAMETER = declare_page("scalar_parameter", (
    RowField("scope", K.SCOPE), RowField("input_id", K.VALUE_ID),
), ValueKind)
FUNCTION_ADDRESS = declare_page("function_address", (
    RowField("qualified_name", K.NAME),
), int)

# Existing pages re-declared with edges (plan 60, table 2.2).  Fact types are
# the objects those pages hold today; ``ast.AST`` is admitted as a fact type.
SOURCE_FIELD_IDENTITY = declare_page("source_field_identity_concordance", (
    RowField("owner_key", K.SCOPE), RowField("attribute", K.NAME),
), object)
#: A class field the class body cannot resolve, settled without cutting a
#: cycle (``_resolve_class_body_field``): later reads do not re-derive it.
#: DERIVED from the spans of the statements that state the field.
SOURCE_FIELD_UNRESOLVED = declare_page("source_field_unresolved_concordance", (
    RowField("owner_key", K.SCOPE), RowField("attribute", K.NAME),
), bool)
#: The class a method's local name holds, recovered from the method's own
#: assignments for a field's value (``_ast_local_constructor_bindings``).
#: Row: the method's (module, qualname, first line) -- a property getter
#: and its setter share a qualified name -- and the local.  DERIVED from the
#: span of the assignment that bound it.
SOURCE_LOCAL_IDENTITY = declare_page("source_local_identity_concordance", (
    RowField("method", K.SCOPE), RowField("local", K.NAME),
), object)
SOURCE_METHOD_IDENTITY = declare_page("source_method_identity_concordance", (
    RowField("source_identity", K.SCOPE), RowField("attribute", K.NAME),
), ast.AST)
#: A method's successful returns read this exact receiver field. This is
#: source pursuit evidence, separate from presence or a native return layout.
SOURCE_METHOD_RETURN_FIELD_IDENTITY = declare_page("source_method_return_field_identity", (
    RowField("module", K.SCOPE), RowField("method", K.NAME),
), Ref)
SOURCE_RECORD_CLASS = declare_page("source_record_class_concordance", (
    RowField("qualified_class_identity", K.SCOPE),
), ast.AST)
#: The definitions the compiler HOLDS: a function or class whose source is in
#: the graph being built, whether the submitted text defines it or pursuit
#: ingested it.  One row per authored identity; the fact is the node kind, and
#: the row is DERIVED from the definition's own ``source_span`` cell, so a
#: held definition is never separable from where it came from.  Pursuit and
#: AST-parent linking ask this page whether an identity is held; they never
#: keep a private table that could disagree with it.
SOURCE_DEFINITION = declare_page("source_definition_concordance", (
    RowField("module", K.SCOPE), RowField("qualname", K.NAME),
), str)
SOURCE_PURSUIT_ACTIVATION = declare_page("source_pursuit_activation_concordance", (
    RowField("module", K.SCOPE), RowField("qualname", K.NAME),
), bool)
CALLABLE_IDENTITY = declare_page("callable_identity_concordance", (
    RowField("numeric_scope", K.SCOPE), RowField("node_id", K.VALUE_ID),
), int)
SOURCE_VALUE_CLASS = declare_page("source_value_class_concordance", (
    RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), tuple)
#: ``_propagate_builtin_int_ranges``: the closed interval a builtin ``int``
#: value is proven to lie in, ``(numeric scope, value id)`` -> ``(low,
#: high)``, CONCORD, DERIVED from the value's ``source_value_class`` cell, its
#: node identity, and the operand range cells the operator rule read.  A
#: value with no proof has no row.  The native width of a Python ``int`` is
#: the narrowest declared layout holding this interval
#: (``dtype_layout.python_int_range_dtype``), exactly as a literal's is.
SOURCE_INT_RANGE = declare_page("source_int_range_concordance", (
    RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), tuple)
#: ``_solve_int_ranges``: the interval a call actual is proven to lie in AT
#: one callsite, ``(numeric scope, callsite id, value id)`` -> ``(low,
#: high)``. Either endpoint may be None when the dominating control proves
#: only one side. A raising guard dominating the call (``if v < 0 or v >
#: U64_MAX: raise``) narrows a value whose own row is wider or absent.
#: CONCORD, DERIVED from the guard constants' range cells, the actual's own
#: range cell when it has one, and the callsite's node identity.  The call
#: edge reads it to convert the actual into a wider formal losing nothing.
GUARDED_CALL_ACTUAL_RANGE = declare_page("guarded_call_actual_range", (
    RowField("numeric_scope", K.SCOPE), RowField("callsite_id", K.VALUE_ID),
    RowField("value_id", K.VALUE_ID),
), tuple)

# ============================================================================
# Step 3: reducer field state and return sites (plan 70, sections 1-3, 6)
# ============================================================================

# -- stages ------------------------------------------------------------------
REDUCER_FIELD_WRITE = declare_stage("reducer_field_write")
REDUCER_FIELD_MERGE = declare_stage("reducer_field_merge")
REDUCER_LOOP_STORAGE_VERSION = declare_stage("reducer_loop_storage_version")
REDUCER_RETURN = declare_stage("reducer_return")
OPERAND_POSITION = declare_stage("operand_position")
CONTROL_SSA = declare_stage("control_ssa")
RECORD_RETURN_VERSION = declare_stage("record_return_version")

# -- transforms --------------------------------------------------------------
RECORD_RETURN_FIELD_CONVERSION = declare_transform("record_return_field_conversion", 1)
OPERAND_APPEND = declare_transform("operand_append", 1)
OPERAND_MOVE = declare_transform("operand_move", 1)
OPERAND_RETIRE = declare_transform("operand_retire", 1)
#: The ``Unresolved`` revision of an operand-position row (a
#: ``lexical_read_binding``) whose operand was moved or retired: it reads as
#: absence and derives from the transition that vacated it.
OPERAND_POSITION_VACATED = declare_reason("operand_position_vacated")
OPERAND_FORK = declare_transform("operand_fork", 1)


# -- facts -------------------------------------------------------------------
class FieldStateKind(Enum):
    OBSERVED = "observed"
    WRITTEN = "written"
    ELEMENT_WRITTEN = "element_written"
    MERGED = "merged"
    ARM_SELECTED = "arm_selected"
    LOOP_EXIT = "loop_exit"


@dataclass(frozen=True)
class FieldState:
    """The field's current value and the effect that last touched it, as
    the CELLS identifying those nodes, never ids (plan 70, section 1.1)."""

    kind: FieldStateKind
    value: Ref
    effect: Ref


class ContainerKind(Enum):
    TUPLE = "tuple"
    LIST = "list"
    VALUE = "value"


# -- pages -------------------------------------------------------------------
REDUCER_FIELD_STATE = declare_page("reducer_field_state", (
    RowField("reduction_scope", K.SCOPE), RowField("receiver", K.VALUE_ID),
    RowField("field", K.NAME),
), FieldState)                         # mode REVISE: each write is a version
#: One straight-line function's final mutation of a formal-owned field on
#: successful implicit exit. One or two keyed writes may contribute; two
#: writes additionally cite the earlier field-state revision and exact
#: assignment-to-assignment activity flow. This is distinct from
#: RETURN_SITE_FIELD_STATE,
#: which records a field only when its receiver is an explicit returned slot.
#: Fact: (formal identity, final field-state cell, function exit activity cell,
#: authored sole assignment source, direct assignment-exit -> function-exit
#: flow edge). CONCORD, DERIVED from those cells and SOURCE_FORMAL_ORDER.
SOURCE_FUNCTION_EXIT_FIELD_STATE = declare_page("source_function_exit_field_state", (
    RowField("function_scope", K.SCOPE), RowField("formal", K.VALUE_ID),
    RowField("field", K.NAME),
), tuple)
#: A class Call has an exact class, declared __init__ method/address and
#: field-exit state, but no receiver actual/formal alias for the newly
#: constructed object. This names that missing constructor effect bridge at
#: the exact caller Call; it does not transfer a field value or class.
SOURCE_CONSTRUCTOR_FIELD_EFFECT_DEMAND = declare_page(
    "source_constructor_field_effect_demand", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
        RowField("initializer_scope", K.SCOPE), RowField("field", K.NAME),
    ), tuple,
)
STATIC_ATTRIBUTE_STATE = declare_page("static_attribute_state", (
    RowField("reduction_scope", K.SCOPE), RowField("receiver_path", K.LABEL),
    RowField("field", K.NAME),
), Ref)                                # mode REVISE
RETURN_SITE_SLOT = declare_page("return_site_slot", (
    RowField("reduction_scope", K.SCOPE), RowField("return_site", K.PAGE_REF),
    RowField("slot", K.INDEX),
), object)                             # Ref | Unresolved; mode CONCORD
RETURN_SITE_CONTAINER = declare_page("return_site_container", (
    RowField("reduction_scope", K.SCOPE), RowField("return_site", K.PAGE_REF),
), ContainerKind)                      # mode CONCORD
RETURN_SITE_FIELD_STATE = declare_page("return_site_field_state", (
    RowField("reduction_scope", K.SCOPE), RowField("return_site", K.PAGE_REF),
    RowField("receiver", K.VALUE_ID), RowField("field", K.NAME),
), object)                             # Ref | Unresolved; mode CONCORD
SSA_FIELD_VERSION = declare_page("ssa_field_version", (
    RowField("function_scope", K.SCOPE), RowField("field_state_cell", K.PAGE_REF),
), object)                             # the SSA value published for a field-state cell
# The arms of a function whose return statements disagree on arity.
#
# Programs: ``-> tuple[int, int] | None`` returning ``None`` or ``n, n + 1``
# (``IdentityPage._resolved``) and ``-> tuple[int, ...]`` returning ``()`` or
# ``(n,)``.  The wrong record was ``function_output_shortfall`` (written,
# never read): the function had no semantic output, so every return became
# its own Phi layout.  The rule now holding: ONE output value, posted here,
# whose row is DERIVED from every arm's return-site container cell and slot
# cells; ``length`` is the arm's slot count (``return None`` is length 0 and
# ``absent``, read from the authored ``None`` constant, never from a name).
class ReturnArmsKind(Enum):
    OPTIONAL_AGGREGATE = "optional_aggregate"
    VARIADIC = "variadic"


@dataclass(frozen=True)
class ReturnArm:
    site: Ref
    container: Ref
    length: int
    absent: bool
    # The arm's return is the function's final top-level statement: control
    # reaches ``function_exit`` from the lexical epilogue, not from a control
    # block, so no control construct stamps this site on its edge.  Declared
    # by the reducer, which walks the function body.
    tail: bool = False


@dataclass(frozen=True)
class ReturnOutputArms:
    kind: ReturnArmsKind
    arms: tuple
    width: int
    member_cells: tuple


RETURN_OUTPUT_ARMS = declare_page("return_output_arms", (
    RowField("reduction_scope", K.SCOPE), RowField("output", K.VALUE_ID),
), ReturnOutputArms)                   # mode CONCORD; Unresolved when unclassified
RETURN_ARMS_UNCLASSIFIED = declare_reason("return_arms_unclassified")
RECORD_RETURN_FIELD_SELECTION = declare_page("record_return_field_selection", (
    RowField("function_scope", K.SCOPE), RowField("return_merge_phi", K.PAGE_REF),
    RowField("field", K.NAME), RowField("position", K.INDEX),
    RowField("predecessor", K.LABEL),
), object)                             # SSA_FIELD_VERSION cell | Unresolved; mode REVISE

# -- reasons (plan 70, sections 1-2 and the twelve of section 6) --------------
ARM_VERSION_MISSING = declare_reason("arm_version_missing")
RETURN_SLOT_NOT_A_VALUE = declare_reason("return_slot_not_a_value")
FIELD_STATE_UNRESOLVED_AT_RETURN = declare_reason("field_state_unresolved_at_return")
LOOP_EXIT_FIELD_STATE_UNMERGED = declare_reason("loop_exit_field_state_unmerged")
FIELD_WRITE_DTYPE_UNPROVEN = declare_reason("field_write_dtype_unproven")

NO_RETURN_FIELD_RECEIPTS = declare_reason("no_return_field_receipts")
PREDECESSOR_BLOCK_EMPTY = declare_reason("predecessor_block_empty")
PREDECESSOR_NOT_A_RETURN_EDGE = declare_reason("predecessor_not_a_return_edge")
SITE_WITHOUT_FIELD_STATE = declare_reason("site_without_field_state")
SITES_DISAGREE_ON_VERSION = declare_reason("sites_disagree_on_version")
VERSION_NOT_UNIQUELY_DEFINED = declare_reason("version_not_uniquely_defined")
VERSION_NOT_CONST_OR_CARRIED_PHI = declare_reason("version_not_const_or_carried_phi")
VERSION_IS_FORMAL_SHAPED_OR_MISTYPED = declare_reason("version_is_formal_shaped_or_mistyped")
INTERVENING_CALL_NOT_READONLY = declare_reason("intervening_call_not_readonly")
INTERVENING_STORE = declare_reason("intervening_store")
VERSION_DOES_NOT_DOMINATE_RETURN = declare_reason("version_does_not_dominate_return")
RECORD_DESCRIPTORS_DIFFER = declare_reason("record_descriptors_differ")

RETURN_VERSION_REASONS: tuple = (
    NO_RETURN_FIELD_RECEIPTS, PREDECESSOR_BLOCK_EMPTY,
    PREDECESSOR_NOT_A_RETURN_EDGE, SITE_WITHOUT_FIELD_STATE,
    SITES_DISAGREE_ON_VERSION, VERSION_NOT_UNIQUELY_DEFINED,
    VERSION_NOT_CONST_OR_CARRIED_PHI, VERSION_IS_FORMAL_SHAPED_OR_MISTYPED,
    INTERVENING_CALL_NOT_READONLY, INTERVENING_STORE,
    VERSION_DOES_NOT_DOMINATE_RETURN, RECORD_DESCRIPTORS_DIFFER,
)

# ============================================================================
# Step 4: planner structure (plan 80, part A) -- owned by the step-4 lane
# ============================================================================

# -- stages ------------------------------------------------------------------
#: ``_propagate_callsite_planner_specializations``, the two copy writers
#: (``_callsite_specialized_shell_type``, ``call_result_descriptor``) and
#: ``propagate_bound_planner_specializations``.
PLANNER_SPECIALIZATION = declare_stage("planner_specialization")
#: ``_propagate_callsite_tensor_specializations``,
#: ``_apply_callsite_tensor_descriptors``, ``publish_call_result_shape``.
PLANNER_TENSOR_SPECIALIZATION = declare_stage("planner_tensor_specialization")
#: ``_fold_callsite_structural_values`` and its closures.
PLANNER_STRUCTURAL_FOLD = declare_stage("planner_structural_fold")
#: ``_alias_projection_to_member``, ``_apply_callsite_aggregate_descriptors``.
PLANNER_PROJECTION_ALIAS = declare_stage("planner_projection_alias")
#: ``_dispatch_metadata_node_classifier``: one ``executable_node`` row per
#: classified node under the planning scope.
PLANNER_DISPATCH_CLASSIFICATION = declare_stage("planner_dispatch_classification")
#: ``_dispatch_subgraph``: regions, members and stores.
PLANNER_REGION_CARVE = declare_stage("planner_region_carve")
#: ``assign_hierarchy_ids``.
PLANNER_HIERARCHY = declare_stage("planner_hierarchy")
#: ``link_process_graph_functions``, ``plan_callsites``.
PLANNER_CALL_BINDING = declare_stage("planner_call_binding")
LOOP_COMPOSER = declare_stage("loop_composer")
LOOP_CONTINUATION_REWIRE = declare_stage("loop_continuation_rewire")
#: The stage a planner pass mints its scopes under (``mint_scope``, N5).
PLANNER_SCOPE = declare_stage("planner_scope")

# -- transforms --------------------------------------------------------------
#: ``IdentityBook.mint_scope``: a ``scope_registry`` row is a root that
#: mints no id (the scope IS the row); arity 0.
MINT_SCOPE = declare_transform("mint_scope", 0)
#: ``materialize_retained_loop_ports.add_port``: the port's ``canonical_value``
#: row, from the ``loop_carried_binding`` cell of the binding it continues.
LOOP_RESULT_PORT = declare_transform("loop_result_port", 1)
LOOP_STATE_PORT = declare_transform("loop_state_port", 1)
#: The loop composer's unrolled-induction constant, from the loop cell.
LOOP_COMPOSER_CONSTANT = declare_transform("loop_composer_constant", 1)
#: ``_synthetic_device_scalar_shell``'s three nodes, from the predicate cell.
SYNTHETIC_DEVICE_SCALAR_PREDICATE = declare_transform(
    "synthetic_device_scalar_predicate", 1,
)
#: ``plan_region_to_ssa_instrs.fresh_like``: an SSA value "like" a result,
#: from the result's ``hierarchy_value`` cell.
FRESH_LIKE = declare_transform("fresh_like", 1)
#: ``_dispatch_subgraph``'s Store node for one region output: its id is the
#: subgraph's local counter, so the row carries no ``NEW``; from the OUTPUT
#: member cell.
DISPATCH_STORE = declare_transform("dispatch_store", 1)

# -- reasons -----------------------------------------------------------------
SPECIALIZATION_DYNAMIC_ARGUMENT = declare_reason("specialization_dynamic_argument")
SPECIALIZATION_CALLSITES_DISAGREE = declare_reason("specialization_callsites_disagree")
SPECIALIZATION_NOT_SOURCE_STATIC = declare_reason("specialization_not_source_static")
#: A call declares the argument a tensor (its ``callsite_argument_role`` row is GRADIENT/OPERAND):
#: the literal belongs to that callsite's copy, never to the shared definition.
SPECIALIZATION_TENSOR_ARGUMENT = declare_reason("specialization_tensor_argument")
FORMAL_LITERAL_CONFLICT = declare_reason("formal_literal_conflict")
FORMAL_SHAPE_CONFLICT = declare_reason("formal_shape_conflict")
DESCRIPTORS_DISAGREE = declare_reason("descriptors_disagree")
#: The fold's IfExp whose test is absent from ``known`` (the truthy
#: ``unresolved`` sentinel used to select ``body``).
PREDICATE_NOT_KNOWN = declare_reason("predicate_not_known")
#: A ``name_binding`` version whose node the planner removed.
BINDING_VERSION_REMOVED = declare_reason("binding_version_removed")
RETURN_SITE_UNREACHABLE = declare_reason("return_site_unreachable")
CALLEE_UNRESOLVED = declare_reason("callee_unresolved")
#: ``place_loop_carried_region_producers.owned_regions``' marker-region
#: fallback.
REGION_OWNERSHIP_UNKNOWN = declare_reason("region_ownership_unknown")
#: A region value whose dtype no record settled when the hierarchy plan was
#: frozen BEFORE callsite planning / actual-to-formal binding / linked-ABI
#: settlement.  The structure is frozen; the type is an outstanding
#: obligation until the strict (post-settlement) freeze settles or refuses it.
REGION_VALUE_DTYPE_AWAITS_SETTLEMENT = declare_reason(
    "region_value_dtype_awaits_settlement"
)
#: An outstanding region-value obligation whose value the structural fold
#: turned into a literal that nothing consumes any more (its consumer was
#: folded or removed with a rejected arm).  No operation reads it as a host
#: scalar, so no dtype is owed; DERIVED from the obligation's cell, the
#: node's identity cell and its ``proven_literal`` cell.
REGION_VALUE_RETIRED_UNCONSUMED = declare_reason(
    "region_value_retired_unconsumed"
)
HIERARCHY_PLAN_FREEZE = declare_stage("hierarchy_plan_freeze")


# -- facts -------------------------------------------------------------------
class SpecializationSource(Enum):
    LITERAL = "literal"
    DEFAULT = "default"
    BOUND = "bound"


@dataclass(frozen=True)
class SpecializationFact:
    """A folded planner literal for one callee formal and how it was
    proven: an authored literal argument, the signature default of an
    omitted argument, or a binding forwarded from the caller."""

    value: Any
    source: SpecializationSource
    #: The scalar dtype the argument was DECLARED with at its callsite
    #: (``one: 'uint32' = 1``), or None when the argument is an undeclared
    #: Python literal.  Program: ``AbstractTensor.atomic_add(words, i, one)``
    #: with ``one: 'uint32' = 1``.  Wrong record: the fact held the value 1
    #: alone, so the callee's folded formal was typed by its Python class
    #: (int64), ``old`` was widened to int64 before the add, and the uint32
    #: store of 0xffffffff + 1 faulted instead of wrapping to 0.  Rule: a
    #: declared literal is two facts about one value; both cross the call.
    dtype: str | None = None

    def __eq__(self, other: object) -> bool:
        # A bound tensor literal (an array, an AbstractTensor) answers ``==``
        # elementwise, and ``bool`` of that refuses: the fixed-point re-post
        # check raised "truth value ... ambiguous" on every tensor binding.
        # Two literals are the same fact when their class, dtype, shape and
        # element bytes agree.
        if not isinstance(other, SpecializationFact):
            return NotImplemented
        return self.source == other.source and self.dtype == other.dtype and (
            literal_identity(self.value) == literal_identity(other.value)
        )

    def __hash__(self) -> int:
        return hash((self.source, self.dtype, literal_identity(self.value)))


def is_array_literal(value: Any) -> bool:
    """An ndarray, or a tensor that exposes its shape and its elements."""

    if isinstance(value, (str, bytes, bool, int, float, complex)):
        return False
    return hasattr(value, "shape") and callable(getattr(value, "tolist", None))


def literal_identity(value: Any) -> Any:
    """``value`` itself, or for an array-like literal a key of its class,
    dtype, shape and element bytes.  A tuple, list, dict or dataclass record
    that holds an array literal is keyed field by field the same way, so a
    record of tensors compares by content instead of by tensor ``==``."""

    key, holds_array = _literal_identity(value, 0)
    return key if holds_array else value


def _literal_identity(value: Any, depth: int) -> tuple[Any, bool]:
    import dataclasses

    if is_array_literal(value):
        import numpy as np

        data = value.tolist() if not isinstance(value, np.ndarray) and hasattr(
            value, "tolist"
        ) else value
        array = np.asarray(data)
        return (
            f"{type(value).__module__}.{type(value).__qualname__}",
            str(getattr(value, "dtype", array.dtype)),
            tuple(int(extent) for extent in array.shape),
            array.tobytes(),
        ), True
    if depth >= 16:
        return value, False
    if isinstance(value, (tuple, list)):
        parts = [_literal_identity(item, depth + 1) for item in value]
        children = tuple(part[0] for part in parts)
    elif isinstance(value, dict):
        parts = [_literal_identity(item, depth + 1) for item in value.values()]
        children = tuple(zip(value.keys(), (part[0] for part in parts)))
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = dataclasses.fields(value)
        parts = [
            _literal_identity(getattr(value, field.name), depth + 1)
            for field in fields
        ]
        children = tuple(
            zip((field.name for field in fields), (part[0] for part in parts))
        )
    elif (
        type(value).__eq__ is object.__eq__
        and isinstance(getattr(value, "__dict__", None), dict)
        and not isinstance(value, type)
        and not callable(value)
        and type(value).__module__ != "builtins"
    ):
        # A plain authored object (``X86TensorReadHead``) compares by
        # identity in Python, and the compiler's own copy of a bound
        # receiver is another object with the same fields.  Holding a
        # tensor, it is keyed by its fields like a record.
        names = sorted(vars(value))
        parts = [
            _literal_identity(vars(value)[name], depth + 1) for name in names
        ]
        children = tuple(zip(names, (part[0] for part in parts)))
    else:
        return value, False
    if not any(part[1] for part in parts):
        return value, False
    kind = f"{type(value).__module__}.{type(value).__qualname__}"
    return (kind, children), True


class ExecutionKind(Enum):
    EXECUTABLE = "executable"
    DISPATCH_METADATA = "dispatch_metadata"


class MetadataRule(Enum):
    """The branch of ``_is_dispatch_metadata_node_impl`` that decided, one
    per ``return`` (or disjunct of the final ``return``) in that function,
    in evaluation order."""

    PRECISION_OPERATOR = "precision_operator"
    PRECISION_SELECTOR = "precision_selector"
    CALL_RESULT_PROJECTION = "call_result_projection"
    RESIDENT_KEYED_FIELD_VIEW = "resident_keyed_field_view"
    BOUND_METHOD = "bound_method"
    CONDITIONAL_RESULT = "conditional_result"
    CATALOGUED_BUILTIN_CALL = "catalogued_builtin_call"
    GROUNDED_TENSOR_PROPERTY = "grounded_tensor_property"
    SCALAR_INTRINSIC = "scalar_intrinsic"
    #: A call through a host-supplied callable slot, or its presence test
    #: (``turing-host-callback-v1``): native work (``EXECUTABLE``).
    HOST_CALLBACK = "host_callback"
    COORDINATOR_SHORT_CIRCUIT = "coordinator_short_circuit"
    LINKED_REFERENCE = "linked_reference"
    STATIC_PYTHON_REFERENCE = "static_python_reference"
    COORDINATOR_NODE_TYPE = "coordinator_node_type"
    METHOD_CALL = "method_call"
    CONTEXTUAL_REQUIREMENT = "contextual_requirement"
    AST_METADATA = "ast_metadata"
    PYTHON_SYNTAX = "python_syntax"
    THREAD_OPERATION = "thread_operation"
    ATTRIBUTE = "attribute"
    PYTHON_ROUTING_INDEX = "python_routing_index"
    PYTHON_SHAPE_INDEX = "python_shape_index"
    RESIDENT_STRING_COMPARISON = "resident_string_comparison"
    COMPARES_NONE = "compares_none"
    NON_NUMERIC_CONSTANT_OPERAND = "non_numeric_constant_operand"
    COORDINATOR_ACCESSOR = "coordinator_accessor"
    COORDINATOR_BOOLEAN_NOT = "coordinator_boolean_not"
    CHAINED_COMPARISON = "chained_comparison"
    LOOP_TARGET_INITIALIZER = "loop_target_initializer"
    NAME_LOAD = "name_load"
    #: No rule fired: ordinary numerical work (``ExecutionKind.EXECUTABLE``).
    NUMERICAL_WORK = "numerical_work"


@dataclass(frozen=True)
class NodeExecution:
    kind: ExecutionKind
    rule: MetadataRule


@dataclass(frozen=True)
class RegionFact:
    schedule_preference: str
    output_count: int
    store_count: int


class MemberRole(Enum):
    INPUT = "input"
    NODE = "node"
    OUTPUT = "output"


class CallResolution(Enum):
    LINKED_PROCESS_GRAPH = "linked_process_graph"
    CONSTRUCTOR = "constructor"
    EXTERNAL = "external"
    #: ``plan_callsites``: a call node whose ``callee_ref`` / ``method_ref``
    #: names a function-table graph shell.
    CALLSITE_SHELL = "callsite_shell"


@dataclass(frozen=True)
class CallBinding:
    callee: int
    resolution: CallResolution


# -- new pages (plan 80, A1.1) ------------------------------------------------
#: Per COPY (design section 7.1): the callee graph's ``lexical_read_scope``,
#: which ``fork_read_scope`` mints fresh for every copy and does not copy
#: these rows into.  Mode REVISE.
PLANNER_SPECIALIZATION_PAGE = declare_page("planner_specialization", (
    RowField("callee_scope", K.SCOPE), RowField("parameter", K.NAME),
), SpecializationFact)
#: Per COPY: the literal a receiver formal's field holds on entry, keyed by
#: the callsite (owner, 2026-11-13: per-geometry kernels).  Row: (the copy's
#: read scope, receiver formal, field); fact: the literal.  CONCORD, DERIVED
#: from the caller's field-state cell current at the call and the caller
#: value cell that proves its literal.  Read by the structural fold at the
#: copy's ``entry_field_read`` reads; part of the copy's numeric scope.
PLANNER_RECEIVER_FIELD_SPECIALIZATION = declare_page(
    "planner_receiver_field_specialization", (
        RowField("callee_scope", K.SCOPE), RowField("formal", K.NAME),
        RowField("field", K.NAME),
    ), object,
)
PLANNER_TENSOR_DESCRIPTOR = declare_page("planner_tensor_descriptor", (
    RowField("callee_scope", K.SCOPE), RowField("parameter", K.NAME),
), dict)                               # mode REVISE
EXECUTABLE_NODE = declare_page("executable_node", (
    RowField("planning_scope", K.SCOPE), RowField("node", K.VALUE_ID),
), NodeExecution)                      # mode CONCORD
DEPLOYMENT_REGION = declare_page("deployment_region", (
    RowField("planning_scope", K.SCOPE), RowField("region", K.INDEX),
), RegionFact)                         # mode CONCORD
DEPLOYMENT_REGION_MEMBER = declare_page("deployment_region_member", (
    RowField("planning_scope", K.SCOPE), RowField("region", K.INDEX),
    RowField("node", K.VALUE_ID),
), MemberRole)                         # mode CONCORD
DISPATCH_STORE_PAGE = declare_page("dispatch_store", (
    RowField("planning_scope", K.SCOPE), RowField("region", K.INDEX),
    RowField("output", K.VALUE_ID),
), int)                                # mode CONCORD; NOVEL(DISPATCH_STORE)
HIERARCHY_VALUE = declare_page("hierarchy_value", (
    RowField("hierarchy_scope", K.SCOPE), RowField("closure", K.INDEX),
    RowField("local", K.VALUE_ID),
), int)                                # mode CONCORD
HIERARCHY_GLOBAL_VALUE = declare_page("hierarchy_global_value", (
    RowField("hierarchy_scope", K.SCOPE), RowField("global", K.VALUE_ID),
), tuple)                              # tuple of member Refs; mode CONCORD
CALL_BINDING = declare_page("call_binding", (
    RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
), CallBinding)                        # CallBinding | Unresolved; CONCORD
#: N5: every scope ``IdentityBook.mint_scope`` mints, NOVEL(MINT_SCOPE, ()).
SCOPE_REGISTRY = declare_page("scope_registry", (
    RowField("label", K.LABEL), RowField("serial", K.INDEX),
), bool)

# -- existing pages re-declared (plan 80, A1.2), shapes as written today ------
#: ``plan_callsites``: (caller identity, callsite) -> (reference, activation
#: mode, recursive unit), DERIVED from the call's ``call_binding`` cell; the
#: recursion unit stays in the fact tuple until ``recursion_table`` is on the
#: book (plan 80, R6).
SOURCE_CALLSITE_ACTIVATION = declare_page(
    "source_callsite_activation_concordance", (
        RowField("caller_identity", K.SCOPE), RowField("callsite", K.VALUE_ID),
    ), tuple,                          # mode CONCORD
)
# The exact function-table address passed as a thread dispatch target.  The
# callsite row derives from the call node, its target operand, and the held
# function address; control and SSA consume this fact rather than re-reading
# a graph attribute or interpreting an untyped machine-word value.
SOURCE_DISPATCH_TARGET = declare_page("source_dispatch_target", (
    RowField("caller_scope", K.SCOPE), RowField("callsite", K.VALUE_ID),
), int)
#: ``("proven", value, caller)`` or ``Unresolved(FORMAL_LITERAL_CONFLICT)``.
FORMAL_LITERAL = declare_page("formal_literal", (
    RowField("function", K.NAME), RowField("parameter", K.NAME),
), tuple)                              # mode REVISE
#: ``("proven", extents, dtype, caller)`` or ``Unresolved(FORMAL_SHAPE_CONFLICT)``.
FORMAL_SHAPE = declare_page("formal_shape", (
    RowField("function", K.NAME), RowField("parameter", K.NAME),
), tuple)                              # mode REVISE
LOOP_CARRIED_BINDING = declare_page("loop_carried_binding", (
    RowField("read_scope", K.SCOPE), RowField("loop", K.VALUE_ID),
    RowField("updated", K.VALUE_ID), RowField("initial", K.VALUE_ID),
), tuple)                              # binding names; mode CONCORD
#: An IndexedStore/Phi version reaches the same initial storage through
#: every control arm.  Row: the loop and its initial/updated identity cells.
#: Fact: ordered (node cell, kind, role/child-cell edges) proof tree.  This
#: excludes only a redundant *value* carry; the store effects remain live.
LOOP_STORAGE_VERSION = declare_page("loop_storage_version", (
    RowField("loop", K.PAGE_REF), RowField("initial", K.PAGE_REF),
    RowField("updated", K.PAGE_REF),
), tuple)
#: Fact: the region ordinals this loop owns (the read view the placement
#: pass consumes; plan 80 A1.2 names the ``deployment_region`` cells as the
#: fact -- those rows live under the planning scope, which this writer
#: reaches through ``graph.G.graph["planning_scope"]`` when it exists).
LOOP_REGION_MEMBERSHIP = declare_page("loop_region_membership", (
    RowField("read_scope", K.SCOPE), RowField("loop", K.VALUE_ID),
), tuple)                              # mode REVISE
#: Fact: the dtype a hierarchy-plan freeze settled for a region value, or
#: ``Unresolved(REGION_VALUE_DTYPE_AWAITS_SETTLEMENT)`` while the freeze was
#: non-terminal and nothing had settled it.  Mode REVISE.
PLAN_REGION_VALUE_DTYPE = declare_page("plan_region_value_dtype", (
    RowField("read_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), str)                                # str | Unresolved; mode REVISE
LOOP_RESULT_PORT_BINDING = declare_page("loop_result_port_binding", (
    RowField("read_scope", K.SCOPE), RowField("port", K.VALUE_ID),
), str)                                # mode CONCORD
LOOP_CONTINUATION_REWIRE_PAGE = declare_page("loop_continuation_rewire_concordance", (
    RowField("read_scope", K.SCOPE), RowField("consumer", K.VALUE_ID),
    RowField("role", K.LABEL), RowField("ordinal", K.INDEX),
), tuple)                              # (old, new, binding); mode REVISE
PROVEN_LITERAL = declare_page("proven_literal", (
    RowField("function", K.NAME), RowField("value", K.VALUE_ID),
), object)                             # mode REVISE
#: One member of an aggregate call's return, per caller COPY (its
#: ``lexical_read_scope``): the member's descriptor receipt.  Written by
#: ``_publish_callsite_return_members`` DERIVED from the callee return
#: value's cells, and by the structural fold's re-derivation of the same
#: member DERIVED from the member's own shape cells.  A changed fact with no
#: changed source is the two writers disagreeing: the book refuses it.
#: Mode REVISE.
CALLSITE_RETURN_MEMBER = declare_page("callsite_return_member", (
    RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
    RowField("index", K.INDEX), RowField("member", K.VALUE_ID),
), object)
SOURCE_GLYPH_SEQUENCE = declare_page("source_glyph_sequence", (
    RowField("source_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), SourceGlyphSequence)
SOURCE_AGGREGATE_LAYOUT = declare_page("source_aggregate_layout", (
    RowField("source_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), SourceAggregateLayout)
#: Ordered key literals and the source key/value cells at a dict display's birth.
SOURCE_MAPPING_DISPLAY_ROWS = declare_page("source_mapping_display_rows", (
    RowField("scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), tuple)
#: A positional display owns each of these private dictionary births.
#: The ordered row cells, column dtypes and stride authorize a child pool.
SOURCE_OWNED_KEYED_CHILD_LAYOUT = declare_page("source_owned_keyed_child_layout", (
    RowField("scope", K.SCOPE), RowField("list", K.VALUE_ID),
), tuple)
#: A source read of an aggregate result follows the member's existing
#: identity. This is evidence about the value, not a new storage allocation.
SOURCE_AGGREGATE_VALUE_ORIGIN = declare_page("source_aggregate_value_origin", (
    RowField("read_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), Ref)
SOURCE_CLOSED_AGGREGATE_LENGTHS = declare_page("source_closed_aggregate_lengths", (
    RowField("source_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), SourceClosedAggregateLengths)  # derived arm-length domain; no runtime layout claim
SOURCE_CLOSED_CLASS_ALTERNATIVES = declare_page("source_closed_class_alternatives", (
    RowField("source_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), SourceClosedClassAlternatives)  # closed semantic arm classes, no native ABI
SOURCE_CLASS_UNION_NATIVE_GAP = declare_page("source_class_union_native_gap", (
    RowField("copy_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), SourceClassUnionNativeGap)  # exact constructor arms lack native layout
LOOP_NATIVE_SCALAR_UNION_GAP = declare_page("loop_native_scalar_union_gap", (
    RowField("copy_scope", K.SCOPE), RowField("loop", K.VALUE_ID),
    RowField("updated", K.VALUE_ID), RowField("initial", K.VALUE_ID),
), LoopNativeScalarUnionGap)  # exact scalar arms lack header/exit projection
SOURCE_PAGE_FACT_CLASS = declare_page("source_page_fact_class", (
    RowField("module", K.SCOPE), RowField("page_name", K.NAME),
), SourcePageFactClass)
SOURCE_ENUM_GLYPH_TABLE = declare_page("source_enum_glyph_table", (
    RowField("module", K.SCOPE), RowField("enum_identity", K.NAME),
), SourceEnumGlyphTable)
#: Exact compile vocabulary admitted from the shared StringTable.  The entry
#: page is the ingestion authority; the resident vocabulary page is a derived
#: ordered `(token, ordinal, glyph)` table used by ordinary keyed sequence
#: lookup.  Ordinal -1 stores the word length.
STRING_TABLE_INGESTION = declare_transform("string_table_ingestion", 0)
STRING_TABLE_ENTRY = declare_page("string_table_entry", (
    # A content token is a reversible vocabulary label, not a graph/SSA
    # value identity.  It may numerically equal any signed i64 and must never
    # participate in value-id canonical relabel or producer accounting.
    RowField("token", K.LABEL),
), str)
STRING_GLYPH_VOCABULARY = declare_page("string_glyph_vocabulary", (
    RowField("function_scope", K.SCOPE), RowField("sequence", K.VALUE_ID),
), tuple)
#: The vocabulary's sequence id is minted by the book: a NOVEL
#: ``string_glyph_vocabulary`` row on ``(source scope, NEW)`` whose operand
#: is the cell the table was built from (the Enum's source glyph table; for
#: string tokens, one ``cell_set`` of every ``string_table_entry`` cell and
#: every recipe cell the vocabulary serves).  A direct mint left the id with
#: no mint edge, which the SSA composition audit lists as
#: ``unsourced-identity`` against the function that declares the table.
STRING_GLYPH_VOCABULARY_MINT = declare_transform(
    "string_glyph_vocabulary_mint", 1,
)
#: One step of a resident glyph sequence's composition (its clear or one
#: extend), a row of its own so each control-program mutation block has its
#: own owner cell.  Fact ``(operator, argument value ids, argument kind)``,
#: DERIVED from the ``source_glyph_sequence`` recipe cell.  Mode REVISE.
GLYPH_SEQUENCE_STEP = declare_page("glyph_sequence_step", (
    RowField("source_scope", K.SCOPE), RowField("sequence", K.VALUE_ID),
    RowField("step", K.INDEX),
), tuple)
SOURCE_OPTIONAL_GLYPH_CARRY = declare_page("source_optional_glyph_carry", (
    RowField("source_scope", K.SCOPE), RowField("merged", K.VALUE_ID),
), SourceOptionalGlyphCarry)
SOURCE_SORT_CONTRACT = declare_page("source_sort_contract", (
    RowField("source_scope", K.SCOPE),
    RowField("call_value_id", K.VALUE_ID),
), SourceSortContract)
SOURCE_LITERAL_VALUE = declare_page("source_literal_value", (
    RowField("source_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), object)
SOURCE_TENSOR_SHAPE_DIMENSION = declare_page("source_tensor_shape_dimension", (
    RowField("read_scope", K.SCOPE), RowField("projection", K.VALUE_ID),
), tuple)  # (receiver Ref, shape-attribute Ref, index Ref, proved axis)
SOURCE_SEQUENCE_MUTATION = declare_page(
    "source_sequence_mutation_concordance", (
        RowField("source_scope", K.SCOPE),
        RowField("call_value_id", K.VALUE_ID),
    ), tuple,
)
@dataclass(frozen=True)
class SourcePrivateDynamicSequence:
    """An exact fresh mutable constructor whose rows are grown."""

    constructor_cell: Ref
    operand_cell: Ref
    static_use_cell: Ref
    static_definition_cell: Ref
    class_cell: Ref
    mutation_cell: Ref
    snapshot_cell: Ref | None = None


SOURCE_PRIVATE_DYNAMIC_SEQUENCE = declare_page(
    "source_private_dynamic_sequence", (
        RowField("source_scope", K.SCOPE),
        RowField("sequence_value_id", K.VALUE_ID),
    ), SourcePrivateDynamicSequence,
)
@dataclass(frozen=True)
class SourceSequenceConstructorSnapshot:
    """A mutable constructor owns a copy of its exact sequence argument."""

    destination_cell: Ref
    source_cell: Ref
    operand_cell: Ref
    destination_class_cell: Ref
    source_class_cell: Ref


SOURCE_SEQUENCE_CONSTRUCTOR_SNAPSHOT = declare_page(
    "source_sequence_constructor_snapshot", (
        RowField("source_scope", K.SCOPE),
        RowField("destination_value_id", K.VALUE_ID),
    ), SourceSequenceConstructorSnapshot,
)
@dataclass(frozen=True)
class SourceSequenceCapacityBound:
    """A fresh bytes slice needs no more rows than its exact source."""

    destination_cell: Ref
    source_cell: Ref
    operand_cell: Ref
    source_class_cell: Ref


SOURCE_SEQUENCE_CAPACITY_BOUND = declare_page(
    "source_sequence_capacity_bound", (
        RowField("source_scope", K.SCOPE),
        RowField("destination_value_id", K.VALUE_ID),
    ), SourceSequenceCapacityBound,
)


@dataclass(frozen=True)
class PublicSourceEntry:
    """An authored pursuit root selected at the actual public export boundary."""

    lowered_source_cell: Ref
    function_address_cell: Ref
    source_definition_cell: Ref
    activation_cell: Ref
    root_demand_cell: Ref


PUBLIC_SOURCE_ENTRY = declare_page(
    "public_source_entry", (RowField("function", K.NAME),), PublicSourceEntry,
)


@dataclass(frozen=True)
class SourceFieldSequenceElement:
    """One declared field annotation bound to exact admitted builtin symbols."""

    annotation_cell: Ref
    module_cell: Ref
    field_occurrence_cell: Ref
    container_cell: Ref
    element_cell: Ref
    rebound_names: tuple[str, ...]


SOURCE_FIELD_SEQUENCE_ELEMENT = declare_page(
    "source_field_sequence_element", (
        RowField("field_declaration", K.PAGE_REF),
    ), SourceFieldSequenceElement,
)


@dataclass(frozen=True)
class RecordOwnedReturnProjection:
    """Exact source-to-public mapping and native transfer instruction witnesses.

    Member order is columns, length, capacity, optional status, then owner.
    Status is a mapped private frame cell, not a surviving public ABI port.
    This record must be checked against the actual IR and source receipts;
    its presence alone is never a permission to transfer ownership.
    """

    entry_cell: Ref
    source_record_id: int
    field_name: str
    source_sequence_id: int
    source_owner_id: int
    source_return_slot_cell: Ref
    source_constructor_operands_cell: Ref
    source_cell: Ref
    source_descriptor_cell: Ref
    source_record_cell: Ref
    source_return_layout_cell: Ref
    element_declaration_cell: Ref
    element_binding_cell: Ref
    element_class_cell: Ref
    public_descriptor_cell: Ref
    public_record_cell: Ref
    public_return_layout_cell: Ref
    member_pairs: tuple[tuple[Ref, Ref], ...]
    snapshot_cells: tuple[Ref, ...]
    null_cell: Ref
    block_geometry_cell: Ref
    terminal_lifetime_cells: tuple[Ref, ...]
    writer_cells: tuple[Ref, ...]


RECORD_OWNED_RETURN_PROJECTION_VALUE = declare_transform(
    "record_owned_return_projection_value", 1,
)


RECORD_OWNED_RETURN_PROJECTION = declare_page(
    "record_owned_return_projection", (
        RowField("function", K.NAME),
        RowField("public_sequence_id", K.VALUE_ID),
    ), RecordOwnedReturnProjection,
)


@dataclass(frozen=True)
class SourceOwnedSequenceReturn:
    """An authored bytes concat returned from its exact source slot."""

    result_cell: Ref
    return_slot_cell: Ref
    operand_cells: tuple[Ref, ...]
    class_cells: tuple[Ref, ...]


SOURCE_OWNED_SEQUENCE_RETURN = declare_page(
    "source_owned_sequence_return", (
        RowField("source_scope", K.SCOPE),
        RowField("result_value_id", K.VALUE_ID),
    ), SourceOwnedSequenceReturn,
)


@dataclass(frozen=True)
class LocalBytearrayReturn:
    """A sole exported bytes(local) result over an append-only, newly owned bytearray."""
    entry_cell: Ref
    lifetime_cell: Ref
    descriptor_cell: Ref
    owner_cell: Ref
    return_slot: Ref
    materialization: Ref
    source_uses: tuple[Ref, ...]
    writer_cells: tuple[Ref, ...]


LOCAL_BYTEARRAY_RETURN = declare_page(
    "local_bytearray_return", (RowField("function", K.NAME), RowField("sequence_id", K.VALUE_ID)),
    LocalBytearrayReturn,
)


@dataclass(frozen=True)
class ForwardedLocalBytesReturn:
    """An authored caller returns its child's complete owned bytes frame."""
    entry_cell: Ref
    call_record: Ref
    call_identity: Ref
    return_slot: Ref
    callee_evidence: tuple[Ref, ...]
    frame_members: tuple[Ref, ...]
    descriptor_cell: Ref
    owner_cell: Ref


FORWARDED_LOCAL_BYTES_RETURN = declare_page(
    "forwarded_local_bytes_return", (RowField("function", K.NAME), RowField("sequence_id", K.VALUE_ID)),
    ForwardedLocalBytesReturn,
)


@dataclass(frozen=True)
class PublicOwnedSequenceReturn:
    """The owned source return's native descriptor and owner cell."""

    source_cell: Ref
    descriptor_cell: Ref
    owner_cell: Ref


PUBLIC_OWNED_SEQUENCE_RETURN = declare_page(
    "public_owned_sequence_return", (
        RowField("function", K.NAME),
        RowField("sequence_id", K.VALUE_ID),
    ), PublicOwnedSequenceReturn,
)
#: Keyed by the deciding graph's own read scope (minted per callsite copy),
#: not its function name: ``offsets(2, 3)`` and ``offsets(1, 3)`` decide the
#: same If oppositely, and one name row let each copy read the other's arm
#: ("node 7 is resident in the rejected orelse", pre-existing 2026-11-13).
SOURCE_CONTROL_SPECIALIZATION = declare_page(
    "source_control_specialization_concordance", (
        RowField("read_scope", K.SCOPE), RowField("control", K.VALUE_ID),
    ), dict,                           # dict | Unresolved(PREDICATE_NOT_KNOWN)
)
STRUCTURAL_SPECIALIZATION_FIXED_POINT = declare_page(
    "structural_specialization_fixed_point", (
        RowField("invocation", K.SCOPE), RowField("round", K.INDEX),
    ), tuple,                          # (digest, changed, mutations); REVISE
)
#: A compile policy the work contract declares and a pass reads
#: (``work_contract.WorkContract``): one root row per policy name, its fact
#: the chosen value, NOVEL(POLICY_DECLARATION, ()) at the stage that reads
#: it.  CONCORD: a different value arriving later in the same compile is a
#: disagreement the book refuses.
POLICY_DECLARATION = declare_transform("policy_declaration", 0)
#: ``lower_ast_source_to_ssa`` itself: the compile-level choices its caller
#: made (``progress_bars``), declared before any pass runs.
COMPILE_ENTRY = declare_stage("compile_entry")
COMPILE_POLICY = declare_page("compile_policy", (
    RowField("policy", K.NAME),
), str)
#: ``memory_regulation.MemoryRegulator``: a stage boundary found the
#: process resident set above the work contract's ``memory_budget_bytes`` and
#: released one recomputable item to bring it down.  One row per release,
#: keyed (the stage boundary's label, the compile's release ordinal); the
#: fact states the item, the resident set before and after, the budget and
#: how many entries the item let go.  DERIVED from the ``compile_policy``
#: ``memory_budget_bytes`` cell, which is declared when the first release
#: reads it -- so a compile that never exceeds its budget posts nothing and
#: its book is the unregulated compile's book.
MEMORY_REGULATION = declare_stage("memory_regulation")


@dataclass(frozen=True)
class MemoryRelease:
    item: str
    rss_before_bytes: int
    rss_after_bytes: int
    budget_bytes: int
    released: int


MEMORY_RELEASE_RECEIPT = declare_page("memory_release_receipt", (
    RowField("compile_stage", K.NAME), RowField("ordinal", K.INDEX),
), MemoryRelease)


@dataclass(frozen=True)
class GraphWorkPublication:
    """A sealed dependency snapshot accepted by the region's coordinator."""

    snapshot_digest: str
    schedule_preference: str
    nodes: int
    edges: int
    provider: str
    admission_limit: int
    read_scope: tuple | None


GRAPH_WORK_PUBLICATION = declare_page("graph_work_publication", (
    RowField("planning_scope", K.SCOPE), RowField("region", K.INDEX),
), GraphWorkPublication)


@dataclass(frozen=True)
class PageSpill:
    action: str                     # disk spill/reload/refuse or RAM compression
    page: str
    #: What moved: "page" (the page's own cells/stamps/indexes) and/or the
    #: name of a private edge page whose rows are OWNED by ``page``
    #: (``concordance_edge``/``concordance_dependents`` rows whose target /
    #: source cell is on ``page``, ``concordance_mint``, ``concordance_unsourced``).
    parts: tuple
    #: Byte offset of the first part's segment in the book's spill file.
    segment_offset: int
    segment_offsets: tuple
    stored_bytes: int               # compressed bytes in the spill file
    raw_bytes: int                  # uncompressed bytes (the pickle stream)
    cells: int
    rows: int
    #: "policy" | "budget" | "explicit" for a spill; why the page was read
    #: for a reload ("access", "edges_into", "post", ...); the reason for a
    #: refusal.
    trigger: str
    boundary: str                   # the stage-boundary label ("" if none)
    storage: str = "disk"           # "ram": no segment/file; tile-local reads


#: ``identity_spill`` (cold-page spill): the book wrote a page that no later
#: stage reads out to its spill file and dropped it from RAM (``spill``), read
#: it back because something asked for it (``reload``), or declined to drop it
#: (``refuse``: the page's tables are held by a reader, or its facts do not
#: serialise).  One row per event, keyed (page name, the book's receipt
#: ordinal).  DERIVED from the ``compile_policy`` cell that licensed the
#: spill -- ``spill_cold_pages`` (the work contract's explicit policy) or
#: ``memory_budget_bytes`` (a stage boundary over budget) -- declared when
#: the first spill needs it, so a compile that never spills posts nothing; a
#: ``reload`` is also derived from the page's latest ``spill`` receipt.  The
#: pages a spill concerns are never spilled themselves (this page, the
#: policy page, the private edge pages' rows OF those pages).
PAGE_SPILL_RECEIPT = declare_page("page_spill_receipt", (
    RowField("page", K.NAME), RowField("ordinal", K.INDEX),
), PageSpill)
#: The ``compile_policy`` row naming the work contract's explicit policy.
SPILL_COLD_PAGES_POLICY = ("spill_cold_pages",)

#: ``_propagate_callsite_tensor_specializations``: per callsite per
#: fixed-point round, whether the callee return descriptors were derived on
#: this callsite's own callee copy -- ``("computed", signature digest)``,
#: DERIVED from the ``compile_policy`` cell -- or read from the first
#: same-signature callsite of the round -- ``("reused", digest)``, DERIVED
#: from the policy cell and that callsite's row.  CONCORD, one row per round.
#: Caller and callee are the shape scopes of the COPIES (two specializations
#: of one caller are two callers).
CALLSITE_DESCRIPTOR_REUSE = declare_page("callsite_descriptor_reuse", (
    RowField("caller", K.SCOPE), RowField("callee", K.SCOPE),
    RowField("call", K.VALUE_ID), RowField("round", K.INDEX),
), tuple)
#: ``_returned_aggregate_call_cell``: a call whose authored tuple result its
#: caller returns unchanged, so callsite specialization publishes the call's
#: members (the caller's output carries the callee's member identities).
#: Fact: (callee name, "tuple", call identity cell, callee return-site
#: container cells); DERIVED from those cells.
RETURNED_AGGREGATE_CALL = declare_page("returned_aggregate_call", (
    RowField("caller", K.SCOPE), RowField("call", K.VALUE_ID),
), tuple)

# ============================================================================
# Step 5: control SSA builder (plan 80, part B) -- owned by the step-5 lane
# ============================================================================

# -- stages ------------------------------------------------------------------
CONTROL_SSA_ENTRY = declare_stage("control_ssa_entry")
CONTROL_SSA_CONDITIONAL = declare_stage("control_ssa_conditional")
CONTROL_SSA_LOOP = declare_stage("control_ssa_loop")
CONTROL_SSA_REGION = declare_stage("control_ssa_region")
CONTROL_SSA_FINISH = declare_stage("control_ssa_finish")
#: ``javascript_source_ingestion``: the ``ssa_value``/``ssa_block`` rows of a
#: JavaScript function lowered from its interpreter region.
JAVASCRIPT_SSA_LOWERING = declare_stage("javascript_ssa_lowering")
UNION_INJECTION = declare_stage("union_injection")
UNION_PROJECTION = declare_stage("union_projection")
REDUCER_READ = declare_stage("reducer_read")

# -- transforms (what a ``fresh_value`` mint did to its operand) --------------
# Plan 80 B1 names the Phi, predicate and expression transforms variadic.
# The api's ``Transform.arity`` is fixed, so every transform below takes ONE
# operand cell; a mint made from several cells first posts one ``CELL_SET``
# row DERIVED from all of them and names that row as its operand, so the
# sources are reachable through one more edge, never lost.
CONTROL_CONST = declare_transform("control_const", 1)
CONTROL_PREDICATE = declare_transform("control_predicate", 1)
CONTROL_EXPRESSION = declare_transform("control_expression", 1)
CONTROL_CAST = declare_transform("control_cast", 1)
PHI_CONDITIONAL = declare_transform("phi_conditional", 1)
PHI_LOOP_HEADER = declare_transform("phi_loop_header", 1)
PHI_LOOP_EXIT = declare_transform("phi_loop_exit", 1)
PHI_RETURN_MERGE = declare_transform("phi_return_merge", 1)
LOAD = declare_transform("load", 1)
ADDRESS = declare_transform("address", 1)
SEQUENCE_LENGTH_CELL = declare_transform("sequence_length_cell", 1)
DESCRIPTOR_CELL = declare_transform("descriptor_cell", 1)
REGION_CALL_RESULT = declare_transform("region_call_result", 1)
VERSIONED_WRITE = declare_transform("versioned_write", 1)
LOOP_RESULT_VERSION = declare_transform("loop_result_version", 1)
REGION_FORMAL_SPLIT = declare_transform("region_formal_split", 1)
FIELD_SLOT_ACCESS = declare_transform("field_slot_access", 1)
TABLE_LOOKUP = declare_transform("table_lookup", 1)
ROW_COLUMN_PROJECTION = declare_transform("row_column_projection", 1)
#: The one root row a control lowering posts for itself (a Novel post with
#: no NEW mints nothing and writes only its origin edge, as ``source_span``
#: roots do).  A mint whose operand cell the builder cannot name (a literal
#: with no identity cell, a function the reducer never saw) names this root,
#: so the mint page still shows what made it and from where.
CONTROL_FUNCTION_ROOT = declare_transform("control_function_root", 0)
#: ``fork_read_scope``: the forked scope's ``SCOPE_ORIGIN`` row.
FORK_READ_SCOPE = declare_transform("fork_read_scope", 1)

#: Pages of a read scope whose rows are keyed by a node at ``row[1]`` (the
#: consumer of an operand position, or the node's own value id).  A forked
#: scope of a proper induced subgraph carries these pages' rows for its own
#: nodes only (``ScopeProjection``).  Every page not named here is not keyed
#: by node (``name_binding`` by name, ``return_site_*`` by return-site cell,
#: ``reducer_field_state`` by receiver, ...) and is carried whole.
READ_SCOPE_NODE_KEYED_PAGES = (
    "source_control_operator",
    "source_resource_control",
    "source_loop_control_work",
    "source_loop_exit_read",
    "source_loop_site_view",
    "process_graph_operands",
    "identity_transition",
    "lexical_read_binding",
    "consumer_operand",
    "loop_continuation_rewire_concordance",
    "canonical_value",
    "ingestion_value",
    "source_aggregate_layout",
    "source_tensor_shape_dimension",
)

# -- reasons -----------------------------------------------------------------
#: A read, under a forked read scope, of a row keyed by a node the scope's
#: declared projection does not hold (``ScopeProjection``): the
#: ``Unresolved`` row posted where the read was made.
ROW_PROJECTED_OUT_OF_SCOPE = declare_reason("row_projected_out_of_scope")
NO_PRODUCER_AT_USE = declare_reason("no_producer_at_use")
NAME_ARM_VERSION_MISSING = declare_reason("name_arm_version_missing")
WHILE_TEST_NO_READ_EXPRESSION = declare_reason("while_test_no_read_expression")
REGION_FEED_NO_OPERAND_ROW = declare_reason("region_feed_no_operand_row")
CARRIED_ENTRY_NOT_ATTRIBUTED = declare_reason("carried_entry_not_attributed")
RETURN_SLOT_UNRESOLVED_ON_EDGE = declare_reason("return_slot_unresolved_on_edge")
BINDING_WITHDRAWN = declare_reason("binding_withdrawn")
NO_OPERAND_POSITION_SCOPE = declare_reason("no_operand_position_scope")
#: An SSA value whose id IS a graph id (``_value_from_meta``) in a function
#: whose graph has no ``canonical_value`` row for that id.
GRAPH_ID_WITHOUT_CANONICAL_CELL = declare_reason("graph_id_without_canonical_cell")


# -- facts -------------------------------------------------------------------
class SSAValueOrigin(Enum):
    MINTED = "minted"
    ADOPTED_GRAPH_ID = "adopted_graph_id"


class _PhysicalSentinel:
    """A named marker for the ``physical=`` keyword; pickles by module name."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return self._name

    def __reduce__(self) -> str:
        return self._name


#: ``physical=`` default: keep the recorded physical fields untouched.
KEEP_PHYSICAL = _PhysicalSentinel("KEEP_PHYSICAL")
#: ``physical=`` explicit erasure of every recorded physical field.
REVOKE_PHYSICAL = _PhysicalSentinel("REVOKE_PHYSICAL")

SSA_VALUE_PHYSICAL_STORAGES = frozenset({
    "scalar", "span", "reference", "record", "sequence", "table", "keyed",
})
#: ``keyed``/``table`` are ProgramABI access policies over descriptor-backed
#: resident ``sequence`` storage.  The SSA row keeps the declared policy; a
#: ValueTypeABI arm states only the physical kind.  This is the one place that
#: maps one to the other (``_physical_type_arms`` and the physical view both
#: read it).
POLICY_PHYSICAL_KIND = {"keyed": "sequence", "table": "sequence"}
SSA_VALUE_PHYSICAL_FIELDS = (
    "physical_dtype", "storage", "rank", "arena", "device",
)


@dataclass(frozen=True)
class SSAValueFact:
    """One SSA value's identity facts.  ``dtype``/``shape``/``origin`` are the
    semantic record; the defaulted fields after ``origin`` are the value's
    PHYSICAL representation (absent until a producer posts them).  Old
    pickles restore ``__dict__`` without the physical keys; the class
    defaults supply them."""

    dtype: Any
    shape: tuple
    origin: SSAValueOrigin
    physical_dtype: str | None = None
    storage: str | None = None
    rank: int | None = None
    arena: bool = False
    device: Any = None

    def __post_init__(self) -> None:
        if (self.storage is not None
                and self.storage not in SSA_VALUE_PHYSICAL_STORAGES):
            raise ValueError(
                "SSA value fact has no native physical storage kind: "
                f"{self.storage!r}"
            )


def rebuilt_ssa_value_fact(
    recorded: Any, dtype: Any, shape: Any, origin: Any,
    physical: Any = KEEP_PHYSICAL,
) -> SSAValueFact:
    """The fact a REVISE posts for a value whose row already records
    ``recorded``.  Rule: a rebuilt fact carries its physical fields forward
    (``physical`` defaults to KEEP_PHYSICAL); a mint declares them.
    ``physical`` may be an SSAValueFact (its physical fields), a mapping of
    physical fields, or REVOKE_PHYSICAL.  Erasing a declared
    ``physical_dtype`` takes REVOKE_PHYSICAL."""
    from dataclasses import replace
    from .identity_concordance import ConcordanceRefusal

    shape = tuple(shape or ())
    if isinstance(recorded, SSAValueFact):
        fact = replace(recorded, dtype=dtype, shape=shape, origin=origin)
    else:
        fact = SSAValueFact(dtype, shape, origin)
    if physical is KEEP_PHYSICAL:
        return fact
    if physical is REVOKE_PHYSICAL:
        return replace(
            fact, physical_dtype=None, storage=None, rank=None,
            arena=False, device=None,
        )
    if isinstance(physical, SSAValueFact):
        fields = {n: getattr(physical, n) for n in SSA_VALUE_PHYSICAL_FIELDS}
    else:
        fields = dict(physical)
        unknown = set(fields) - set(SSA_VALUE_PHYSICAL_FIELDS)
        if unknown:
            raise ConcordanceRefusal(
                f"SSA physical fields not declared: {sorted(unknown)!r}"
            )
        fields = {**{n: getattr(fact, n) for n in SSA_VALUE_PHYSICAL_FIELDS},
                  **fields}
    if fact.physical_dtype is not None and fields["physical_dtype"] is None:
        raise ConcordanceRefusal(
            f"SSA physical_dtype {fact.physical_dtype!r} cannot be erased "
            "without REVOKE_PHYSICAL"
        )
    return replace(fact, **fields)


class BindingKind(Enum):
    UNIFORM = "uniform"
    PARAMETER_SEED = "parameter_seed"
    FIELD_INCUMBENT = "field_incumbent"
    SEQUENCE_LENGTH = "sequence_length"
    PROVISIONAL_ARGUMENT = "provisional_argument"
    REFINED = "refined"
    REGION_RESULT = "region_result"
    VERSIONED_WRITE = "versioned_write"
    CALL_RESULT = "call_result"
    CONTROL_EXPRESSION = "control_expression"
    FIELD_WRITE = "field_write"
    SEQUENCE_RESULT = "sequence_result"
    RESTORED = "restored"
    CONDITIONAL_MERGE = "conditional_merge"
    LOOP_RESULT_PORT = "loop_result_port"
    LOOP_SEED = "loop_seed"
    LOOP_HEADER = "loop_header"
    LOOP_LATCH = "loop_latch"
    LOOP_CONTROL = "loop_control"
    #: A function the reducer never saw: no ``canonical_value`` cell exists
    #: to derive from (plan 80 B6 R8).
    UNSCOPED = "unscoped"


@dataclass(frozen=True)
class ControlBinding:
    """A graph id's current SSA value: the ``ssa_value`` cell and the
    writer family that bound it."""

    ssa_value: Ref
    kind: BindingKind


class AliasKind(Enum):
    PLANNING = "planning"
    LOOP_BODY_SPELLING = "loop_body_spelling"
    RESTORED = "restored"


@dataclass(frozen=True)
class AliasFact:
    source_id: Any                       # int, or None when the alias is withdrawn
    kind: AliasKind


class ParameterDeclaration(Enum):
    CALL_ONLY = "call_only"
    USED = "used"


@dataclass(frozen=True)
class RegionSignature:
    feeds: tuple
    outputs: tuple


@dataclass(frozen=True)
class OperandTransition:
    """One operator on an operand position (plan 70, section 3)."""

    cause: str


@dataclass(frozen=True)
class OperandMove(OperandTransition):
    consumer: Any
    role: Any
    ordinal: int


@dataclass(frozen=True)
class OperandRetire(OperandTransition):
    pass


@dataclass(frozen=True)
class OperandFork(OperandTransition):
    source_consumer: Any
    source_role: Any
    source_ordinal: int


@dataclass(frozen=True)
class OperandAppend(OperandTransition):
    operand: Any


@dataclass(frozen=True)
class ScopeProjection:
    """What a forked read scope holds of its source's rows, as a relation.

    ``fork_read_scope`` of a proper induced subgraph (a planned dispatch
    region) carries, on the pages in ``pages`` (keyed by node: ``row[1]`` is
    the consumer / value id), only the rows of the copy's own nodes; every
    other page is carried whole.  The scope therefore holds "the rows of
    these nodes of the source scope", and the nodes are named by
    ``node_count`` and ``node_digest`` (sha1 of the sorted ids).

    The rows not carried are counted, by why they were not: ``rows_excluded``
    are rows of nodes the SOURCE graph has and the copy does not (a read of
    one under the forked scope is refused loudly: see
    ``IdentityBook.scope_projections``); ``rows_stale`` are rows of ids that
    were nodes of neither graph (retired before the copy was cut).
    """

    pages: tuple
    node_count: int
    node_digest: str
    source_node_count: int
    rows_carried: int
    rows_excluded: int
    rows_stale: int


@dataclass(frozen=True)
class ScopeFork:
    source_scope: Any
    cause: Any
    #: The declared projection of the source's rows this scope holds, or
    #: ``None`` for a fork that carried every row (a whole-graph copy).
    projection: Any = None
    #: The fork posted NO copied rows (``fork_read_scope``,
    #: ``fork_operand_position_scope``): a row under the
    #: scope with no cell of its own reads as ``source_scope``'s row did when
    #: this fact was posted, and is written (a cell at column 0, DERIVED from
    #: the source's cell at stage ``read_scope_fork``, then the write) when a
    #: write or a source reference first reaches it.  See ``IdentityPage``.
    #: False for a scope whose rows were copied eagerly or are not copied
    #: (``fork_shape_scope``).  (``fork_operand_position_scope`` stamps the
    #: materialised copy ``read_scope_fork``, not ``function_subgraph``.)
    copy_on_read: bool = False


# -- pages: new (plan 80, B1.1) ------------------------------------------------
SSA_VALUE = declare_page("ssa_value", (
    RowField("function_scope", K.SCOPE), RowField("ssa_id", K.VALUE_ID),
), SSAValueFact)                       # mode REVISE
CONTROL_VALUE_BINDING = declare_page("control_value_binding", (
    RowField("function_scope", K.SCOPE), RowField("graph_id", K.VALUE_ID),
), ControlBinding)                     # ControlBinding | Unresolved; mode REVISE
CONTROL_VALUE_ALIAS = declare_page("control_value_alias", (
    RowField("function_scope", K.SCOPE), RowField("alias", K.VALUE_ID),
), AliasFact)                          # mode REVISE
CARRIED_SNAPSHOT = declare_page("carried_snapshot", (
    RowField("function_scope", K.SCOPE), RowField("conditional", K.PAGE_REF),
    RowField("initial", K.VALUE_ID),
), Ref)                                # the binding cell at branch entry; CONCORD
CARRIED_PORT_VALUE = declare_page("carried_port_value", (
    RowField("function_scope", K.SCOPE), RowField("port", K.VALUE_ID),
), Ref)                                # the exit Phi's ssa_value cell; CONCORD
DECLARED_PARAMETER = declare_page("declared_parameter", (
    RowField("function_scope", K.SCOPE), RowField("graph_id", K.VALUE_ID),
), ParameterDeclaration)               # mode REVISE
REGION_SIGNATURE = declare_page("region_signature", (
    RowField("function_scope", K.SCOPE), RowField("region", K.INDEX),
), RegionSignature)                    # mode CONCORD
FUNCTION_PARAMETER = declare_page("function_parameter", (
    RowField("function_scope", K.SCOPE), RowField("name", K.NAME),
), int)                                # mode CONCORD
FUNCTION_OUTPUT = declare_page("function_output", (
    RowField("function_scope", K.SCOPE), RowField("slot", K.INDEX),
), tuple)                              # (name or None, ssa id); CONCORD
#: The operand set of a mint made from several cells: one row per mint,
#: DERIVED from every source cell; its fact repeats the sources as Ref keys.
CELL_SET = declare_page("cell_set", (
    RowField("function_scope", K.SCOPE), RowField("ordinal", K.INDEX),
), tuple)                              # mode CONCORD

# -- pages: declared from raw (plan 80, B1.3) -------------------------------
LEXICAL_READ_BINDING = declare_page("lexical_read_binding", (
    RowField("read_scope", K.SCOPE), RowField("consumer", K.LABEL),
    RowField("role", K.LABEL), RowField("ordinal", K.INDEX),
), str)                                # mode CONCORD
#: A live ``lexical_read_binding`` row at a position its consumer no longer
#: has (an operand rewrite that bypassed ``_set_operands``); DERIVED from that
#: read row.  ``CorrelationTable`` reports it.
OPERAND_POSITION_ORPHAN = declare_page("operand_position_orphan", (
    RowField("read_scope", K.SCOPE), RowField("consumer", K.LABEL),
    RowField("role", K.LABEL), RowField("ordinal", K.INDEX),
), str)                                # mode CONCORD
CONSUMER_OPERAND = declare_page("consumer_operand", (
    RowField("read_scope", K.SCOPE), RowField("consumer", K.VALUE_ID),
    RowField("value", K.VALUE_ID),
), tuple)                              # operand positions; mode CONCORD
IDENTITY_TRANSITION = declare_page("identity_transition", (
    RowField("scope", K.SCOPE), RowField("consumer", K.LABEL),
    RowField("role", K.LABEL), RowField("ordinal", K.INDEX),
), OperandTransition, rows_level=IdentityLogLevel.FULL)  # mode REVISE
SCOPE_ORIGIN = declare_page("scope_origin", (
    RowField("scope", K.SCOPE),
), ScopeFork)                          # mode CONCORD
#: Per COPY (2026-10-07): a shape-proof scope.  ``proven_shape`` and the
#: shape-transformation pages are keyed by the scope of the graph COPY that
#: states a value's shape, never by the authored function name, so two
#: specializations of one function (a 2x2 and a 3x3 ``_forward_substitute``)
#: never share a row.  The scope is minted by the book
#: (``identity_concordance.shape_scope_of``) and a specialized variant is a
#: fork of its source's scope (``fork_shape_scope``), recorded on
#: ``scope_origin`` DERIVED from the source scope's registry cell.
SHAPE_SCOPE = declare_stage("shape_scope")
#: The authored function a shape scope states shapes for -- the one fact a
#: reader that needs the authored name asks the book for, instead of parsing
#: it out of a lowered symbol.  DERIVED from the scope's registry cell.
SHAPE_SCOPE_FUNCTION = declare_page("shape_scope_function", (
    RowField("shape_scope", K.SCOPE),
), str)                                # mode CONCORD
SCALAR_ITEM_MERGE = declare_page("scalar_item_merge", (
    RowField("function_scope", K.SCOPE), RowField("item", K.VALUE_ID),
), Ref)                                # the merged source's ssa_value cell; CONCORD

# -- pages: existing builder pages re-declared (plan 80, B1.2; census 75) ----
# The control scope element is the book-numbered scope string
# ``lower_control_sections_to_ssa`` mints (``<name>@control:<serial>``), no
# longer a process object id.
CONTROL_VALUE_CONCORDANCE = declare_page("control_value_concordance", (
    RowField("control_owner", K.SCOPE), RowField("alias", K.VALUE_ID),
), int)                                # mode REVISE (each rebinding is a version)
LOOP_CARRIED_ENTRY = declare_page("loop_carried_entry", (
    RowField("control_scope", K.SCOPE), RowField("loop_node", K.VALUE_ID),
    RowField("binding", K.NAME),
), int)                                # mode CONCORD
LOOP_ENTRY_STATE = declare_page("loop_entry_state", (
    RowField("control_scope", K.SCOPE), RowField("loop_node", K.VALUE_ID),
    RowField("initial", K.VALUE_ID),
), tuple)                              # (bindings, initial id); CONCORD
WHILE_CARRIED_TEST = declare_page("while_carried_test", (
    RowField("control_scope", K.SCOPE), RowField("loop_node", K.VALUE_ID),
), object)                             # bindings tuple | Unresolved; CONCORD
REGION_FEED_CONSUMER = declare_page("region_feed_consumer", (
    RowField("control_scope", K.SCOPE), RowField("region", K.INDEX),
    RowField("feed", K.VALUE_ID),
), tuple)                              # mode CONCORD
REGION_CAPTURE_BINDING = declare_page("region_capture_binding", (
    RowField("control_scope", K.SCOPE), RowField("region", K.INDEX),
    RowField("value_id", K.VALUE_ID),
), tuple)                              # (source value id, binding); CONCORD
CALLSITE_ARGUMENT = declare_page("callsite_argument", (
    RowField("function", K.SCOPE), RowField("callsite", K.VALUE_ID),
    RowField("position", K.INDEX),
), tuple)                              # mode REVISE
LOOP_RESULT_RECONCILIATION = declare_page("loop_result_reconciliation", (
    RowField("function", K.SCOPE), RowField("argument", K.VALUE_ID),
), tuple)                              # mode REVISE
SSA_BLOCK_GEOMETRY = declare_page("ssa_block_geometry", (
    RowField("scope", K.SCOPE), RowField("function", K.NAME),
    RowField("block", K.NAME),
), tuple)                              # ordered instructions/CFG; REVISE
SSA_CONSTANT_MATERIALIZATION = declare_page("ssa_constant_materialization", (
    RowField("scope", K.SCOPE), RowField("function", K.NAME),
    RowField("block", K.NAME), RowField("value", K.VALUE_ID),
), tuple)                              # (operation, dtype, literal repr); CONCORD
SSA_CONSTANT_HOIST = declare_page("ssa_constant_hoist", (
    RowField("function", K.SCOPE), RowField("value", K.VALUE_ID),
    RowField("from_block", K.NAME), RowField("from_index", K.INDEX),
    RowField("to_block", K.NAME),
    RowField("from_geometry", K.PAGE_REF),
), tuple)                              # exact geometry/value inputs; CONCORD


@dataclass(frozen=True)
class SequenceHelperHeapOperation:
    """Existing heap ABI as declared at source-linked helper registration.

    This records producer semantics, not bounds, nonaliasing, or permission
    to export an allocation. Those remain separate reader obligations.
    """
    control_cell: Ref
    block_cell: Ref
    operation: str
    argument_cells: tuple[Ref, ...]
    result_cell: Ref | None
    allocation_kind: str | None
    element_dtype: str | None
    zero_initialize: bool | None
    callee: str | None
    native_heap_abi: str | None
    # Exact carrier, owner, element layout at the allocating/copying factory.
    carrier_layouts: tuple[tuple[Ref, Ref, str], ...]


SEQUENCE_HELPER_HEAP_OPERATION = declare_page("sequence_helper_heap_operation", (
    RowField("scope", K.SCOPE), RowField("function", K.NAME),
    RowField("block", K.NAME), RowField("instruction", K.INDEX),
), SequenceHelperHeapOperation)        # DERIVED(source control/block/SSA); CONCORD
#: ``Unsourced`` reasons of ``_post_loop_result_reconciliation``: a pass that
#: states something different about the same unchanged cells (the IR was
#: rewritten between two runs by a pass whose cell is not in hand), and a
#: value that has no ``ssa_value`` cell in the function's scope.
REVISION_CAUSE_NOT_ON_BOOK = declare_reason("revision_cause_not_on_book")
SSA_VALUE_NOT_ON_BOOK = declare_reason("ssa_value_not_on_book")
#: ``_canonicalize_non_dominating_loop_result_uses``: one row per substituted
#: OCCURRENCE ``(function scope, block, use index, argument position)`` ->
#: ``(original id, replacement id, dominance evidence)``.  REVISE (the
#: function runs at several points and instruction indices shift between
#: them), DERIVED(the original's and the replacement's ``ssa_value`` cells and
#: the ``ssa_block`` cells of the blocks the dominance proof names).
LOOP_RESULT_USE_REBINDING = declare_page("loop_result_use_rebinding", (
    RowField("function", K.SCOPE), RowField("block", K.NAME),
    RowField("use_index", K.INDEX), RowField("position", K.INDEX),
), tuple)
#: ``ssa_aggregate_abi._replace_exact_uses``: the aggregate-ABI legalization
#: folds a projected output (``Load(GEP(aggregate, k))``) into the call's own
#: actual and rebinds every use of the projection's value.  One row per
#: rebound value ``(function scope, original id)`` -> ``(replacement id,
#: callee, output id[, view shape])``; the view shape is the callee
#: descriptor's declared view of the storage (absent when the output is the
#: storage).  REVISE (the legalization runs at several stages),
#: DERIVED(the original's and the replacement's ``ssa_value`` cells).  Every
#: id-carrying reference to the original (an operand, a Phi's
#: ``initial_value_id``) follows THIS row; the original has no definition
#: after the fold, so a reference that still names it is stale.
AGGREGATE_PASSTHROUGH_REBINDING = declare_page("aggregate_passthrough_rebinding", (
    RowField("function", K.SCOPE), RowField("original", K.VALUE_ID),
), tuple)
#: ``ir_identities.drop_dead_pure_structural_instructions``: a structural
#: value (recovered for an anonymous formal, a literal, a presence test) that
#: no instruction reads and no declared output names is retired.  One row per
#: retired value ``(function scope, value id)`` -> ``(op, structural
#: operation)``.  REVISE, DERIVED(the value's ``ssa_value`` cell, else the
#: function's root cell).  A reader of a retired id (a recovered consumer
#: placed after the sweep, an output ledger) finds this row, not a hole.
DEAD_STRUCTURAL_RETIREMENT = declare_page("dead_structural_retirement", (
    RowField("function", K.SCOPE), RowField("value_id", K.VALUE_ID),
), tuple)
#: ``ir_identities.drop_dead_pure_region_calls``: a pure call whose results
#: nothing reads is removed from its block.  One row per removed call
#: ``((function scope, function), block, call site)`` -> ``(callee, operand
#: ids, result id or None)``.  CONCORD, DERIVED(the block's prior
#: ``ssa_block_geometry`` cell and the call's operand ``ssa_value`` cells).
#: The block's next geometry derives from this row: the removal is the
#: changed cause of the shorter instruction list.
PURE_CALL_RETIREMENT = declare_page("pure_call_retirement", (
    RowField("function", K.SCOPE), RowField("block", K.NAME),
    RowField("call_site", K.NAME),
), tuple)
#: ``ssa_aggregate_abi.retire_passthrough_aggregate_outputs``: a callee Ret
#: slot every caller rebound to its own actual leaves the Ret.  One row per
#: retired slot ``((function scope, function), block, position)`` -> the
#: retired member's value id.  CONCORD, DERIVED(every call's
#: ``aggregate_passthrough_rebinding`` cell for the slot, the member's
#: identity cells, the Ret block's prior ``ssa_block_geometry`` cell).  The
#: block's next geometry derives from these rows.
PASSTHROUGH_OUTPUT_RETIREMENT = declare_page("passthrough_output_retirement", (
    RowField("function", K.SCOPE), RowField("block", K.NAME),
    RowField("position", K.INDEX),
), object)
#: ``precompile_to_ssa._phi_initial_binding``: the version that stood before a
#: merge or a loop, as the lowering holds it.  The graph names that version by
#: its planning spelling (a graph id, a planning alias, a literal's node); the
#: lowering holds it as an SSA value whose id is not always the spelling.  One
#: row per Phi ``(function scope, Phi result id)`` -> ``(spelled id, resident
#: id)``.  REVISE, DERIVED(the resident's and the Phi result's ``ssa_value``
#: cells).  The Phi's ``initial_value_id`` is read back from THIS row (the
#: resident), its ``initial_spelled_value_id`` is the spelling.
PHI_INITIAL_BINDING = declare_page("phi_initial_binding", (
    RowField("function", K.SCOPE), RowField("phi", K.VALUE_ID),
), tuple)
CONTROL_UNIFORM_DTYPE = declare_page("control_uniform_dtype", (
    RowField("control_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), str)                                # mode CONCORD
REGION_VALUE_DTYPE = declare_page("region_value_dtype", (
    RowField("control_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), str)                                # mode REVISE
FIELD_SLOT_STORAGE = declare_page("field_slot_storage_concordance", (
    RowField("function", K.SCOPE), RowField("slot", K.LABEL),
), tuple)                              # mode CONCORD
SEQUENCE_CONTRACT_CONCORDANCE = declare_page("sequence_contract_concordance", (
    RowField("scope", K.SCOPE), RowField("sequence_id", K.VALUE_ID),
), tuple)                              # (policy, columns, writable, source); REVISE
TENSOR_SHAPE_CONCORDANCE = declare_page("tensor_shape_concordance", (
    RowField("control_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), dict)                               # mode REVISE
LOOP_SCOPE = declare_page("loop_scope", (
    RowField("function", K.SCOPE), RowField("loop_node", K.VALUE_ID),
    RowField("key", K.LABEL),
), object)                             # fixed generation columns; CONCORD
LOOP_SCOPE_INNER_TRANSITION = declare_page("loop_scope_inner_transition", (
    RowField("function", K.SCOPE), RowField("loop_node", K.VALUE_ID),
    RowField("declared_inner", K.VALUE_ID),
), tuple)                              # mode REVISE

# -- pages: physical call-input adaptation and precision passes (census 75,
# section 6; ``ssa_call_input_adapters.py`` and ``ir_identities.py``) --------
#: ``ssa_call_input_adapters``: the pass that restores exact region-feed views
#: and adapts logical values to compiled physical buffer contracts.
PHYSICAL_CALL_INPUT_ADAPTATION = declare_stage("physical_call_input_adaptation")
EXACT_REGION_FEED_DTYPE = declare_page("exact_region_feed_dtype", (
    RowField("control_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), tuple)                              # mode CONCORD
EXACT_FORMAL_DTYPE = declare_page("exact_formal_dtype", (
    RowField("callee", K.SCOPE), RowField("formal", K.VALUE_ID),
), tuple)                              # mode CONCORD
PHYSICAL_CALL_INPUT_ADAPTATION_ROUND = declare_page(
    "physical_call_input_adaptation_fixed_point", (
        RowField("program", K.SCOPE), RowField("round", K.INDEX),
    ), int,
)                                      # mode CONCORD
CALL_INPUT_CONVERSION = declare_page("call_input_conversion", (
    RowField("caller", K.SCOPE), RowField("actual", K.VALUE_ID),
    RowField("callee", K.NAME), RowField("formal", K.VALUE_ID),
), tuple)                              # (converted,source dtype,target dtype,kind[,source callsite,block]); REVISE
CALL_INPUT_STORAGE = declare_page("call_input_storage_concordance", (
    RowField("caller", K.SCOPE), RowField("actual", K.VALUE_ID),
), str)                                # mode CONCORD
KERNEL_INPUT_CONVERSION = declare_page("kernel_input_conversion", (
    RowField("function", K.SCOPE), RowField("block", K.NAME),
    RowField("result", K.VALUE_ID), RowField("position", K.INDEX),
), tuple)                              # mode REVISE
#: A scalar operand promoted at a repository kernel's input whose
#: ``ssa_value`` cell the book does not hold.
KERNEL_OPERAND_NOT_ON_BOOK = declare_reason("kernel_operand_not_on_book")
#: ``ir_identities.carry_precision_through_ssa``: a precision result is given
#: its limb channel, and the ordinary operations reading a limbed operand are
#: renamed, to a fixed point.
PRECISION_CARRY = declare_stage("precision_carry")
#: ``ir_identities.lower_precision_operations``: the exact limb expansion of
#: the precision operations and of the formals they read.
PRECISION_EXPANSION = declare_stage("precision_expansion")
#: ``ir_identities.settle_single_input_phi_descriptors``: a structural Phi
#: with one surviving arm takes that arm's descriptor.
SINGLE_INPUT_PHI_SETTLEMENT = declare_stage("single_input_phi_settlement")
#: ``ir_identities.reduce_precision_operations`` /
#: ``reduce_constant_exponent_pow`` / ``contract_multiply_add_to_fma``: the
#: exact catalogue identities rewriting repository SSA in place.
PRECISION_IDENTITIES = declare_stage("precision_identities")
#: A value an exact identity introduces beside the instruction it rewrites
#: (the negation of a subtrahend, the root or square of a constant-exponent
#: Pow, its unit constant): from the cell of the operand it is made from.
PRECISION_IDENTITY_VALUE = declare_transform("precision_identity_value", 1)
#: ``lower_precision_operations``: an appended low-limb formal of a declared
#: wide parameter, from the declared formal's ``ssa_value`` cell.
PRECISION_FORMAL_LIMB = declare_transform("precision_formal_limb", 1)
#: ``lower_precision_operations``: one limb or intermediate of the exact
#: expansion of a precision operation, from the cell of the value it is
#: shaped like (the operation's result or the operand whose extent it
#: carries).
PRECISION_LIMB = declare_transform("precision_limb", 1)
#: ``lower_precision_operations``: a constant the expansion needs (a split
#: constant, a zero limb, a limb index), from the cell of the value it is
#: emitted for.
PRECISION_CONSTANT = declare_transform("precision_constant", 1)
#: ``carry_precision_through_ssa``: ``(function scope, value)`` -> ``(logical
#: shape, channel shape, limbs)``, CONCORD, DERIVED(the value's and its
#: operands' ``ssa_value`` cells and the reducer's precision boundary /
#: operator cells the limbs entered with).
PRECISION_CHANNEL_SHAPE = declare_page("precision_channel_shape_concordance", (
    RowField("function", K.SCOPE), RowField("value_id", K.VALUE_ID),
), tuple)                              # mode CONCORD
#: ``lower_precision_operations``: ``(function scope, formal)`` -> limbs,
#: CONCORD, DERIVED(the formal's ``ssa_value`` cell and its boundary /
#: operator cells).
PRECISION_DECLARED_FORMAL_WIDTH = declare_page(
    "precision_declared_formal_width_concordance", (
        RowField("function", K.SCOPE), RowField("formal", K.VALUE_ID),
    ), int,
)                                      # mode CONCORD
SINGLE_INPUT_PHI_DESCRIPTOR = declare_page(
    "single_input_phi_descriptor_concordance", (
        RowField("function", K.SCOPE), RowField("phi", K.VALUE_ID),
    ), tuple,
)                                      # mode CONCORD

# ============================================================================
# Steps 6-8: records, linker, tables (plan 90) -- owned by those lanes
# ============================================================================

# (steps 6-7 declarations go here)

# ----------------------------------------------------------------------------
# Step 8: the book-backed SSA tables (plan 90, section 4; census 75, section
# 5 and the step-8 DRAFT of section 10).  DECLARATION ONLY in this phase: the
# writers in ``src/transmogrifier/ssa.py`` (``_BookRows``,
# ``_revise_member_claims``, ``SSARecordTable.register``,
# ``SSASequenceTable.register``, ``_SSALayoutTable``, ``_BookCallList``,
# ``SSACallTable``) keep their raw writes until a caller hands them source
# cells; the row shapes below are the shapes those writers produce today.
# ----------------------------------------------------------------------------

# -- stages ------------------------------------------------------------------
#: Every table write made on behalf of a caller that names its source cells
#: (``register(..., sources=...)``, ``assign``, ``remove``, the call-list
#: mutators): the default stage of the sourced path.
TABLE_REGISTRATION = declare_stage("table_registration")
#: ``_mint_table_owner``: the scope one table's rows live under (E6.0 posts
#: the ``scope_registry`` row under the caller's stage; this is the tables').
SCOPE_MINT = declare_stage("scope_mint")
#: ``_SSALayoutTable.register``'s default: a layout row declared by the
#: frontend itself (today the string ``"declaration"``).
DECLARATION = declare_stage("declaration")
#: ``ctypes_layout``'s ``STAGE``: a layout row read from a ctypes type.
CTYPES_INTERCEPTION = declare_stage("ctypes_interception")

# -- transforms --------------------------------------------------------------
#: A table owner scope made for one function: operand is that function's
#: ``FUNCTION_SCOPE`` cell (plan 90, section 1.2).
TABLE_OWNER_SCOPE = declare_transform("table_owner_scope", 1)

# -- reasons -----------------------------------------------------------------
#: A table built with a label only (``"module"``, ``"table"``,
#: ``"call_records"``, a test constructor, a table rebuilt from a pickle):
#: no function scope to derive its owner row from.
NO_FUNCTION_SCOPE = declare_reason("no_function_scope")
#: ``SSASequenceTable.register`` called without ``sources``: the column
#: typing was offered by a site the book cannot name.
SEQUENCE_CLAIM_WITHOUT_PROPOSER = declare_reason("sequence_claim_without_proposer")
#: ``SSASequenceTable.register`` re-offered the same column typing from the
#: same, unchanged cells: recorded (every attempt is), but it has no cause
#: the api admits as a revision.
SEQUENCE_CLAIM_UNCHANGED = declare_reason("sequence_claim_unchanged")

# -- facts -------------------------------------------------------------------
class TableKind(Enum):
    """Which SSA table a ``TABLE_OWNER`` scope belongs to."""

    RECORD = "record"
    SEQUENCE = "sequence"
    STRUCT = "struct"
    UNION = "union"
    CALL = "call"


@dataclass(frozen=True)
class RecordMergeFact:
    """One complementary-view merge in ``SSARecordTable.register``.

    ``incumbent`` and ``incoming`` are the two descriptors as registered,
    ``merged`` the descriptor written; ``widened_fields`` names every field
    the merge made writable that the incumbent had read-only, and
    ``adopted_pool`` says whether the incoming view supplied the instance
    pool the incumbent lacked.  Silent ORs become named fields.
    """

    incumbent: Any
    incoming: Any
    merged: Any
    widened_fields: tuple[str, ...]
    adopted_pool: bool


# -- pages: the table pages as written today (census 75, section 5) ---------
# Owner is the ``(label, serial)`` scope ``_mint_table_owner`` mints; ids are
# SSA value ids; a removal is a ``None`` revision, so descriptor and
# call-record facts are ``object`` (descriptor | None, tuple | None) while
# member claims are always tuples.
RECORD_DESCRIPTOR = declare_page("record_descriptor", (
    RowField("owner", K.SCOPE), RowField("record", K.VALUE_ID),
), object)                             # SSARecordDescriptor | None; REVISE
RECORD_MEMBER = declare_page("record_member", (
    RowField("owner", K.SCOPE), RowField("member", K.VALUE_ID),
), tuple)                              # (record id, field, storage identity, role)...; REVISE
VALUE_UNION_DESCRIPTOR = declare_page("value_union_descriptor", (
    RowField("owner", K.SCOPE), RowField("union", K.VALUE_ID),
), object)                             # SSAValueUnionDescriptor | None; REVISE
VALUE_UNION_MEMBER = declare_page("value_union_member", (
    RowField("owner", K.SCOPE), RowField("member", K.VALUE_ID),
), tuple)                              # (union id, alternative, role)...; REVISE
SEQUENCE_DESCRIPTOR = declare_page("sequence_descriptor", (
    RowField("owner", K.SCOPE), RowField("sequence", K.VALUE_ID),
), object)                             # SSASequenceDescriptor | None; REVISE
SEQUENCE_MEMBER = declare_page("sequence_member", (
    RowField("owner", K.SCOPE), RowField("member", K.VALUE_ID),
), tuple)                              # (sequence id, role)...; REVISE
#: Every column typing ever offered for a sequence, winner or not; the key
#: element is the literal label ``"column_dtypes"``.
SEQUENCE_COLUMN_CLAIMS = declare_page("sequence_column_claims", (
    RowField("owner", K.SCOPE), RowField("sequence", K.VALUE_ID),
    RowField("key", K.LABEL),
), tuple)                              # (column dtypes, key columns); REVISE
CALL_RECORD = declare_page("call_record", (
    RowField("owner", K.SCOPE), RowField("caller", K.NAME),
), object)                             # tuple of SSACallRecord | None; REVISE
STRUCT_DESCRIPTOR = declare_page("struct_descriptor", (
    RowField("owner", K.SCOPE), RowField("struct", K.VALUE_ID),
), object)                             # SSAStructDescriptor | None; REVISE
STRUCT_MEMBER = declare_page("struct_member", (
    RowField("owner", K.SCOPE), RowField("member", K.VALUE_ID),
), tuple)                              # (container kind, container id, name, offset, role)...; REVISE
UNION_DESCRIPTOR = declare_page("union_descriptor", (
    RowField("owner", K.SCOPE), RowField("union", K.VALUE_ID),
), object)                             # SSAUnionDescriptor | None; REVISE
UNION_MEMBER = declare_page("union_member", (
    RowField("owner", K.SCOPE), RowField("member", K.VALUE_ID),
), tuple)                              # REVISE
#: ``("resolved", descriptor, edge row | None)``, ``("superseded", (kind,
#: id), stage)`` or ``("invalidated", (kind, id), reason)``.
LAYOUT_STATE = declare_page("layout_state", (
    RowField("owner", K.SCOPE), RowField("kind", K.NAME),
    RowField("row_id", K.VALUE_ID),
), tuple)                              # REVISE when changed
#: One edge per re-declaration, at the page's next free column.
LAYOUT_SUPERSESSION = declare_page("layout_supersession", (
    RowField("owner", K.SCOPE), RowField("kind", K.NAME),
    RowField("target", K.VALUE_ID), RowField("source", K.VALUE_ID),
    RowField("stage", K.NAME),
), tuple)                              # (incumbent, replacement); CONCORD
#: ``SSARecordTable.register``'s complementary merge, one row per merge:
#: ``revision`` is the descriptor row's revision count at the merge.
#: DERIVED(incumbent ``record_descriptor`` cell, the incoming view's cells);
#: the descriptor revision that follows derives from this cell.
RECORD_DESCRIPTOR_MERGE = declare_page("record_descriptor_merge", (
    RowField("owner", K.SCOPE), RowField("record", K.VALUE_ID),
    RowField("revision", K.INDEX),
), RecordMergeFact)                    # mode CONCORD
#: The join from a table's owner scope to the function it was built for
#: (plan 90, section 4.2, row spelled as the lead directed: the function
#: symbol is a row element, the fact is the table kind).  DERIVED(the
#: function's ``FUNCTION_SCOPE`` cell) or ``Unresolved(NO_FUNCTION_SCOPE)``.
TABLE_OWNER = declare_page("table_owner", (
    RowField("owner", K.SCOPE), RowField("function", K.NAME),
), TableKind)                          # mode CONCORD

# -- pages: sequence-contract helpers nearest to step 8 (census 75, section
# 6; ``sequence_contract_concordance`` is declared in the step-5 section) --
#: ``(column shapes, column dtypes, source)`` or ``("invalidated", source, reason)``;
#: the scope element is the authored function name.
SEQUENCE_ROW_LAYOUT = declare_page("sequence_row_layout_concordance", (
    RowField("function", K.SCOPE), RowField("sequence", K.VALUE_ID),
), tuple)                              # mode REVISE
SEQUENCE_ROW_DTYPE = declare_page("sequence_row_dtype_concordance", (
    RowField("scope", K.SCOPE), RowField("sequence", K.VALUE_ID),
), tuple)                              # (dtypes, source) at the next column

# ----------------------------------------------------------------------------
# Step 6: record materialization and return versions (plan 90, sections 1-2;
# census 75, section 3 and the step-6 DRAFT of section 10).
#
# The identity of every SSA value the record passes mint (a per-field Phi, a
# record-return Cast, a program-abi default, an optional presence or inactive
# payload, a loop record header or projection) is a NOVEL row on step 5's
# ``ssa_value`` page under the function's control scope
# (``metadata["tensor_shape_concordance_scope"]``), with the transform below
# and the cells it was made from as operands; plan 90's SSA_VALUE_IDENTITY is
# that page, not a second one.  A mint made from several cells names one
# ``cell_set`` row (step 5's page).  The pages below are the record passes'
# own statements, re-declared with the row shapes their writers produce.
# ----------------------------------------------------------------------------

# -- stages ------------------------------------------------------------------
#: ``materialize_program_abi_record_literals``.
RECORD_LITERAL_MATERIALIZATION = declare_stage("record_literal_materialization")
#: ``materialize_record_phis`` and ``materialize_loop_record_phis``.
RECORD_PHI_EXPANSION_STAGE = declare_stage("record_phi_expansion")
#: Every ``record_return_layouts`` writer.
RECORD_RETURN_LAYOUT_STAGE = declare_stage("record_return_layout")
#: ``_publish_concorded_output_identities``.
OUTPUT_IDENTITY_STAGE = declare_stage("output_identity")
#: ``materialize_parameter_record_abi`` (step 7 routes it).
RECORD_ABI_MATERIALIZATION = declare_stage("record_abi_materialization")
#: ``recover_structural_source_outputs``.
STRUCTURAL_RECOVERY = declare_stage("structural_recovery")
#: ``freshen_redefined_ssa_objects`` and the other
#: ``ssa_record_return_state`` repairs.
RECORD_RETURN_REPAIR = declare_stage("record_return_repair")
#: ``ssa_aggregate_abi.legalize_aggregate_adapters`` and
#: ``legalize_aggregate_output_views`` (the pass-through folds).
AGGREGATE_ABI_LEGALIZATION = declare_stage("aggregate_abi_legalization")
#: ``ir_identities.drop_dead_pure_structural_instructions``.
DEAD_STRUCTURAL_SWEEP = declare_stage("dead_structural_sweep")

# -- transforms (arity 1: several sources become one ``cell_set`` row) -------
#: A per-field Phi of a record merge: operand = the ``cell_set`` of the record
#: Phi's identity cell and each incoming record's ``record_member`` cell.
RECORD_FIELD_PHI = declare_transform("record_field_phi", 1)
#: A constructor field's default Const: operand = the field's
#: ``class_field_declaration`` cell (else the function root).
PROGRAM_ABI_DEFAULT = declare_transform("program_abi_default", 1)
OPTIONAL_PRESENCE = declare_transform("optional_presence", 1)
OPTIONAL_INACTIVE_PAYLOAD = declare_transform("optional_inactive_payload", 1)
OPTIONAL_AGGREGATE = declare_transform("optional_aggregate", 1)
#: The conceptual record header Phi a loop acquires: operand = the
#: ``cell_set`` of the initial and updated descriptors' cells.
LOOP_RECORD_HEADER = declare_transform("loop_record_header", 1)
#: The projection of a richer callee record onto the loop's schema: operand
#: = the ``loop_record_schema_concordance`` cell that recorded the projection.
LOOP_RECORD_PROJECTION = declare_transform("loop_record_projection", 1)
#: ``freshen_redefined_ssa_objects``: operand = the redefined value's cell.
FRESHEN = declare_transform("freshen", 1)

# -- reasons -----------------------------------------------------------------
PLANNER_OUTPUT_UNROUTED = declare_reason("planner_output_unrouted")
#: A layout revision whose member ids have no identity cell yet, so the
#: changed layout cannot name a changed source.
LAYOUT_MEMBER_NOT_YET_DEFINED = declare_reason("layout_member_not_yet_defined")
#: A numeral literal whose coefficient record arrives only when the
#: function's calls are linked (the ``"deferred"`` row).
LITERAL_FIELD_DEFERRED = declare_reason("literal_field_deferred")
#: ``coalesce_record_field_storage`` took the first read as the resident.
RESIDENT_CHOSEN_BY_ORDER = declare_reason("resident_chosen_by_order")

# -- pages: new --------------------------------------------------------------
#: The physical layout returned for a record, one row per (function scope,
#: record id); REVISE, DERIVED(the record's ``record_descriptor`` cell, each
#: layout id's ``ssa_value`` cell).  ``metadata["record_return_layouts"]``
#: is written beside it until its readers move to this page.
RECORD_RETURN_LAYOUT = declare_page("record_return_layout", (
    RowField("function_scope", K.SCOPE), RowField("record", K.VALUE_ID),
), tuple)
#: One row per field Phi a record Phi expands into; the fact is the field
#: Phi's ``ssa_value`` cell.  CONCORD, DERIVED(the same cells the mint named).
RECORD_PHI_EXPANSION = declare_page("record_phi_expansion", (
    RowField("function_scope", K.SCOPE), RowField("record_phi", K.VALUE_ID),
    RowField("field", K.NAME), RowField("slot", K.INDEX),
), Ref)

#: The inputs to a scalar reference Phi are the selected records' physical
#: field members, in the same predecessor order as RECORD_PHI_EXPANSION.
RECORD_FIELD_REFERENCE = declare_page("record_field_reference", (
    RowField("function_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), tuple)

# -- pages: re-declared with the shapes written today -------------------------
#: (value ids, sequence id, record id, offset, storage kind); CONCORD.
RECORD_FIELD_LAYOUT = declare_page("record_field_layout_concordance", (
    RowField("symbol", K.SCOPE), RowField("result", K.VALUE_ID),
    RowField("storage_identity", K.NAME),
), tuple)
#: ``normalize_declared_scalar_record_shapes``: the shape a value carried
#: before its declared scalar record storage settled it to ``()``.  One row
#: per ``(function symbol, value id)`` -> (prior shape, ()); CONCORD,
#: DERIVED(the value's ``ssa_value`` cell and the ``record_descriptor`` cells
#: of the declared scalar fields that name it).
RECORD_SCALAR_SHAPE = declare_page("record_scalar_shape_concordance", (
    RowField("symbol", K.SCOPE), RowField("value_id", K.VALUE_ID),
), tuple)
#: (old physical layout, new layout, "record_loop_phi"); CONCORD.
LOOP_RECORD_LAYOUT = declare_page("loop_record_layout_concordance", (
    RowField("symbol", K.SCOPE), RowField("loop_node", K.VALUE_ID),
    RowField("result", K.VALUE_ID),
), tuple)
#: (initial signature, updated signature, projected, discarded,
#: "project_updated_to_initial"); CONCORD.
LOOP_RECORD_SCHEMA = declare_page("loop_record_schema_concordance", (
    RowField("symbol", K.SCOPE), RowField("loop_node", K.VALUE_ID),
    RowField("result", K.VALUE_ID),
), tuple)
#: Three statements on one page: (symbol, record, field) -> field value id;
#: (symbol, node, "deferred") -> True or Unresolved(LITERAL_FIELD_DEFERRED);
#: (symbol, node, "completed") -> the field tuple.  The third element is a
#: LABEL because it is a field name or a status; CONCORD.
NUMERAL_RECORD_LITERAL = declare_page("numeral_record_literal_concordance", (
    RowField("symbol", K.SCOPE), RowField("node_or_record", K.VALUE_ID),
    RowField("field_or_status", K.LABEL),
), object)
RECORD_FIELD_DECOMPOSITION = declare_page("record_field_decomposition", (
    RowField("owner", K.SCOPE), RowField("record", K.VALUE_ID),
    RowField("storage_identity", K.NAME),
), tuple)                              # CONCORD
#: ``_receiver_field_ops``: the nested record identity a method receiver's
#: declared record field carries, per (function scope, canonical field);
#: CONCORD, DERIVED(the field's ``class_field_declaration`` cell the
#: ProgramABI view schema names).
RECEIVER_NESTED_RECORD_FIELD = declare_page("receiver_nested_record_field_concordance", (
    RowField("function", K.SCOPE), RowField("field", K.NAME),
), str)
PROGRAM_ABI_KEYED_ROW_RECORD = declare_page("program_abi_keyed_row_record", (
    RowField("owner", K.SCOPE), RowField("record", K.VALUE_ID),
    RowField("storage_identity", K.NAME),
), int)                                # CONCORD
#: The resident among a field's reads: its id, or
#: Unresolved(RESIDENT_CHOSEN_BY_ORDER) when the first read was taken.
RECORD_FIELD_RESIDENT = declare_page("record_field_resident_concordance", (
    RowField("symbol", K.SCOPE), RowField("parameter_root", K.VALUE_ID),
    RowField("field", K.NAME),
), object)                             # CONCORD
RECORD_FIELD_STORAGE = declare_page("record_field_storage_concordance", (
    RowField("caller", K.SCOPE), RowField("record", K.VALUE_ID),
    RowField("storage_identity", K.NAME),
), dict)                               # REVISE
NUMERAL_LEAF_MATERIALIZATION = declare_page("numeral_leaf_materialization_concordance", (
    RowField("symbol", K.SCOPE), RowField("parameter", K.NAME),
    RowField("path", K.LABEL),
), str)                                # CONCORD
NUMERAL_RETURN_LEAVES = declare_page("numeral_return_leaves_concordance", (
    RowField("symbol", K.SCOPE), RowField("argument", K.VALUE_ID),
), tuple)                              # CONCORD
#: ``_class_surface_ssa_program``: the limb width of one leaf of a composite
#: numeral, read from the numeral's ``source_numeric_record_abi`` receipt --
#: a declared parameter's leaf, ``(symbol, parameter name, leaf path)``, at
#: record ABI materialization, or a returned numeral's leaf the caller leases
#: storage for, ``(caller symbol, callsite, callee value)``, at frame
#: binding -- CONCORD, DERIVED(the leaf value's cell and the record ABI
#: cells the width was read from).
NUMERAL_LEAF_WIDTH = declare_page("numeral_leaf_width_concordance", (
    RowField("symbol", K.SCOPE), RowField("owner", K.LABEL),
    RowField("leaf", K.LABEL),
), int)                                # CONCORD
#: ``_class_surface_ssa_program``'s record access survey: every leaf path of
#: a composite numeral parameter's declared layout, all of which the frame
#: must carry, ``(symbol, parameter)`` -> sorted leaf paths, CONCORD,
#: DERIVED(the record's PARAMETER_RECORD demand cell and the
#: ``source_numeric_record_abi`` cells of the layout and each nested layout).
RECORD_FIELD_DEMAND = declare_page("record_field_demand_concordance", (
    RowField("symbol", K.SCOPE), RowField("parameter", K.NAME),
), tuple)                              # CONCORD
#: ``_publish_concorded_output_identities``: alias value -> result value;
#: REVISE, DERIVED(the alias's and the result's ``ssa_value`` cells).
OUTPUT_IDENTITY = declare_page("output_identity_concordance", (
    RowField("function", K.NAME), RowField("alias", K.VALUE_ID),
), int)
#: ``_concord_record_return_phi_inputs``: (candidate, chosen, reason);
#: REVISE, DERIVED(the ``record_return_field_selection`` cell the choice
#: was made by, the chosen value's ``ssa_value`` cell).
RECORD_RETURN_PHI_INPUT = declare_page("record_return_phi_input_concordance", (
    RowField("function", K.SCOPE), RowField("phi", K.VALUE_ID),
    RowField("field", K.NAME), RowField("position", K.INDEX),
    RowField("predecessor", K.NAME),
), tuple)
RECORD_PHI_TEMPORAL_FALLBACK = declare_page("record_phi_temporal_fallback_concordance", (
    RowField("function", K.SCOPE), RowField("result", K.VALUE_ID),
    RowField("block", K.NAME), RowField("use_index", K.INDEX),
    RowField("position", K.INDEX),
), tuple)                              # CONCORD
#: ``repair_non_dominating_record_phi_uses``: a record-field Phi result is read
#: where its block does not dominate, and the Phi's recorded initial version
#: has no definition in the function, so there is nothing to substitute.  The
#: occurrence's row on ``record_phi_temporal_fallback_concordance`` is then
#: ``Unresolved(RECORD_PHI_FALLBACK_NOT_DEFINED, read=<the Phi result's and the
#: initial's ``ssa_value`` cells>)`` and the repair refuses the module.
RECORD_PHI_FALLBACK_NOT_DEFINED = declare_reason("record_phi_fallback_not_defined")

# ----------------------------------------------------------------------------
# Step 7: the frame linker (plan 90, section 3; census 10, sections 1.1-1.6
# and 2; census 75, section 4 and the step-7 DRAFT of section 10).
#
# Every SSA value the linker mints (a leased result slot, a frame-tail slot,
# a replacement slot, a cloned frame value, a constructor remap, a scaffold
# constant, a structural fold intermediate, a declared row column, a nested
# record part) is a NOVEL row on step 5's ``ssa_value`` page under the
# function's control scope, with one of the transforms below and the cell it
# was made from as operand (several cells become one ``cell_set`` row; none
# names the function root, as step 5's ``fresh_value`` does).  The pages
# below are the linker's own statements.  The argument storage the binding
# walk mints from absence is RECORDED, never raised: the storage row is
# NOVEL and the binding row is ``Unresolved(STORAGE_MINTED_FROM_ABSENCE)``.
# ----------------------------------------------------------------------------

# -- stages ------------------------------------------------------------------
#: The binding walk of ``_class_surface_ssa_program`` (one linked call).
FRAME_BINDING = declare_stage("frame_binding")
#: The frame fixed point: leases, ledger proposals, replacement slots.
FRAME_LINK = declare_stage("frame_link")
#: ``_complete_propagated_frame_tails``.
FRAME_TAIL_STAGE = declare_stage("frame_tail")
#: The record-forwarding roots (``record_parameter_value`` / row handles).
RECORD_FORWARDING = declare_stage("record_forwarding")
#: Sequence residency decided while lowering sequence operations.
PLANNING_RESIDENCY = declare_stage("planning_residency")
#: The shell control handoff's planning aliases.
SHELL_HANDOFF = declare_stage("shell_handoff")

# -- transforms (arity 1) ----------------------------------------------------
#: Caller storage leased for a callee value: operand = the callee value's
#: ``ssa_value`` cell (its ``record_member`` cell joins through the binding).
RESULT_STORAGE_LEASE = declare_transform("result_storage_lease", 1)
#: A caller slot appended for a callee formal the call was short by.
FRAME_TAIL_SLOT = declare_transform("frame_tail_slot", 1)
#: A caller clone of linked frame storage (``clone_value`` on a lease).
FRAME_STORAGE_CLONE = declare_transform("frame_storage_clone", 1)
#: The slot an accepted ledger proposal replaces a shared slot with.
REPLACEMENT_SLOT = declare_transform("replacement_slot", 1)
#: ``remap[old_id]`` inside a constructor frame; pool ids and strides.
CONSTRUCTOR_REMAP = declare_transform("constructor_remap", 1)
#: Output index / address constants, derived lengths, literal values,
#: projected element addresses, child pool columns.
FRAME_SCAFFOLD = declare_transform("frame_scaffold", 1)
#: A structural Boolean / membership / load intermediate.
STRUCTURAL_FOLD = declare_transform("structural_fold", 1)
#: One physical leaf of a nested program-abi record (operand = the declared
#: field cell or the owning record's cell).
NESTED_RECORD_PART = declare_transform("nested_record_part", 1)
#: A pooled column of a declared keyed field's rows, and its row record.
DECLARED_ROW_COLUMN = declare_transform("declared_row_column", 1)

# -- reasons -----------------------------------------------------------------
#: The binding walk's final ``else``: the callee formal matched no caller
#: value, literal, default or linked member; storage was leased for it.
STORAGE_MINTED_FROM_ABSENCE = declare_reason("storage_minted_from_absence")
#: ``record_parameter_row_handle``: the abi record declares no ``identity``,
#: so the schema NAME stands in for the row identity.
ROW_IDENTITY_FROM_SCHEMA_NAME = declare_reason("row_identity_from_schema_name")
#: A frame tail completed for a formal no ``argument_binding`` row binds.
FORMAL_UNBOUND_AT_TAIL = declare_reason("formal_unbound_at_tail")
#: ``_linked_caller_member`` found the callee formal a member of no record
#: bound at this call.
MEMBER_NOT_BOUND_AT_CALL = declare_reason("member_not_bound_at_call")
#: An aggregate output whose position the projection table lacks.
AGGREGATE_POSITION_MISSING = declare_reason("aggregate_position_missing")
#: A planning alias built by matching an authored name (``singleton_name_aliases``).
RESIDENCY_FROM_NAME_MATCH = declare_reason("residency_from_name_match")
#: A linker statement whose source value has no ``ssa_value`` / ``canonical_value``
#: cell on the book (a function another lowering built).
FRAME_SOURCE_CELL_ABSENT = declare_reason("frame_source_cell_absent")

# -- facts -------------------------------------------------------------------
_ARGUMENT_BINDING_SOURCE_MISSING = object()


class ArgumentBindingFact(tuple):
    """``(kind, source)`` of one callee formal at one callsite: ``kind`` is
    the binding kind string the call record carries (``caller_value``,
    ``caller_literal``, ``caller_storage``, ``default_literal``), ``source``
    the caller value id or the literal.  A tuple, so every reader that reads
    ``(kind, source)`` pairs off the page keeps reading."""

    __slots__ = ()

    def __new__(cls, kind: Any,
                source: Any = _ARGUMENT_BINDING_SOURCE_MISSING) -> "ArgumentBindingFact":
        if source is _ARGUMENT_BINDING_SOURCE_MISSING:
            # The orbital RK4 reverse-row book and native child-record return
            # test could be pickled but not restored: NEWOBJ supplied one
            # pair while this constructor required two positional fields.
            # Archives written before __getnewargs__ used tuple's NEWOBJ
            # arguments: one exact (kind, source) pair. Restore those two
            # fields, without treating other sequences as a historical fact.
            if type(kind) is not tuple or len(kind) != 2:
                raise TypeError("ArgumentBindingFact requires kind and source")
            kind, source = kind
        return tuple.__new__(cls, (str(kind), source))

    def __getnewargs__(self) -> tuple[Any, Any]:
        return self.kind, self.source

    @property
    def kind(self) -> str:
        return self[0]

    @property
    def source(self) -> Any:
        return self[1]


@dataclass(frozen=True)
class ResidencyFact:
    """One sequence value's resident and kind, and the helper that decided."""

    resident: int
    kind: str
    helper: str


class CallBindingSource(Enum):
    """How the binding walk learned a callee formal's caller value."""

    IDENTITY_ALIAS = "identity_alias"
    DEFAULT_LITERAL = "default_literal"
    DISCOVERY = "discovery"
    OBJECT_CONTEXT = "object_context"


# -- pages: new --------------------------------------------------------------
#: Caller storage leased for one callee value at one call; the fact is the
#: storage's ``ssa_value`` cell.  CONCORD, DERIVED(the callee value's cell).
#: A ``distinct_slot`` lease is its own row, keyed by its serial.
RESULT_STORAGE_BINDING = declare_page("result_storage_binding", (
    RowField("caller", K.SCOPE), RowField("callsite", K.LABEL),
    RowField("callee_value", K.VALUE_ID), RowField("serial", K.INDEX),
), Ref)
#: An input of the binding walk: the caller formal an identity alias names,
#: a Python default, or a discovered linked member.  CONCORD, DERIVED.
CALL_BINDING_INPUT = declare_page("call_binding_input", (
    RowField("caller", K.SCOPE), RowField("callsite", K.LABEL),
    RowField("callee_value", K.VALUE_ID), RowField("source", K.LABEL),
), object)
#: ``_linked_caller_member``'s decision: the caller value a callee formal is
#: at one call, or ``Unresolved(MEMBER_NOT_BOUND_AT_CALL)``.  CONCORD.
LINKED_CALLER_MEMBER = declare_page("linked_caller_member", (
    RowField("caller", K.NAME), RowField("callsite", K.LABEL),
    RowField("callee", K.NAME), RowField("formal", K.VALUE_ID),
), int)
#: Sequence residency per value: REVISE, DERIVED(the value's cell, the
#: operation's cell).  Declared here; the 104 dict writes route to it as
#: each helper is migrated.
SEQUENCE_RESIDENCY = declare_page("sequence_residency", (
    RowField("function", K.NAME), RowField("value", K.VALUE_ID),
), ResidencyFact)

# -- pages: re-declared (census 75, step 7) ----------------------------------
#: One row per binding, qualified by the caller as well as the call-local
#: site. Distinct specialized callers reuse local site IDs and can bind the
#: same callee shell formal to different literals. Fact ``ArgumentBindingFact``
#: or ``Unresolved(STORAGE_MINTED_FROM_ABSENCE)``. Legacy rows written before
#: this step keep ``"binding"`` as their third element with callsite in column.
ARGUMENT_BINDING = declare_page("argument_binding", (
    RowField("callee", K.NAME), RowField("caller", K.NAME),
    RowField("formal", K.VALUE_ID),
    RowField("callsite", K.LABEL),
), ArgumentBindingFact)
ARGUMENT_BINDING_RESOLUTION = declare_page("argument_binding_resolution", (
    RowField("callee", K.SCOPE), RowField("caller", K.SCOPE),
    RowField("formal", K.VALUE_ID), RowField("source", K.VALUE_ID),
), tuple)                              # REVISE (next column)
#: (callsite, callee, formal); CONCORD, DERIVED(the slot's cell, the formal's cell).
FRAME_LEASE = declare_page("frame_lease_link", (
    RowField("caller", K.NAME), RowField("slot", K.VALUE_ID),
), tuple)
#: (slot, kind) or Unresolved(FORMAL_UNBOUND_AT_TAIL); CONCORD.
FRAME_TAIL = declare_page("propagated_frame_tail_concordance", (
    RowField("owner", K.NAME), RowField("callsite", K.LABEL),
    RowField("callee", K.NAME), RowField("formal", K.VALUE_ID),
), tuple)
#: value -> resident under ``mint_scope(("record_storage_alias", symbol))``;
#: REVISE, DERIVED(the ``record_field_resident_concordance`` cell).
RECORD_STORAGE_ALIAS = declare_page("record_storage_alias", (
    RowField("alias_scope", K.SCOPE), RowField("alias", K.VALUE_ID),
), int)
#: (symbol, parameter) for one (symbol, value id); CONCORD, DERIVED(the
#: parameter's ``name_binding`` cells, the record's declaration cell).
RECORD_PARAMETER_VALUE = declare_page("record_parameter_value", (
    RowField("access_scope", K.SCOPE), RowField("symbol_value", K.LABEL),
), tuple)
#: The accumulated roles (read/write/layout/sequence) required of one exact
#: declared record field.  REVISE, DERIVED(the parameter-record declaration,
#: the field access/descriptor cells, and the incumbent role cell).
RECORD_FIELD_ACCESS = declare_page("record_field_access", (
    RowField("access_scope", K.SCOPE), RowField("field_key", K.LABEL),
), frozenset)
#: The retained semantic witness for one role in ``RECORD_FIELD_ACCESS``.
#: CONCORD, DERIVED(the same exact cells that proved the role).
RECORD_FIELD_ACCESS_PATH = declare_page("record_field_access_path", (
    RowField("access_scope", K.SCOPE), RowField("field_key", K.LABEL),
    RowField("role", K.NAME),
), tuple)
#: The identity-independent physical sequence ABI selected for a declared
#: record field.  CONCORD, DERIVED(the record and sequence descriptor cells
#: of every agreeing local view).
RECORD_FIELD_SEQUENCE_VIEW = declare_page("record_field_sequence_view", (
    RowField("access_scope", K.SCOPE),
    RowField("storage_identity", K.NAME),
), tuple)
#: ((symbol, parameter), path prefix, row identity) or
#: Unresolved(ROW_IDENTITY_FROM_SCHEMA_NAME); CONCORD.
RECORD_PARAMETER_ROW_HANDLE = declare_page("record_parameter_row_handle", (
    RowField("access_scope", K.SCOPE), RowField("symbol_value", K.LABEL),
), tuple)
RECORD_FORWARDING_EDGE = declare_page("record_forwarding_edge", (
    RowField("access_scope", K.SCOPE), RowField("edge_key", K.LABEL),
), tuple)                              # REVISE
RECORD_FORWARDING_UNRESOLVED_ACTUAL = declare_page("record_forwarding_unresolved_actual", (
    RowField("access_scope", K.SCOPE), RowField("binding", K.LABEL),
), tuple)                              # CONCORD
#: caller child record for (caller, callsite, callee child record); CONCORD,
#: DERIVED(the bound pair's binding cell, both fields' ``record_member`` cells).
CALL_RECORD_PAIR = declare_page("call_record_pair_concordance", (
    RowField("caller", K.NAME), RowField("callsite", K.LABEL),
    RowField("callee_record", K.VALUE_ID),
), int)
PLANNING_VALUE = declare_page("planning_value_concordance", (
    RowField("function", K.SCOPE), RowField("alias", K.VALUE_ID),
), object)                             # int, None on retirement; REVISE
PLANNING_ALIAS_TRANSITION = declare_page("planning_alias_transition_concordance", (
    RowField("function", K.SCOPE), RowField("alias", K.VALUE_ID),
), tuple)                              # REVISE
ALIAS_APPLICATION = declare_page("alias_application_concordance", (
    RowField("function", K.SCOPE), RowField("block", K.NAME),
    RowField("instruction", K.INDEX), RowField("position", K.INDEX),
), tuple)                              # CONCORD
SCHEDULED_CALL_ARGUMENT = declare_page("scheduled_call_argument", (
    RowField("scope", K.SCOPE), RowField("call_formal", K.LABEL),
), object)                             # the resident SSAValue; REVISE
CALL_LINK_ORDER = declare_page("call_link_order_concordance", (
    RowField("artifact", K.SCOPE), RowField("symbol", K.NAME),
), int)                                # CONCORD
KERNEL_BY_VALUE_FORMAL = declare_page("kernel_by_value_formal_concordance", (
    RowField("callee", K.SCOPE), RowField("formal", K.VALUE_ID),
), str)                                # CONCORD
PHI_EDGE_PROJECTION_PLACEMENT = declare_page("phi_edge_projection_placement_concordance", (
    RowField("function", K.SCOPE), RowField("phi", K.VALUE_ID),
    RowField("position", K.INDEX), RowField("predecessor", K.NAME),
    RowField("value_id", K.VALUE_ID),
), tuple)                              # CONCORD
FORMAL_OCCURRENCE_PRUNED = declare_reason("formal_occurrence_pruned")
#: A positional occurrence published for one physical-call adaptation round
#: is that round's view of call positions; later passes add and remove
#: instructions.  read = (the occurrence, the round's ledger cell).
FORMAL_OCCURRENCE_ROUND_CLOSED = declare_reason("formal_occurrence_round_closed")
PRUNED_CALLEE_FORMAL = declare_page("pruned_callee_formal_concordance", (
    RowField("callee", K.SCOPE), RowField("formal", K.VALUE_ID),
), str)                                # CONCORD
ENTRY_RECORD_HANDLE = declare_page("entry_record_handle_concordance", (
    RowField("function", K.SCOPE), RowField("parameter", K.NAME),
), str)                                # CONCORD
MEMBER_FORMALS = declare_page("member_formals", (
    RowField("function", K.SCOPE), RowField("value_id", K.VALUE_ID),
    RowField("role", K.LABEL),
), tuple)                              # column = aggregate index
FORMAL_ACTUAL = declare_page("formal_actual_concordance", (
    RowField("callee", K.SCOPE), RowField("formal", K.VALUE_ID),
    RowField("caller", K.NAME), RowField("block", K.NAME),
    RowField("instruction", K.INDEX), RowField("position", K.INDEX),
), int)                                # legacy unscoped occurrence; CONCORD
FORMAL_ACTUAL_OCCURRENCE = declare_page("formal_actual_occurrence_concordance", (
    RowField("callee", K.SCOPE), RowField("formal", K.VALUE_ID),
    RowField("caller", K.NAME), RowField("block", K.NAME),
    RowField("instruction", K.INDEX), RowField("position", K.INDEX),
    RowField("caller_scope", K.SCOPE),
), int)                                # DERIVED(actual SSA); exact control rebind REVISE
FORMAL_STORAGE_RESOLUTION = declare_page("formal_storage_resolution", (
    RowField("function", K.SCOPE), RowField("formal", K.VALUE_ID),
), tuple)                              # DERIVED(incoming occurrences); REVISE
#: ``concord_program_abi_frame_transitions``: a formal's provisional frame
#: lease retired by its ProgramABI field, ``(record, field, retired keys)``;
#: CONCORD, DERIVED(the formal's ``ssa_value`` cell).
PROGRAM_ABI_FRAME_TRANSITION = declare_page("program_abi_frame_transition", (
    RowField("function", K.SCOPE), RowField("formal", K.VALUE_ID),
), tuple)
#: ``TransformationLedger`` (routed by ``propose(..., sources=)``): the
#: retained (rule, proof, target) per identity, REVISE; every proposal as an
#: event dict, CONCORD; each rejection once, by its full key, CONCORD.
#: A ledger identity's FIRST decision whose proof cells are not on the book
#: (the proposer's value has no ``ssa_value`` row): the root of that
#: identity's decision chain.  Every later decision derives from the
#: incumbent decision cell; every event derives from the decision it records.
TRANSFORMATION_LEDGER_ROOT = declare_transform("transformation_ledger_root", 0)
TRANSFORMATION_DECISION = declare_page("transformation_decision", (
    RowField("scope", K.SCOPE), RowField("identity", K.LABEL),
), tuple)
TRANSFORMATION_EVENT = declare_page("transformation_event", (
    RowField("scope", K.SCOPE), RowField("serial", K.INDEX),
), dict)
TRANSFORMATION_REJECTION = declare_page("transformation_rejection", (
    RowField("scope", K.SCOPE), RowField("identity", K.LABEL),
    RowField("rule", K.NAME), RowField("proof", K.LABEL),
    RowField("retained_rule", K.NAME), RowField("retained_proof", K.LABEL),
), int)

# ============================================================================
# Step 9, part A: the graphs as views of the book (plan 100, sections 1-2)
# -- owned by the step-9 lane
# ============================================================================

# -- stages ------------------------------------------------------------------
#: A builder that makes a ControlProgram from the graph
#: (``_ordinary_conditional_control_programs``, the loop composer's
#: loop-block construction, ``precompile_to_ssa``'s control-function assembly).
CONTROL_PROGRAM_BUILD = declare_stage("control_program_build")
#: Every rewriter that returns a new ControlProgram tree for an old one
#: (``control_source`` passes, ``_class_surface_ssa_program`` rewriters).
CONTROL_PROGRAM_REWRITE = declare_stage("control_program_rewrite")

# -- transforms: the causes ``_set_operands`` records (plan 70 section 3,
# plan 100 section 1.2).  ``cause`` is recorded by name on the
# ``OperandTransition`` fact; the Append post itself is DERIVED, so arity
# here is documentary (one consumer per edge).
INGEST_EDGE = declare_transform("ingest_edge", 1)
REDUCER_SYNTHESIS = declare_transform("reducer_synthesis", 1)
APPEND_OPERAND = declare_transform("append_operand", 1)
REPLACE_INPUTS = declare_transform("replace_inputs", 1)
REMOVE_NODE = declare_transform("remove_node", 1)
REDIRECT_VALUE = declare_transform("redirect_value", 1)
DISSOLVE_EXPR = declare_transform("dissolve_expr", 1)
DISSOLVE_RETURN = declare_transform("dissolve_return", 1)
DISSOLVE_WRAPPER = declare_transform("dissolve_wrapper", 1)
PARAMETER_INPUT = declare_transform("parameter_input", 1)
FUNCTION_SUBGRAPH_FILTER = declare_transform("function_subgraph_filter", 1)
CANONICAL_RELABEL_OPERANDS = declare_transform("canonical_relabel_operands", 1)
CLASS_TABLE_MEMBER = declare_transform("class_table_member", 1)
PROJECTION_TO_LEAF = declare_transform("projection_to_leaf", 1)
AGGREGATE_MEMBER = declare_transform("aggregate_member", 1)
AGGREGATE_FORMAL_MEMBERS = declare_transform("aggregate_formal_members", 1)
BOUND_RECEIVER = declare_transform("bound_receiver", 1)
SCALAR_INTRINSIC_RECEIVER = declare_transform("scalar_intrinsic_receiver", 1)
CALLSITE_FOLD_REMOVE_NODE = declare_transform("callsite_fold_remove_node", 1)
CALLSITE_FOLD_REPLACE_ALIAS = declare_transform("callsite_fold_replace_alias", 1)
CALLSITE_FOLD_LITERAL = declare_transform("callsite_fold_literal", 1)
CALLSITE_PROJECT_RECORD_FIELD = declare_transform("callsite_project_record_field", 1)
REGION_BOUNDARY_INPUT = declare_transform("region_boundary_input", 1)
UNBROADCAST_CHAIN = declare_transform("unbroadcast_chain", 1)
LOOP_BODY_CLONE = declare_transform("loop_body_clone", 1)
LOOP_MATERIALIZER = declare_transform("loop_materializer", 1)
LOOP_EDGE_REBUILD = declare_transform("loop_edge_rebuild", 1)
LOOP_PARENT_REPLACEMENT = declare_transform("loop_parent_replacement", 1)
LOOP_CONTINUATION_REWIRE_OPERANDS = declare_transform(
    "loop_continuation_rewire_operands", 1,
)
#: A control block with no authored construct (the synthesized conditional
#: of ``_class_surface_ssa_program``, a planner-made loop): plan 100, 2.2.
SYNTHESIZED_CONTROL = declare_transform("synthesized_control", 1)

# -- reasons -----------------------------------------------------------------
#: A control block whose owner cell cannot be named (plan 100, 2.2).
CONTROL_OWNER_UNKNOWN = declare_reason("control_owner_unknown")
#: A region marker whose ``deployment_region`` cell is not on the book.
REGION_CELL_UNROUTED = declare_reason("region_cell_unrouted")
#: ``project_control_regions`` collapsed an empty construct: its placement
#: is withdrawn by an edge, never erased.
COLLAPSED_EMPTY_CONSTRUCT = declare_reason("collapsed_empty_construct")
#: A block row whose fact changed between two rewriters with no source cell
#: the api admits as the cause (same cells, none newer): recorded under the
#: latch so the audit lists the rewriter.
CONTROL_BLOCK_REVISION_UNCAUSED = declare_reason("control_block_revision_uncaused")
#: ``post_control_program`` called for a graph with no ``lexical_read_scope``
#: (step 6's FUNCTION_SCOPE row is not on the tree yet).
CONTROL_FUNCTION_SCOPE_UNKNOWN = declare_reason("control_function_scope_unknown")


# -- facts -------------------------------------------------------------------
class ControlBlockKind(Enum):
    """One member per control block class except ``SequenceBlock`` (a
    container, flattened for placement ordinals)."""

    STATEMENT = "statement"
    CONDITIONAL = "conditional"
    LOOP = "loop"
    WHILE = "while"
    LOOP_CONTROL = "loop_control"
    STATE_MACHINE_TICK = "state_machine_tick"
    PARALLEL_DEPLOYMENT = "parallel_deployment"
    CALL = "call"
    DISPATCH = "dispatch"
    SOURCE_REGION = "source_region"
    CONTROL_BARRIER = "control_barrier"
    RESOURCE_SCOPE = "resource_scope"
    EXTERNAL_REFERENCE_CALL = "external_reference_call"
    NATIVE_TRY = "native_try"
    VALIDATION = "validation"
    SEQUENCE_MUTATION = "sequence_mutation"
    SEQUENCE_QUERY = "sequence_query"
    SCALAR_FIELD_WRITE = "scalar_field_write"
    STREAM_PUBLISH = "stream_publish"


class Arm(Enum):
    """Which arm of its parent a placed block sits in (plan 100, 2.1)."""

    ROOT_SEQUENCE = "root_sequence"
    BODY = "body"
    ORELSE = "orelse"
    CONDITION = "condition"
    ITERABLE = "iterable"
    TARGET = "target"
    CALLEE = "callee"
    CLEANUP = "cleanup"
    HANDLER = "handler"
    FINALBODY = "finalbody"
    CASE = "case"
    DEFAULT = "default"
    LANE = "lane"
    TERMINAL = "terminal"


#: ``Placement.parent`` for a block placed directly under the program root.
ROOT = "root"


@dataclass(frozen=True)
class ControlBlockFact:
    """A control block's identity-bearing fields as CELLS, never the tree.

    ``predicate``: the predicate value's node cell; ``carried``: the
    carried-alias cells (``control_carried_field`` cells when the block
    carries them, else the carried values' node cells); ``sites``: the
    break / continue / return site cells; ``regions``: the
    ``deployment_region`` cells a marker names (empty for a block whose
    region membership is placement, not identity); ``callsite``: the call's
    ``call_binding`` cell; ``extra``: the non-identity payload (``expect_true``,
    ``comparison``, ``schedule_preference``, ``dtype``, ``induction``, ...);
    ``cases``: for a ``StateMachineTick``, the case literals' node cells in
    case order (a literal with no node has no cell here); ``diagnostics``: for
    validation, source-value cells used only by the authored exception message
    and not consumed by native control; ``target``: the resolved thread
    target's source-dispatch-target cell when this is a dispatcher block.
    """

    kind: ControlBlockKind
    predicate: Any
    carried: tuple
    sites: tuple
    regions: tuple
    callsite: Any
    extra: tuple
    cases: tuple = ()
    diagnostics: tuple = ()
    target: Ref | None = None
    # Exact resident mutations, including loop-owned publications. Each entry
    # names canonical target/arguments/effect and the accepted object receipt.
    sequence_mutations: tuple = ()


@dataclass(frozen=True)
class Placement:
    """Where a block sits: its parent block's cell (or ``ROOT``), the arm
    of that parent, and its ordinal among the arm's siblings after
    ``SequenceBlock`` flattening.  ``case`` / ``lane`` index the arm when
    the parent has several of that kind."""

    parent: Any
    arm: Arm
    ordinal: int
    index: int = 0


@dataclass(frozen=True)
class ControlProgramFact:
    """The program-level structure: region cells (or ordinals when no
    ``deployment_region`` row exists), uniform ids, value aliases, the
    anchor region and the specialized conditionals, as cells where the
    book has them."""

    regions: tuple
    uniforms: tuple
    value_aliases: tuple
    anchor_region: Any
    specialized_conditionals: tuple
    root_blocks: tuple
    # Exact resident iterable -> lexical target projections.  The source and
    # target entries are value identity cells, never reconstructed ordinals.
    # Kept last so older serialized facts and positional seed construction
    # retain their field order.
    projected_iterable_bindings: tuple = ()
    # Ordinary iterable targets need the same exact identity receipt as
    # projected rows; this records the existing control relation, not ownership.
    iterable_bindings: tuple = ()


#: ``CONTROL_PROGRAM.program`` for the shell's one program.
SHELL = "shell"

# -- pages -------------------------------------------------------------------
CONTROL_BLOCK = declare_page("control_block", (
    RowField("function_scope", K.SCOPE), RowField("kind", K.LABEL),
    RowField("owner", K.PAGE_REF),
), ControlBlockFact)                   # CONCORD; a changed fact is a REVISE with its cause
CONTROL_BLOCK_PLACEMENT = declare_page("control_block_placement", (
    RowField("function_scope", K.SCOPE), RowField("block", K.PAGE_REF),
), Placement)                          # Placement | Unresolved; REVISE
CONTROL_PROGRAM = declare_page("control_program", (
    RowField("function_scope", K.SCOPE), RowField("program", K.LABEL),
), ControlProgramFact)                 # REVISE

# ----------------------------------------------------------------------------
# Step 9 Part B: emission as the last layer (plan 100, section 4).  Writers:
# ``emission_concordance.py`` (the recorder and the artifact helpers), called
# beside every append of ``ssa_c_backend`` (and the other backends as they
# are routed).  The function element of a unit / function row is the
# function's SYMBOL: a planned region carries its root's control scope, so
# the value scope cannot key one function's rows (see the module docstring
# of ``emission_concordance``).
# ----------------------------------------------------------------------------

# -- stages ------------------------------------------------------------------
EMISSION_C = declare_stage("emission_c")
EMISSION_LLVM = declare_stage("emission_llvm")
EMISSION_FORTRAN = declare_stage("emission_fortran")
EMISSION_WASM = declare_stage("emission_wasm")
EMISSION_WGSL = declare_stage("emission_wgsl")
EMISSION_JAVASCRIPT = declare_stage("emission_javascript")
#: ``compile`` / ``compile_standalone`` / ``write``: the files and the
#: command made from the module text.
ARTIFACT_BUILD = declare_stage("artifact_build")
#: ``ssa_llvm_backend._annotate_noalias``: rewrites a define line after its
#: FUNCTION_HEADER unit was posted (the unit is revised under this stage).
LLVM_NOALIAS_ANNOTATION = declare_stage("llvm_noalias_annotation")

# -- reasons -----------------------------------------------------------------
#: A unit spells an SSA value whose identity cell no pass posted (the
#: worklist of plan 100, 4.1 item 2).
VALUE_WITHOUT_IDENTITY_CELL = declare_reason("value_without_identity_cell")
#: The module reached a backend with no attached book (plan 100, R9.2).
NO_BOOK_AT_EMISSION = declare_reason("no_book_at_emission")
#: A BLOCK_LABEL unit while ``ssa_block`` (plan 100, 2.6) is not posted.
BLOCK_ORIGIN_UNROUTED = declare_reason("block_origin_unrouted")
#: ``emission_function`` posted before its units (revised by ``finish``).
FUNCTION_TEXT_PENDING = declare_reason("function_text_pending")
#: A linked LLVM piece whose own MODULE_TEXT is not on this book.
PIECE_ARTIFACT_UNROUTED = declare_reason("piece_artifact_unrouted")
WASM_REGION_UNROUTED = declare_reason("wasm_region_unrouted")
#: An instruction another unit spells (an aggregate projection bound by
#: its call): its own row reads the binding unit.
UNIT_ELIDED = declare_reason("unit_elided")
# ``NO_FUNCTION_SCOPE`` is declared in the step-8 block above.

# -- transforms --------------------------------------------------------------
#: A value ``with_native_sgd_loop`` / ``with_native_adam_loop`` mints for
#: its wrapper (operand: the wrapped root's function cell).
NATIVE_LOOP_WRAPPER_VALUE = declare_transform("native_loop_wrapper_value", 1)
#: The root of kernel / library text a backend pulls in by symbol
#: (``extract_llvm_function``, the intrinsic table, a bounded constant's
#: helper): authored input, as a source span is; no operands.
AUTHORED_KERNEL_TEXT = declare_transform("authored_kernel_text", 0)


# -- facts -------------------------------------------------------------------
class Backend(Enum):
    C_SCALAR = "c_scalar"
    C_MODULE = "c_module"
    LLVM_SCALAR = "llvm_scalar"
    LLVM_MODULE = "llvm_module"
    FORTRAN = "fortran"
    WASM_WAT = "wasm_wat"
    WASM_BINARY = "wasm_binary"
    WGSL = "wgsl"
    JAVASCRIPT = "javascript"


class UnitKind(Enum):
    FUNCTION_HEADER = "function_header"
    FORMAL = "formal"
    BLOCK_LABEL = "block_label"
    STATEMENT = "statement"
    INLINED_EXPRESSION = "inlined_expression"
    LITERAL = "literal"
    PHI_EDGE_ASSIGNMENT = "phi_edge_assignment"
    BRANCH = "branch"
    RETURN = "return"
    CALL = "call"
    DECLARATION = "declaration"
    OUTPUT_STORE = "output_store"
    TABLE = "table"
    PROTOTYPE = "prototype"
    #: A kernel / library definition or declaration pulled in by symbol.
    KERNEL_TEXT = "kernel_text"


class ArtifactPart(Enum):
    """``emission_artifact.part``: a member, or ``(member, detail...)`` --
    ``(PIECE_FILE, symbol)``, ``(SOURCE_FILE, "host")``, and any part of a
    standalone build suffixed ``"standalone"``."""

    MODULE_TEXT = "module_text"
    SOURCE_FILE = "source_file"
    PIECE_FILE = "piece_file"
    COMPILE_COMMAND = "compile_command"
    LIBRARY = "library"
    BINARY = "binary"
    API_CONTRACT = "api_contract"
    BUFFER_ORDER = "buffer_order"
    RUNTIME_ABI = "runtime_abi"
    OWNED_RESULT_RELEASE = "owned_result_release"
    #: ``(symbol, LLVM_MODULE, KERNEL_SOURCE)``: the authored text of a
    #: kernel pulled in by symbol, NOVEL(AUTHORED_KERNEL_TEXT).
    KERNEL_SOURCE = "kernel_source"


class NativeLoop(Enum):
    """Which native loop wrapper keys a wrapper's rows ``(symbol, loop)``."""

    SGD = "sgd"
    ADAM = "adam"


@dataclass(frozen=True)
class NativeLoopValue:
    """One id a native loop wrapper minted for its own buffer: its role
    (``steps``, ``first_moment``, ...) and the parameter it serves."""

    role: str
    parameter: int | None


@dataclass(frozen=True)
class EmittedUnit:
    """``text``: the exact line(s) appended (for LITERAL / INLINED_EXPRESSION
    the expression inlined, which has no line of its own); ``spelling``: the
    token the unit binds its result to (``t{id}``), "" when none."""

    kind: UnitKind
    text: str
    spelling: str


@dataclass(frozen=True)
class FunctionEmission:
    symbol: str
    unit_count: int
    text_sha256: str


@dataclass(frozen=True)
class ArtifactFact:
    """Never the text: its hash and length, and where it went (path parts,
    or the command tuple)."""

    sha256: str
    byte_length: int
    location: tuple


class ProgramAbiSlotRole(Enum):
    """Which physical slot of a declared field a formal is: the payload, or
    the Boolean presence slot an optional field carries beside it (both are
    marked by the formal's ProgramABI accounting and share the field name)."""

    PAYLOAD = "payload"
    PRESENCE = "presence"


@dataclass(frozen=True)
class ProgramAbiSlot:
    """The host-facing facts of one ProgramABI slot of an emitted entry.

    ``value_id``: the root formal that is the slot's resident (the written
    slot wins, then a direct slot over a callsite-forwarded alias, then
    argument order).  ``buffer_index``: its position in ``void **buffers``,
    None when the resident is not a public buffer.  ``dtype``: the public
    buffer's storage dtype.  ``shape`` / ``count``: the declared extent (the
    formal's ``ssa_value`` cell); ``count`` None when the declaration is not
    a static extent.  ``capacity``: the elements the entry may touch (the
    BUFFER_ORDER cell's shape), at least ``count`` for a host to allocate.
    ``aliases``: the other root formals claiming the same slot."""

    value_id: int
    buffer_index: Any
    dtype: str
    shape: tuple
    count: Any
    capacity: Any
    written: bool
    storage: Any
    aliases: tuple


class LayoutKind(Enum):
    """What a public buffer of an entry is to a host: a field of a declared
    record parameter, a bare scalar parameter, or neither (an output or
    workspace buffer no ProgramABI slot names)."""

    FIELD = "field"
    SCALAR = "scalar"
    OTHER = "other"


@dataclass(frozen=True)
class LayoutBuffer:
    """One public buffer of an entry's API_CONTRACT, at ``buffer_index`` of
    ``void **buffers``.  ``parameter`` / ``field`` / ``role`` are the
    ProgramABI slot the buffer is the resident of (None for ``OTHER``;
    ``field`` None for a bare parameter); ``count``: the declared elements,
    ``capacity``: the elements the entry may touch (a host allocates at
    least this); ``itemsize`` in bytes."""

    parameter: Any
    field: Any
    role: Any
    buffer_index: int
    dtype: str
    count: int
    capacity: int
    itemsize: int
    kind: LayoutKind
    written: bool


# -- pages -------------------------------------------------------------------
EMISSION_UNIT = declare_page("emission_unit", (
    RowField("function", K.SCOPE), RowField("backend", K.LABEL),
    RowField("unit", K.INDEX),
), EmittedUnit)                        # EmittedUnit | Unresolved(UNIT_ELIDED); CONCORD (REVISE on re-emission)
EMISSION_FUNCTION = declare_page("emission_function", (
    RowField("function", K.SCOPE), RowField("backend", K.LABEL),
), FunctionEmission)                   # Unresolved(FUNCTION_TEXT_PENDING) then FunctionEmission; REVISE
EMISSION_ARTIFACT = declare_page("emission_artifact", (
    RowField("artifact", K.NAME), RowField("backend", K.LABEL),
    RowField("part", K.LABEL),
), ArtifactFact)                       # REVISE
NATIVE_LOOP_VALUE = declare_page("native_loop_value", (
    RowField("wrapper", K.SCOPE), RowField("value", K.VALUE_ID),
), NativeLoopValue)                    # NOVEL(NATIVE_LOOP_WRAPPER_VALUE); CONCORD
#: One row per ProgramABI slot of an emitted entry: ``(entry symbol,
#: backend, parameter, field, role)`` -> ``ProgramAbiSlot``.  ``field`` is
#: None for a bare parameter slot (``round_dt``); ``role`` is a
#: ``ProgramAbiSlotRole``.  The backend keeps one entry's C and LLVM
#: emissions apart (each has its own buffer order and dtype spelling); the
#: parameter keeps ``state.dt`` and ``targets.dt`` apart; the role keeps an
#: optional field's payload and presence slots apart.  REVISE, DERIVED(the
#: resident's and every alias's ``ssa_value`` cell, a bare parameter's
#: ``function_parameter`` cell, the entry's BUFFER_ORDER cell).  Writers:
#: ``emission_concordance.post_program_abi_field_slots`` (C and LLVM module
#: emission).  The host-facing layout is read from these rows; the header
#: and every host accessor are artifacts made from them.
PROGRAM_ABI_FIELD_SLOT = declare_page("program_abi_field_slot", (
    RowField("entry", K.NAME), RowField("backend", K.LABEL),
    RowField("parameter", K.NAME), RowField("field", K.LABEL),
    RowField("role", K.LABEL),
), ProgramAbiSlot)

# ----------------------------------------------------------------------------
# Step 9 identities: the cells upstream of emission (plan 100, 2.6 and 4.1
# item 2).  Writers: ``precompile_to_ssa`` -- ``_ControlSSABuilder.new_block``
# (every SSA block the control builder makes) and the planned-region assembly
# of ``lower_control_sections_to_ssa`` (the region's one block and the
# ``ssa_value`` row of every value the region body produces).  Reader:
# ``ssa_record_return_state.ssa_block_identity_cell``.
#
# ``ssa_block`` is keyed (function scope, function symbol, label): a planned
# region carries its root's control scope (step 6), so the scope alone would
# put the root's ``entry`` and the region's ``entry`` on one row -- the same
# reason step 9 Part B keys emission rows by the symbol.
# ----------------------------------------------------------------------------

#: The SSA block's role in the construct that made it: one member per block
#: stem ``_ControlSSABuilder.new_block`` is called with (the label is the stem,
#: suffixed ``.N`` for the N-th repeat).
class SSABlockKind(Enum):
    SYNC_READY = "sync_ready"
    SYNC_FAILED = "sync_failed"
    SYNC_CLEANUP = "sync_cleanup"
    SYNC_MERGE = "sync_merge"
    SYNC_NOTIFY_HEADER = "sync_notify_header"
    SYNC_NOTIFY_SELECT = "sync_notify_select"
    SYNC_NOTIFY_BODY = "sync_notify_body"
    EXCEPTION_FAULT_EXIT = "exception_fault_exit"
    ENTRY = "entry"
    FUNCTION_EXIT = "function_exit"
    IF_TRUE = "if_true"
    IF_FALSE = "if_false"
    IF_MERGE = "if_merge"
    LOOP_HEADER = "loop_header"
    LOOP_BODY = "loop_body"
    LOOP_LATCH = "loop_latch"
    LOOP_EXIT = "loop_exit"
    WHILE_HEADER = "while_header"
    WHILE_BODY = "while_body"
    WHILE_LATCH = "while_latch"
    WHILE_EXIT = "while_exit"
    LOOP_CONTROL_NEXT = "loop_control_next"
    UNREACHABLE_LOOP_CONTROL = "unreachable_loop_control"
    RETURN_CONTROL_NEXT = "return_control_next"
    RETURN_EDGE = "return_edge"
    UNREACHABLE_RETURN_CONTROL = "unreachable_return_control"
    RESOURCE_EXIT = "resource_exit"
    RESOURCE_EXIT_NEXT = "resource_exit_next"
    VALIDATION_PASS = "validation_pass"
    VALIDATION_FAIL = "validation_fail"
    FAILURE_EXIT = "failure_exit"
    FAILURE_CONTINUE = "failure_continue"
    FAILURE_JOIN = "failure_join"
    STATE_CASE = "state_case"
    STATE_NEXT = "state_next"
    STATE_MERGE = "state_merge"
    CHILD_TABLE_LIVE = "child_table_live"
    TABLE_ROW_LIVE = "table_row_live"
    MAPPING_SETDEFAULT_FOUND = "mapping_setdefault_found"
    MAPPING_SETDEFAULT_MISSING = "mapping_setdefault_missing"
    MAPPING_SETDEFAULT_MERGE = "mapping_setdefault_merge"
    SEQUENCE_MUTATION_SELECTED = "sequence_mutation_selected"
    SEQUENCE_MUTATION_SKIPPED = "sequence_mutation_skipped"
    SEQUENCE_MUTATION_MERGE = "sequence_mutation_merge"
    SEQUENCE_MAXIMUM_SELECTED = "sequence_maximum_selected"
    SEQUENCE_MAXIMUM_RETAINED = "sequence_maximum_retained"
    SEQUENCE_MAXIMUM_MERGE = "sequence_maximum_merge"
    SEQUENCE_MAXIMUM_HEADER = "sequence_maximum_header"
    SEQUENCE_MAXIMUM_BODY = "sequence_maximum_body"
    SEQUENCE_MAXIMUM_LOOP_SELECTED = "sequence_maximum_loop_selected"
    SEQUENCE_MAXIMUM_LOOP_RETAINED = "sequence_maximum_loop_retained"
    SEQUENCE_MAXIMUM_LATCH = "sequence_maximum_latch"
    SEQUENCE_MAXIMUM_EXIT = "sequence_maximum_exit"
    SEQUENCE_SUM_HEADER = "sequence_sum_header"
    SEQUENCE_SUM_BODY = "sequence_sum_body"
    SEQUENCE_SUM_EXIT = "sequence_sum_exit"
    SEQUENCE_COUNT_HEADER = "sequence_count_header"
    SEQUENCE_COUNT_BODY = "sequence_count_body"
    SEQUENCE_COUNT_LATCH = "sequence_count_latch"
    SEQUENCE_COUNT_EXIT = "sequence_count_exit"
    SEQUENCE_INDEX_HEADER = "sequence_index_header"
    SEQUENCE_INDEX_BODY = "sequence_index_body"
    SEQUENCE_INDEX_LATCH = "sequence_index_latch"
    SEQUENCE_INDEX_EXIT = "sequence_index_exit"
    SEQUENCE_INDEX_FOUND = "sequence_index_found"
    SEQUENCE_INDEX_MISSING = "sequence_index_missing"
    SEQUENCE_ANY_HEADER = "sequence_any_header"
    SEQUENCE_ANY_BODY = "sequence_any_body"
    SEQUENCE_ANY_LATCH = "sequence_any_latch"
    SEQUENCE_ANY_EXIT = "sequence_any_exit"
    SEQUENCE_QUERY_SELECTED = "sequence_query_selected"
    SEQUENCE_QUERY_DEFAULTED = "sequence_query_defaulted"
    SEQUENCE_QUERY_MERGE = "sequence_query_merge"
    SEQUENCE_POP_SELECTED = "sequence_pop_selected"
    SEQUENCE_POP_EMPTY = "sequence_pop_empty"
    SEQUENCE_INDEX_IN_RANGE = "sequence_index_in_range"
    SEQUENCE_INDEX_OUT_OF_RANGE = "sequence_index_out_of_range"
    SEQUENCE_REMOVE_SCAN = "sequence_remove_scan"
    SEQUENCE_REMOVE_COMPARE = "sequence_remove_compare"
    SEQUENCE_REMOVE_NEXT = "sequence_remove_next"
    SEQUENCE_REMOVE_SHIFT = "sequence_remove_shift"
    SEQUENCE_REMOVE_SHIFT_ROW = "sequence_remove_shift_row"
    SEQUENCE_REMOVE_SHIFT_NEXT = "sequence_remove_shift_next"
    SEQUENCE_REMOVE_STORE_LENGTH = "sequence_remove_store_length"
    SEQUENCE_REMOVE_ABSENT = "sequence_remove_absent"
    SEQUENCE_REMOVE_COMPLETE = "sequence_remove_complete"
    SEQUENCE_HELPER = "sequence_helper"


#: A block made while lowering a control block that has no ``control_block``
#: row (a container's child the program poster could not own, a
#: ``StateMachineTick``): the fact is ``Unresolved`` and reads the nearest
#: enclosing control cell (else the program / function root cell).
SSA_BLOCK_OWNER_UNROUTED = declare_reason("ssa_block_owner_unrouted")
#: A planned-region value whose id carries the MINTED flag but whose minter
#: posted no mint record (``hierarchical_plan``'s variadic min/max fold,
#: ``fresh_like``): its ``ssa_value`` row is posted origin MINTED and
#: Unsourced with this reason, so the worklist names the minter's gap.
REGION_VALUE_MINT_UNRECORDED = declare_reason("region_value_mint_unrecorded")

#: ``tensor_ssa_lowering.lower_tensor_calls_to_repository_ssa``: replaces
#: tensor operations with explicit kernel calls.
TENSOR_SSA_LOWERING = declare_stage("tensor_ssa_lowering")
#: A value that lowering mints (a kernel's static shape / opcode / stride
#: constant, an ``extent``, a call result buffer): NOVEL on ``ssa_value``
#: from the cell of the tensor operation being lowered (its result's
#: ``ssa_value`` cell, else its first argument's), else the function root.
TENSOR_LOWERING_VALUE = declare_transform("tensor_lowering_value", 1)

SSA_BLOCK = declare_page("ssa_block", (
    RowField("function_scope", K.SCOPE), RowField("function", K.NAME),
    RowField("label", K.LABEL),
), SSABlockKind)                       # SSABlockKind | Unresolved(SSA_BLOCK_OWNER_UNROUTED); CONCORD

# ----------------------------------------------------------------------------
# Symbolic equation outputs (orbital benchmark, work item 1: matrices and
# complicated left-hand sides).  Writer: ``symbolic_equation_compiler.
# compile_sympy_equations``.  Each authored Equality is a NOVEL root on
# ``symbolic_equation`` keyed by (program, equation index); every declared
# output the equation produces -- one per component of a matrix lhs, one for
# a scalar lhs -- is DERIVED from that equation's cell, its fact naming the
# equation index, the component index and the form (assignment to a declared
# name, or the residual ``lhs - rhs`` of a non-name lhs).  ``program`` is
# (law name, digest of the authored set), so two different sets compiled
# under one name never share a row.
# ----------------------------------------------------------------------------

class SymbolicOutputForm(Enum):
    #: lhs is a declared name (a Symbol, or an element of a MatrixSymbol):
    #: the output is the rhs.
    ASSIGNMENT = "assignment"
    #: lhs is any other expression: the output is the residual lhs - rhs,
    #: zero where the equation holds.
    RESIDUAL = "residual"


@dataclass(frozen=True)
class SymbolicEquationFact:
    srepr_sha256: str
    lhs_shape: tuple


@dataclass(frozen=True)
class SymbolicOutputFact:
    equation_index: int
    component: tuple
    form: SymbolicOutputForm


SYMBOLIC_EQUATION = declare_page("symbolic_equation", (
    RowField("program", K.SCOPE), RowField("equation", K.INDEX),
), SymbolicEquationFact)               # NOVEL(INGEST_SOURCE) root; CONCORD
SYMBOLIC_EQUATION_OUTPUT = declare_page("symbolic_equation_output", (
    RowField("program", K.SCOPE), RowField("output", K.NAME),
), SymbolicOutputFact)                 # DERIVED(symbolic_equation cell); CONCORD

# ----------------------------------------------------------------------------
# SymPy ingestion and graph-native differentiation (collocation Jacobian,
# docs/DIFFERENTIATION_FEASIBILITY_2026-10-02.md item 1).
#
# Writers: ``symbolic_process_graph.ingest_sympy_expression(s)`` mints the
# graph's ``ingestion_value_scope`` (as ``graph_express2.build_from_ast``
# does) and posts, per ingested expression, one ``symbolic_ingested_
# expression`` row -- DERIVED from the caller's equation cell (the
# ``symbolic_equation_output`` cell ``compile_sympy_equations`` posts) or a
# NOVEL(INGEST_SOURCE) root when the caller has no equation -- and one
# ``symbolic_subexpression`` row per distinct authored subexpression, keyed
# by the argument path of its first occurrence and DERIVED from its parent's
# cell.  Every node's ``ingestion_value`` row is DERIVED from the cells of the
# authored subexpression it ingests (every expression it occurs in), or of
# the innermost authored subexpression whose ingestion made it (a pairwise
# fold link, a respelling, a declared lowering).  Only the construction
# envelope has no source: ``Unsourced(SYNTHESIZED_NO_SOURCE)``.
#
# ``process_graph_autograd``: the backward graph mints its own scope; each
# adjoint node is NOVEL(ADJOINT_OF, (forward node's cell,)) at stage ADJOINT.
# A forward graph with no identity scope has no cell to name:
# ``Unsourced(FORWARD_GRAPH_UNSCOPED)``.  ``fuse_forward_loss_backward``
# mints the motion's scope; every motion row is DERIVED from the forward or
# backward cell it was copied from (stage FORWARD_LOSS_BACKWARD_FUSION).
# ----------------------------------------------------------------------------

ADJOINT = declare_stage("adjoint")
FORWARD_LOSS_BACKWARD_FUSION = declare_stage("forward_loss_backward_fusion")

#: An adjoint node made for one forward node by its backward rule (the
#: seed, the rule call and its result projections, rule constants, gradient
#: accumulation, shape reductions).  Operand: the forward node's cell.
ADJOINT_OF = declare_transform("adjoint_of", 1)

FORWARD_GRAPH_UNSCOPED = declare_reason("forward_graph_unscoped")

# Exact graph mathematics: one source/output receipt before symbolic ingestion.
# The importer derives every resulting expression/node from these cells.
GRAPH_MATH = declare_stage("graph_math")
GRAPH_MATH_SOURCE = declare_transform("graph_math_source", 0)

# An unresolved symbolic function application is an exact socket in an
# already-ingested ProcessGraph.  Splicing copies each required body value
# into that occurrence.  The new value is novel from two identities: the
# application being replaced and the exact body value being copied.
GRAPH_FUNCTION_SPLICE_STAGE = declare_stage("graph_function_splice")
GRAPH_FUNCTION_SPLICE = declare_transform("graph_function_splice", 2)


@dataclass(frozen=True)
class GraphFunctionSocketFact:
    function_identity: str
    body_scope: Any
    parameter_ids: tuple[int, ...]
    argument_ids: tuple[int, ...]
    body_output_id: int
    replacement_id: int


GRAPH_FUNCTION_SOCKET = declare_page("graph_function_socket", (
    RowField("ingestion_scope", K.SCOPE), RowField("call", K.VALUE_ID),
), GraphFunctionSocketFact)            # NOVEL(call, body output); CONCORD


@dataclass(frozen=True)
class MathOutputFact:
    operation: str
    shape: tuple[int, ...]
    component: int
    expression: str


GRAPH_MATH_OUTPUT = declare_page("graph_math_output", (
    RowField("scope", K.SCOPE), RowField("component", K.INDEX),
), MathOutputFact)                     # DERIVED(source nodes) | NOVEL(authored function)


@dataclass(frozen=True)
class SymbolicExpressionFact:
    #: The declared output name the expression is ingested for.
    output: str


@dataclass(frozen=True)
class SymbolicSubexpressionFact:
    #: The SymPy head of the subexpression (``type(value).__name__``).
    head: str


SYMBOLIC_INGESTED_EXPRESSION = declare_page("symbolic_ingested_expression", (
    RowField("ingestion_scope", K.SCOPE), RowField("expression", K.INDEX),
), SymbolicExpressionFact)             # DERIVED(equation cell) | NOVEL(INGEST_SOURCE) root; CONCORD
SYMBOLIC_SUBEXPRESSION = declare_page("symbolic_subexpression", (
    RowField("ingestion_scope", K.SCOPE), RowField("expression", K.INDEX),
    RowField("path", K.LABEL),
), SymbolicSubexpressionFact)          # DERIVED(parent subexpression / expression cell); CONCORD

# ----------------------------------------------------------------------------
# External functions (orbital work item 3, ``external_functions``).
#
# Writer: ``external_functions.post_external_functions`` (called by
# ``compile_sympy_equations``).  Each undefined SymPy Function an equation set
# applies is an ``external_function`` row NOVEL(DECLARE_EXTERNAL_FUNCTION,
# (the first applying equation's cell,)) with a minted id; its
# ``external_function_name`` row (program, name) records that id, DERIVED
# from the external cell, so a second post of the program reuses it.  Every
# distinct application in a declared output is an ``external_callsite`` row
# DERIVED from the external cell and the output cell.
# ----------------------------------------------------------------------------

#: An undefined Function declared as a runtime-supplied external.  Operand:
#: the cell of the equation that first applies it.
DECLARE_EXTERNAL_FUNCTION = declare_transform("declare_external_function", 1)


@dataclass(frozen=True)
class ExternalFunctionFact:
    name: str
    arity: int


@dataclass(frozen=True)
class ExternalFunctionNameFact:
    #: The minted id of the external's ``external_function`` row.
    external_id: int


@dataclass(frozen=True)
class ExternalCallsiteFact:
    external: str
    arity: int


EXTERNAL_FUNCTION = declare_page("external_function", (
    RowField("program", K.SCOPE), RowField("external", K.VALUE_ID),
), ExternalFunctionFact)               # NOVEL(DECLARE_EXTERNAL_FUNCTION, equation cell); CONCORD
EXTERNAL_FUNCTION_NAME = declare_page("external_function_name", (
    RowField("program", K.SCOPE), RowField("name", K.NAME),
), ExternalFunctionNameFact)           # DERIVED(external_function cell); CONCORD
@dataclass(frozen=True)
class ExternalDerivativeFact:
    #: The external the host declares as this external's derivative.
    derivative: str


EXTERNAL_DERIVATIVE = declare_page("external_derivative", (
    RowField("program", K.SCOPE), RowField("name", K.NAME),
), ExternalDerivativeFact)             # DERIVED(external cell, derivative external cell); CONCORD
EXTERNAL_CALLSITE = declare_page("external_callsite", (
    RowField("program", K.SCOPE), RowField("output", K.NAME),
    RowField("call", K.LABEL),
), ExternalCallsiteFact)               # DERIVED(external cell, output cell); CONCORD

# ----------------------------------------------------------------------------
# Indexed-store sites (name-arm alias lane, 2026-10-03).
#
# Writer: the reducer's indexed assignment (``bind_target``, ``ast.Subscript``)
# when the store cannot be the authored target's own node (``m[:2] -= t``:
# the target Subscript is the read).  The store's identity is one
# ``indexed_store_site`` row NOVEL(INDEXED_STORE_SITE, (target span cell,
# effect cell)) with a minted id; the effect cell is the one node cell (or
# ``cell_set`` row) of the nodes at the authored effect (the target read and
# the stored value).  The store node's ``ingestion_value`` row is DERIVED
# from the site cell.  Readers (branch membership, placement) reach the span
# only through that edge; the span orders, the cell identifies.
# ----------------------------------------------------------------------------

#: An indexed store with no authored node of its own.  Operands: the
#: ``source_span`` cell of the authored target, the effect cell.
INDEXED_STORE_SITE_MINT = declare_transform("indexed_store_site", 2)


@dataclass(frozen=True)
class IndexedStoreSiteFact:
    #: The ``source_span`` cell of the authored store target.
    span: Ref


INDEXED_STORE_SITE = declare_page("indexed_store_site", (
    RowField("reduction_scope", K.SCOPE), RowField("site", K.VALUE_ID),
), IndexedStoreSiteFact)               # NOVEL(INDEXED_STORE_SITE_MINT); CONCORD

# ----------------------------------------------------------------------------
# Storage roots (name-arm alias lane, 2026-10-03; coordinator decision).
#
# Writer: ``precompile_to_ssa.lower_control_sections_to_ssa``, before the
# variant-payload classification.  One ``storage_root`` row per value the
# classification reads, in the control function's scope:
# - FORMAL: a parameter's (or the receiver's) own storage, a root
#   NOVEL(STORAGE_FORMAL, (its version-0 ``name_binding`` cell or its
#   ``canonical_value`` cell,));
# - PRODUCED: new storage made by an instruction, a root
#   NOVEL(STORAGE_PRODUCED, (the result's ``canonical_value`` cell,));
# - VIEW: an index / element / store version / alias of another value's
#   storage, DERIVED from that value's ``storage_root`` cell.
# Reader: the classification.  A value is a "payload left as a direct method
# input" iff its root, walked along DERIVED edges on this page, is FORMAL.
# A value with no producer the writer can name is ``Unresolved``.
# ----------------------------------------------------------------------------


class StorageRootKind(Enum):
    FORMAL = "formal"
    PRODUCED = "produced"
    VIEW = "view"


@dataclass(frozen=True)
class StorageRootFact:
    kind: StorageRootKind


STORAGE_ROOT_STAGE = declare_stage("storage_root")
STORAGE_FORMAL = declare_transform("storage_formal", 1)
STORAGE_PRODUCED = declare_transform("storage_produced", 1)
#: The writer could name no producer cell for a value (no canonical row).
STORAGE_PRODUCER_UNROUTED = declare_reason("storage_producer_unrouted")
#: A value the classification reads that no instruction of this function
#: produces and that is no parameter (a control-produced value).
STORAGE_ROOT_UNKNOWN = declare_reason("storage_root_unknown")

STORAGE_ROOT = declare_page("storage_root", (
    RowField("function_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), StorageRootFact)                    # FORMAL/PRODUCED NOVEL, VIEW DERIVED; CONCORD


class ParameterAbiKind(Enum):
    """A parameter's declared ProgramABI storage kind.  Members spell the
    contract's own ``storage`` vocabulary; a spelling outside it is posted
    ``Unresolved``."""

    SCALAR = "scalar"
    SPAN = "span"
    RECORD = "record"
    KEYED = "keyed"
    SEQUENCE = "sequence"
    TABLE = "table"
    REFERENCE = "reference"


#: Whether the execution contract admits a call through a stored callable
#: field as a host callback (``turing-host-callback-v1``).  A host callback
#: calls code the host process owns -- a live Python interpreter, when the
#: host is Python -- through a pointer handed in at run time, so only a
#: field the contract names in ``python_callback_whitelist``, under a
#: Python-hosted contract that keeps callbacks (``host_runtime: python``,
#: ``python_callbacks: contract_only``, ``require_full_native: false``), is
#: admitted.  Row: the field, the contract's three deciding fields and
#: whether the whitelist names the field.
#: Fact: ``"admit"`` or the refusal.  NOVEL(HOST_CALLBACK_ADMISSION_DECISION);
#: CONCORD.  Writer and reader: ``fortran_c_shell._host_callback_admission``.
HOST_CALLBACK_ADMISSION_DECISION = declare_transform("host_callback_admission", 0)
HOST_CALLBACK_ADMISSION = declare_page("host_callback_admission", (
    RowField("owner", K.NAME), RowField("field", K.NAME),
    RowField("host_runtime", K.LABEL), RowField("python_callbacks", K.LABEL),
    RowField("require_full_native", K.LABEL), RowField("whitelisted", K.LABEL),
), str)

#: The extraction contract declares a parameter's ABI kind at the function
#: signature.  Operand: the parameter's version-0 ``name_binding`` cell.
PARAMETER_ABI_DECLARATION = declare_transform("parameter_abi_declaration", 1)
#: No declaration (contract or record ABI) names this parameter.
PARAMETER_ABI_UNDECLARED = declare_reason("parameter_abi_undeclared")

#: Writer: ``precompile_to_ssa.post_parameter_abi_kinds`` at the control
#: handoff; reader: the variant-payload rule (a FORMAL storage root makes a
#: row column only when its formal is RECORD or undeclared).
PARAMETER_ABI_KIND = declare_page("parameter_abi_kind", (
    RowField("read_scope", K.SCOPE), RowField("parameter", K.NAME),
), ParameterAbiKind)                   # NOVEL(PARAMETER_ABI_DECLARATION) | Unresolved; CONCORD

#: An annotated parameter's class joined to the contract record that
#: declares it (user decision (A), 2026-10-03): DERIVED(the
#: ``parameter_annotation`` cell, the ``class_declaration`` cell the
#: annotation names in its module, the ``source_record_class_concordance``
#: cell derived from that class's span).  The fact is the contract record's
#: identity; two names for one class are one identity through these edges.
#: Writer and reader: ``fortran_c_shell`` (record ABI selection, the
#: record-forwarding identity check).
PARAMETER_RECORD_CLASS = declare_page("parameter_record_class", (
    RowField("module", K.SCOPE), RowField("function", K.NAME),
    RowField("parameter", K.NAME),
), str)                                # DERIVED; CONCORD

#: The incoming slot of a declared record parameter's mutable scalar field
#: that is written but never read (``item.momentum = v``): minted at the
#: control handoff (the write's Store needs a destination before record-ABI
#: materialization runs) and adopted by materialization as the field's
#: formal.  Fact: the minted SSA id, DERIVED from its ``ssa_value`` cell.
RECORD_FIELD_INCOMING_SLOT = declare_page("record_field_incoming_slot", (
    RowField("function", K.NAME), RowField("parameter", K.NAME),
    RowField("field", K.NAME),
), int)                                # DERIVED; CONCORD

@dataclass(frozen=True)
class ReceiverFieldSlotReadFact:
    """The receiver slot a field read was lowered to, and the SSA value of
    the Load that IS the read at its own place."""

    slot: int
    load_value_id: int


#: A field read that ``_inject_field_slot_access`` turned into a Load of the
#: receiver's slot.  Such a read is a VERSION of its field -- read at its own
#: place and time -- and the slot address is the field's one storage, so
#: record-ABI materialization must not coalesce it (or the values written to
#: the field) onto another version of the field.  Row: (function scope, the
#: read's value id).  Writer: ``precompile_to_ssa._inject_field_slot_access``
#: (stage ``control_ssa_finish``, DERIVED from the slot address's ``ssa_value``
#: cell, the read's own ``ssa_value`` cell when it has one, and the field's
#: write ``reducer_field_state`` cell when the field is written); CONCORD.
#: Reader: ``fortran_c_shell`` ``coalesce_record_field_storage``.
RECEIVER_FIELD_SLOT_READ = declare_page("receiver_field_slot_read", (
    RowField("function_scope", K.SCOPE), RowField("read", K.VALUE_ID),
), ReceiverFieldSlotReadFact)

#: A keyed row's scalar leaf as the element pointer into its declared row
#: column, selected by the row handle (user decision (A), carried to
#: materialization).  Row: (function, the pointer's SSA id); fact: the leaf's
#: field path; DERIVED(the column's ``ssa_value`` cell, the handle's cell),
#: so a write through the view is traceable to the column.
ROW_LEAF_VIEW = declare_page("row_leaf_view", (
    RowField("function", K.NAME), RowField("view", K.VALUE_ID),
), str)                                # DERIVED; CONCORD

# ----------------------------------------------------------------------------
# Graph-native differentiation edges (lane B, 2026-10-03).
#
# Writers (``process_graph_autograd``):
# - ``abstract_tensor_program_to_process_graph`` mints the forward graph's
#   ``ingestion_value_scope`` and posts one ``abstract_tensor_program_value``
#   root per SSATensorProgram value it reads (NOVEL(INGEST_SOURCE): the
#   recorded program IS the source construct); every node's
#   ``ingestion_value`` row is DERIVED from the program value(s) it ingests.
# - ``_AdjointBuilder.registry_rule`` posts one ``callsite_argument_role``
#   row per argument of each backward-rule Call: GRADIENT DERIVED from the
#   gradient argument's adjoint cell, OPERAND from the bound forward value's
#   cell, METADATA from the forward operator's cell (an operator attribute)
#   or the rule formal's cells (a signature default).
#   ``fuse_forward_loss_backward`` re-posts each copied Call's rows in the
#   motion scope DERIVED from the backward rows.
# Reader: ``glsl_deployment_strategy._propagate_callsite_planner_
# specializations`` (the catalogue fold) reads the row and cites its cell.
# ----------------------------------------------------------------------------


class ArgumentRole(Enum):
    #: The upstream gradient ``g`` (argument 0 of every backward rule).
    GRADIENT = "gradient"
    #: A forward value the rule differentiates through (a tensor).
    OPERAND = "operand"
    #: An operator attribute or signature default (axis, keepdim, shape).
    METADATA = "metadata"


@dataclass(frozen=True)
class ArgumentRoleFact:
    role: ArgumentRole


@dataclass(frozen=True)
class AbstractTensorValueFact:
    #: The recorded instruction (``Arg`` for a function argument).
    op: str
    #: The repository kernel a ``Call`` names ("" otherwise).
    callee: str
    shape: tuple
    dtype: str


CALLSITE_ARGUMENT_ROLE = declare_page("callsite_argument_role", (
    RowField("ingestion_scope", K.SCOPE), RowField("call", K.VALUE_ID),
    RowField("argument", K.INDEX),
), ArgumentRoleFact)                   # DERIVED(gradient / forward operand / operator or formal cells); CONCORD
ABSTRACT_TENSOR_PROGRAM_VALUE = declare_page("abstract_tensor_program_value", (
    RowField("ingestion_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), AbstractTensorValueFact)            # NOVEL(INGEST_SOURCE) root; CONCORD
#: The tensor descriptor ``process_graph_autograd._annotate_numeric_metadata``
#: states for one graph-native value (forward bridge, adjoint, fused training
#: graph): ``(ingestion scope, value)`` -> ``(shape, dtype)``.  DERIVED from
#: the value's identity cell, the ``abstract_tensor_program_value`` cell its
#: ingestion lineage reaches (the recorded program's own declaration), and
#: the descriptor rows of its parents.  REVISE when a later stamping states
#: another shape for the same value.
GRAPH_TENSOR_DESCRIPTOR = declare_page("graph_tensor_descriptor", (
    RowField("ingestion_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), tuple)
GRAPH_TENSOR_DESCRIPTOR_STAGE = declare_stage("graph_tensor_descriptor")

# The compiled BACKWARD_RULES graph is built from source the compiler writes
# itself (``_build_backward_rule_process_graph``).  Its source constructs are
# the registry declarations: each book posts one ``backward_rule_definition``
# root per rule and per helper (NOVEL(INGEST_SOURCE), keyed by registry and
# name, fact = digest of the declaration), and the generated text's
# ``source_span`` rows are DERIVED from the definition they were generated
# from (``build_from_ast(source_cells=...)``), never roots of their own.


class BackwardRuleKind(Enum):
    #: A ``BACKWARD_RULES`` entry (its ``python`` declaration).
    RULE = "rule"
    #: A helper whose Python source is compiled beside the rules.
    HELPER = "helper"


@dataclass(frozen=True)
class BackwardRuleDefinitionFact:
    kind: BackwardRuleKind
    #: sha256 of the declaration (the registry's ``python`` entry for a
    #: rule, ``inspect.getsource`` for a helper).
    digest: str


BACKWARD_RULE_DEFINITION = declare_page("backward_rule_definition", (
    RowField("registry", K.SCOPE), RowField("name", K.NAME),
), BackwardRuleDefinitionFact)         # NOVEL(INGEST_SOURCE) root; CONCORD

#: A helper formal whose VALUE decides the helper's result type: its length
#: is the result rank and its entries decide which axes are reduced
#: (``backward_registry.unbroadcast``'s ``target_shape``).  Such a helper has
#: no single fixed-rank signature; it exists only as callsite copies in which
#: the formal is a literal.  ``(registry, helper, parameter)`` -> True,
#: DERIVED from the helper's ``backward_rule_definition`` cell (generated
#: rule source) or its definition ``source_span`` (authored file), read from
#: ``backward_registry.HELPER_STATIC_SHAPE_PARAMETERS``.  CONCORD.
STATIC_SHAPE_PARAMETER = declare_page("static_shape_parameter", (
    RowField("registry", K.SCOPE), RowField("name", K.NAME),
    RowField("parameter", K.NAME),
), bool)

# ----------------------------------------------------------------------------
# Edges lane A (2026-10-03): three decisions made without an edge.
#
# 1. ``ir_indexing._propagate_scalar_dtypes``: whether a scalar integer keeps
#    its width or widens to int64.  One ``scalar_integer_width`` row per
#    (function scope, ssa id) the rule applied to: KEPT_DECLARED DERIVED from
#    the Const's ``ssa_value`` cell (whose fact states the declared dtype);
#    WIDENED NOVEL(INFERRED_INTEGER_WIDEN, (the value's ``ssa_value`` cell,)).
# 2. ``fortran_c_shell`` ABI settlement (``note_shape``): every shape a
#    planned-graph COPY states for one of its values is that copy's own
#    ``copy_value_shape`` row (row keyed by the copy's ``lexical_read_scope``,
#    else, for a graph-native reverse, its ``ingestion_value_scope``);
#    two statements that disagree for one authored value are a
#    ``value_shape_polymorphism`` row DERIVED from the disagreeing statement
#    cells.  The completed-module seam reads that row, not a fact label.
# 3. ``ssa_record_return_state.scalar_return_field_versions``: a version
#    found without an ``ssa_field_version`` cell is published only when the
#    book joins the SSA value's identity to the site state's value cell;
#    otherwise the selection is ``Unresolved(VERSION_NOT_ON_BOOK)``.
# ----------------------------------------------------------------------------

SCALAR_DTYPE_SETTLEMENT = declare_stage("scalar_dtype_settlement")
#: An integer whose width was inferred (a Cast target, an abstract projection, integer
#: arithmetic) widened to int64.  Operand: the value's ``ssa_value`` cell.
INFERRED_INTEGER_WIDEN = declare_transform("inferred_integer_widen", 1)
#: A Const declaring an integer width whose result has no ``ssa_value`` cell
#: (a repository kernel's ``llvm_literal``): the width is kept, the row is
#: Unsourced until the importer posts the Const's identity.
CONST_DECLARED_WIDTH_NOT_ON_BOOK = declare_reason(
    "const_declared_width_not_on_book"
)
#: A raw typed Load declares its physical memory width. It is not an
#: inferred Python integer; the importer owes its missing value identity.
LOAD_DECLARED_WIDTH_NOT_ON_BOOK = declare_reason("load_declared_width_not_on_book")
#: A widened integer whose value has no ``ssa_value`` cell to transform.
WIDENED_VALUE_NOT_ON_BOOK = declare_reason("widened_value_not_on_book")


class IntegerWidthDecision(Enum):
    KEPT_DECLARED = "kept_declared"
    WIDENED = "widened"


@dataclass(frozen=True)
class IntegerWidthFact:
    decision: IntegerWidthDecision
    #: The width before the decision (the declared or inferred dtype).
    source_dtype: str
    #: The width the value carries after it.
    dtype: str


SCALAR_INTEGER_WIDTH = declare_page("scalar_integer_width", (
    RowField("function_scope", K.SCOPE), RowField("ssa_id", K.VALUE_ID),
), IntegerWidthFact)                   # DERIVED(declared Const/Load/Cast ssa_value) | NOVEL(INFERRED_INTEGER_WIDEN); CONCORD

LINKED_VALUE_ABI_SETTLEMENT = declare_stage("linked_value_abi_settlement")
#: A copy's statement with no book cell to derive from (a ProgramABI contract
#: of a value with no ``canonical_value`` cell in that copy, a propagation
#: whose caller value has neither a statement nor a canonical cell).
SHAPE_STATEMENT_SOURCE_NOT_ON_BOOK = declare_reason(
    "shape_statement_source_not_on_book"
)


@dataclass(frozen=True)
class CopyShapeFact:
    #: What stated it (``contract``, ``from <caller> value <id>``, ...).
    label: str
    shape: tuple
    dtype: str
    storage: str


@dataclass(frozen=True)
class ValueTypeABIAlternative:
    """One semantic arm and its exact physical ProgramABI view.

    The source value cell is retained in ``source_cells`` so two equal
    spellings never erase which compiled storage established the arm.
    ``storage_identity`` is the authored ProgramABI/record identity, not a
    reconstructed dtype label.  Absence is the sole arm with storage
    ``"none"`` and no payload.
    """

    identity: str
    storage: str
    dtype: str
    shape: tuple[int, ...]
    rank: int
    storage_identity: tuple
    source_cells: tuple[Ref, ...]
    metadata_state: str = "static"
    row_shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "identity", str(self.identity))
        object.__setattr__(self, "storage", str(self.storage))
        object.__setattr__(self, "dtype", str(self.dtype))
        object.__setattr__(self, "shape", tuple(map(int, self.shape)))
        object.__setattr__(self, "rank", int(self.rank))
        object.__setattr__(self, "storage_identity", tuple(self.storage_identity))
        object.__setattr__(self, "source_cells", tuple(self.source_cells))
        object.__setattr__(self, "metadata_state", str(self.metadata_state))
        if self.row_shape is not None:
            object.__setattr__(self, "row_shape", tuple(map(int, self.row_shape)))
        if not self.identity or not self.source_cells:
            raise ValueError("type ABI alternative requires identity source cells")
        if self.identity == "builtins.NoneType":
            if self.storage != "none" or self.dtype or self.shape:
                raise ValueError("None type ABI alternative cannot own payload storage")
        elif not self.storage:
            raise ValueError("type ABI alternative requires physical storage")
        elif self.storage not in {
            "scalar", "span", "sequence", "record", "reference",
        }:
            raise ValueError(
                "type ABI alternative has no native physical storage kind: "
                f"{self.storage!r}"
            )
        if self.metadata_state not in {"static", "dynamic", "unresolved"}:
            raise ValueError(
                "type ABI alternative has invalid metadata state: "
                f"{self.metadata_state!r}"
            )


@dataclass(frozen=True)
class ValueTypeABIFact:
    """Source-language type alternatives admitted by one physical value.

    ``alternatives`` contains canonical qualified identities, not live class
    objects. A singleton is an exact static fact and needs no runtime
    evidence. A multi-member row declares the native discriminant mapping
    that SSA transports as an ordinary ``int64`` companion value.
    """

    alternatives: tuple[str, ...]
    tags: tuple[tuple[str, int], ...]
    physical_alternatives: tuple[ValueTypeABIAlternative, ...]


VALUE_TYPE_ABI = declare_page("value_type_abi", (
    RowField("copy_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), ValueTypeABIFact)                   # DERIVED(the value identity / incoming value_type_abi); REVISE

#: How many times a ``For`` loop's carried update, computed in the body
#: itself (not in a branch), runs before the loop exits, proven from the
#: loop's own record: ``(copy scope, update value id)`` -> int >= 1.  Program: ``xs = [2.5,
#: t * 1.5]; s = 0; for v in xs: s += v``.  The carried ``s`` is the seed's
#: class (int) only when the loop runs zero times; a display of two members
#: never mutated runs twice, so after the loop ``s`` is exactly the update's
#: class (float).  Posted only for a loop with no break or continue site
#: whose iterable is a non-empty, unmutated list/tuple display or a range of
#: literal ints; an update with no proof has no row.  DERIVED from the
#: loop's and the update's value identities; CONCORD.
LOOP_UPDATE_MINIMUM_TRIPS = declare_page("loop_update_minimum_trips", (
    RowField("copy_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), int)


SEQUENCE_COLUMN_TYPE_ABI = declare_page("sequence_column_type_abi", (
    RowField("scope", K.SCOPE), RowField("sequence_id", K.VALUE_ID),
    RowField("column", K.INDEX),
), ValueTypeABIFact)                   # DERIVED(the authored row values' value_type_abi cells); CONCORD


@dataclass(frozen=True)
class SequenceColumnStorage:
    """A separate physical column with one element of this shape per row."""

    descriptor_cell: Ref
    row_shape: tuple[int, ...]


SEQUENCE_COLUMN_STORAGE = declare_page("sequence_column_storage", (
    RowField("scope", K.SCOPE), RowField("sequence_id", K.VALUE_ID),
    RowField("value_id", K.VALUE_ID),
), SequenceColumnStorage)              # DERIVED(descriptor, physical SSA column); CONCORD

@dataclass(frozen=True)
class UnionAlternativeStateFact:
    """Concorded semantic-union arms and their exact shape states.

    The state tuple for each arm is the existing shape-concordance five-tuple:
    ``(shape, dtype, rank, metadata_state, row_shape)``.  The ordinary int64
    tag remains a separate SSA value and is named here only by identity.
    """

    alternatives: tuple[str, ...]
    tag_value_id: int
    states: tuple[tuple, ...]


UNION_ALTERNATIVE_STATE = declare_page("union_alternative_state", (
    RowField("scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), UnionAlternativeStateFact)          # DERIVED(value_type_abi, value_type_tag); REVISE


@dataclass(frozen=True)
class ValueTypeTagFact:
    tag_value_id: int
    alternatives: tuple[str, ...]
    tags: tuple[tuple[str, int], ...]


VALUE_TYPE_TAG = declare_page("value_type_tag", (
    RowField("function_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
    # Header, latch and conditional merges are distinct control-owned SSA
    # generations of one authored value.  Retain every physical writer.
    RowField("tag_value_id", K.VALUE_ID),
), ValueTypeTagFact)                   # DERIVED(value_type_abi, tag ssa_value); CONCORD


@dataclass(frozen=True)
class ShapePolymorphismFact:
    #: The disagreeing shapes, one per statement cell the row derives from.
    shapes: tuple


COPY_VALUE_SHAPE = declare_page("copy_value_shape", (
    RowField("copy_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), CopyShapeFact)                      # DERIVED(the value's canonical_value / ingestion_value cell, the caller's statement cell); REVISE
VALUE_SHAPE_POLYMORPHISM = declare_page("value_shape_polymorphism", (
    RowField("function", K.NAME), RowField("value_id", K.VALUE_ID),
), ShapePolymorphismFact)              # DERIVED(disagreeing copy_value_shape cells); REVISE


class ValueShapeFact(NamedTuple):
    """The ABI shape ledger's existing tuple, with declared field types."""

    label: str
    shape: tuple
    dtype: str
    storage: str


class SSAShapeMaterializationFact(NamedTuple):
    shape: tuple
    dtype: str
    storage: str
    authored_owner: str


VALUE_SHAPE = declare_page("value_shape", (
    RowField("function", K.NAME), RowField("value_id", K.VALUE_ID),
), ValueShapeFact)                     # DERIVED(copy_value_shape); REVISE
SSA_SHAPE_MATERIALIZATION = declare_page("ssa_shape_materialization", (
    RowField("function", K.NAME), RowField("ssa_id", K.VALUE_ID),
), SSAShapeMaterializationFact)        # DERIVED(value_shape); REVISE
SSA_SHAPE_MATERIALIZATION_STAGE = declare_stage("ssa_shape_materialization")

#: A return-site version found by id (no ``ssa_field_version`` cell) whose
#: SSA identity the book does not join to the site state's value cell.
VERSION_NOT_ON_BOOK = declare_reason("version_not_on_book")
RETURN_VERSION_REASONS = (*RETURN_VERSION_REASONS, VERSION_NOT_ON_BOOK)

# Repository kernels imported from LLVM (``llvm_repository_ssa``).  The
# import is cached process-wide, so each book posts the identities when a
# compile first reads a kernel (``post_repository_kernel_identity``): one
# ``repository_kernel_definition`` root per kernel (NOVEL(INGEST_SOURCE),
# row (``"llvm_repository"``, kernel name), fact = sha256 of the kernel's
# LLVM text), one ``repository_kernel_value`` row per imported value
# (argument, constant, instruction result) at its position in the kernel,
# DERIVED from the root, and the value's ``ssa_value`` row DERIVED from that.


@dataclass(frozen=True)
class RepositoryKernelDefinitionFact:
    #: sha256 of the kernel's LLVM text.
    digest: str


@dataclass(frozen=True)
class RepositoryKernelValueFact:
    #: ``argument``, ``constant`` or ``instruction``.
    kind: str
    #: The LLVM spelling (a constant's literal, an argument's or
    #: instruction's name).
    text: str


REPOSITORY_KERNEL_DEFINITION = declare_page("repository_kernel_definition", (
    RowField("registry", K.SCOPE), RowField("kernel", K.NAME),
), RepositoryKernelDefinitionFact)     # NOVEL(INGEST_SOURCE) root; CONCORD
REPOSITORY_KERNEL_VALUE = declare_page("repository_kernel_value", (
    RowField("kernel", K.SCOPE), RowField("position", K.INDEX),
), RepositoryKernelValueFact)          # DERIVED(kernel definition cell); CONCORD

# ----------------------------------------------------------------------------
# SymPy ingestion decisions (orbital items 0 and 4; ``symbolic_equation_
# compiler`` and ``symbolic_process_graph``).
#
# ``tensor_operation_parameter`` (operation, position): one row per
# positional parameter of a catalogued ``AbstractTensor`` operation, NOVEL
# from its declared signature (``DECLARED_SIGNATURE``).
# ``constant_role`` (ingestion scope, constant node): whether a SymPy
# constant is a structural integer (an axis, a dimension) or a float64
# number, DERIVED from the constant's ``ingestion_value`` cell, every
# consumer's cell and, for each structural use, the consuming operation's
# ``tensor_operation_parameter`` cell.  The constant's dtype is read back
# from this row.
# ``symbolic_transform`` (ingestion scope, result node): a declared lowering
# of an authored construct -- a derivative of an external resolved to its
# declared derivative external, an Integral lowered as its quadrature --
# DERIVED from the authored construct's cells, the declaration's cells and
# the result node's cell.
# ----------------------------------------------------------------------------

DECLARED_SIGNATURE = declare_transform("declared_signature", 0)


@dataclass(frozen=True)
class TensorParameterFact:
    parameter: str
    annotation: str
    #: The annotation declares an integer and no float/tensor.
    integer: bool


@dataclass(frozen=True)
class ConstantRoleFact:
    #: ``structural`` (kept an integer) or ``numeric`` (a float64 value).
    role: str
    dtype: str


@dataclass(frozen=True)
class LawValueAxesFact:
    #: True: no declared reduction axis (a Sum/Integral ``tensor_operation``)
    #: is among the value's causes, so it is one rank-zero value of the law.
    axis_free: bool


@dataclass(frozen=True)
class SymbolicTransformFact:
    #: ``resolve_external_derivative`` / ``integral_quadrature``.
    transform: str
    detail: str


TENSOR_OPERATION_PARAMETER = declare_page("tensor_operation_parameter", (
    RowField("operation", K.NAME), RowField("position", K.INDEX),
), TensorParameterFact)                # NOVEL(DECLARED_SIGNATURE) root; CONCORD
CONSTANT_ROLE = declare_page("constant_role", (
    RowField("ingestion_scope", K.SCOPE), RowField("constant", K.VALUE_ID),
), ConstantRoleFact)                   # DERIVED(constant, consumers, parameter cells); CONCORD
LAW_VALUE_AXES = declare_page("law_value_axes", (
    RowField("ingestion_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), LawValueAxesFact)                   # DERIVED(value, operand graph, operand rows); CONCORD
RUNTIME_ARANGE_PARAMETERS = declare_page("runtime_arange_parameters", (
    RowField("function_scope", K.SCOPE), RowField("function", K.NAME),
    RowField("result", K.VALUE_ID),
), tuple)                              # (end, step, dtype); DERIVED(default cells | declared transform)
DECLARED_TENSOR_OPERATION = declare_page("declared_tensor_operation", (
    RowField("ingestion_scope", K.SCOPE), RowField("value", K.VALUE_ID),
), str)                                # DERIVED(value cell); the operator whose law states the result
SYMBOLIC_TRANSFORM = declare_page("symbolic_transform", (
    RowField("ingestion_scope", K.SCOPE), RowField("result", K.VALUE_ID),
), SymbolicTransformFact)              # DERIVED(authored, declaration, result cells); CONCORD

__all__ =[name for name in dir() if not name.startswith("_") and name not in {
    "ast", "dataclass", "Enum", "Any", "Ref", "RowField", "K", "Unresolved",
    "declare_page", "declare_reason", "declare_stage", "declare_transform",
}]


# ----------------------------------------------------------------------------
# Symbolic compile cache provenance (2026-10-03,
# ``docs/concordance_census/CONTINUATION_symbolic_cache_and_external_rows.md``).
#
# The symbolic dual-IR / symbolic-program cache (``sympy_dual_ir_cache``) was
# keyed on the symbolic modules alone, so it served a compilation another
# compiler tree had built (the phasing regression was hidden by it).  Each
# stored compilation now carries the piece cache's compiler record
# (``native_law_kernels.PieceCompilerRecord``) and every lookup posts:
# ``symbolic_cache_staleness`` (layer, cache identity): a stored entry whose
# recorded compiler differs from the sources on disk, and what was done
# (``rebuilt`` by default, ``served`` on opt-in, ``rebuild_failed: <Error>``);
# NOVEL(``symbolic_cache_stale_check``) root.
# ``symbolic_cache_build`` (layer, cache identity): the compiler record of
# the compilation returned; DERIVED from the staleness row when it is that
# row's rebuild, else NOVEL(``symbolic_cache_build``) root.
# The facts are the piece cache's own (one mechanism, two caches).
# ----------------------------------------------------------------------------

from .native_law_kernels import PieceBuildFact, PieceStalenessFact  # noqa: E402

SYMBOLIC_CACHE = declare_stage("symbolic_cache")
SYMBOLIC_CACHE_BUILD_TRANSFORM = declare_transform("symbolic_cache_build", 0)
SYMBOLIC_CACHE_STALE_CHECK = declare_transform("symbolic_cache_stale_check", 0)
SYMBOLIC_CACHE_BUILD = declare_page("symbolic_cache_build", (
    RowField("layer", K.NAME), RowField("cache_identity", K.NAME),
), PieceBuildFact)                     # NOVEL root or DERIVED(staleness row)
SYMBOLIC_CACHE_STALENESS = declare_page("symbolic_cache_staleness", (
    RowField("layer", K.NAME), RowField("cache_identity", K.NAME),
), PieceStalenessFact)                 # NOVEL(SYMBOLIC_CACHE_STALE_CHECK) root

__all__ += [
    "PieceBuildFact", "PieceStalenessFact", "SYMBOLIC_CACHE",
    "SYMBOLIC_CACHE_BUILD_TRANSFORM", "SYMBOLIC_CACHE_STALE_CHECK",
    "SYMBOLIC_CACHE_BUILD", "SYMBOLIC_CACHE_STALENESS",
]


# ----------------------------------------------------------------------------
# Edges lane C (2026-10-03,
# ``docs/concordance_census/CONTINUATION_edges_lane_C.md``): the reducer's
# synthesized ``ingestion_value`` rows (plan 70, step-3 worklist) derive from
# what they stand for.
#
# ``static_symbol_definition`` (module, qualname, receiver): the definition a
# compiler-only reference names when it is NOT a function-table entry (a
# builtin, an imported function, a class, a module, a bound method).  It is
# the referenced object's own declared identity, read from the object
# (``__module__`` / ``__qualname__``, the receiver's for a bound method);
# DERIVED from that definition's row when the book has one
# (``backward_rule_definition`` / ``class_declaration`` under the same
# module and qualname), else a NOVEL(INGEST_SOURCE) root: an external
# declaration ingested by reference.  CONCORD; digest = sha256 of the code
# object's bytecode and names for a Python function, None otherwise.
# ``static_reference_use`` (ingestion scope, use, reference node): one row per
# authored occurrence that resolved to a (shared, cached) StaticReference
# node; DERIVED(the occurrence's ingestion cell, the definition cell, the
# reference node's cell).  CONCORD.
# ----------------------------------------------------------------------------


class StaticSymbolKind(Enum):
    FUNCTION = "function"
    BUILTIN = "builtin"
    CLASS = "class"
    MODULE = "module"
    BOUND_METHOD = "bound_method"
    OTHER = "other"


@dataclass(frozen=True)
class StaticSymbolFact:
    kind: StaticSymbolKind
    digest: str | None


@dataclass(frozen=True)
class StaticReferenceUseFact:
    #: the compiler path the occurrence resolved to (``np.sum``,
    #: ``AbstractTensor.where``), as the reference node's label states it.
    path: str


STATIC_SYMBOL_DEFINITION = declare_page("static_symbol_definition", (
    RowField("module", K.SCOPE), RowField("qualname", K.NAME),
    RowField("receiver", K.LABEL),
), StaticSymbolFact)                   # NOVEL(INGEST_SOURCE) root or DERIVED
STATIC_REFERENCE_USE = declare_page("static_reference_use", (
    RowField("ingestion_scope", K.SCOPE), RowField("use_id", K.VALUE_ID),
    RowField("reference_id", K.VALUE_ID),
), StaticReferenceUseFact)             # DERIVED(use, definition, node); CONCORD
#: An intrinsic public function's exact wrapper chain and authored signature.
#: Row is its public STATIC_SYMBOL_DEFINITION cell, never the raw wrapped
#: function's potentially colliding module/qualname.  Fact is
#: (FunctionDef SOURCE_SPAN, ordered (module, qualname, code digest) chain,
#:  ordered (parameter, inspect.Parameter.kind.name, positional index or None,
#:  SOURCE_PARAMETER_DEFAULT cell or None) schema).  INGESTION derives from
#: the public symbol, authored definition and all admitted default cells.
SOURCE_CALLABLE_SIGNATURE = declare_page("source_callable_signature", (
    RowField("public_symbol", K.PAGE_REF),
), tuple)
#: The accepted source-policy root for one exact tensor primitive Call.
#: Row is its INGESTION_VALUE cell.  Fact is (canonical operator, full
#: ExtractionDecision receipt, SOURCE_CALLABLE_SIGNATURE cell).  The authored
#: Call's SOURCE_SPAN and SOURCE_EXTRACTION_IDENTITY are checked separately.
SOURCE_INTRINSIC_ADMISSION = declare_page("source_intrinsic_admission", (
    RowField("source_call", K.PAGE_REF),
), tuple)
#: A source call's proved omitted argument to an intrinsic.  The writer joins
#: SOURCE_CALLABLE_SIGNATURE, SOURCE_PARAMETER_DEFAULT, the authored Call
#: occurrence and complete activity/operand inventories; no backend value is
#: inferred from the default.  Fact is (default cell, signature cell).
SOURCE_CALL_PARAMETER_DEFAULT = declare_page("source_call_parameter_default", (
    RowField("call", K.PAGE_REF), RowField("parameter", K.NAME),
), tuple)
#: The canonical tensor code reference's explicit operation-to-entrypoint
#: declaration.  It is an INGEST_SOURCE root distinct from the imported
#: kernel text: canonical operation membership is declared by the reference.
#: Fact is the ordered tuple of entrypoint names declared by the reference.
NUMERICAL_CONSTRUCTOR_CODE_REFERENCE = declare_page(
    "numerical_constructor_code_reference", (
        RowField("code_source", K.NAME), RowField("operation", K.NAME),
    ), tuple,
)
#: One source constructor Call with omitted semantic dtype whose canonical
#: native implementation stores a physical scalar type into its named output.
#: Fact is (operation, omitted-default Ref, intrinsic-admission Ref,
#: current PROCESS_GRAPH_OPERANDS Ref, code-reference Ref, kernel Ref,
#: output-value Ref, stored-scalar Refs, physical dtype). The call itself is
#: the row key and all of these exact cells are direct causes.
NUMERICAL_CONSTRUCTOR_DEFAULT = declare_page(
    "numerical_constructor_default", (RowField("call", K.PAGE_REF),), tuple,
)
#: Selected backend source fragments proving which aggregate members return
#: its raw tensor type, and the authored ensure_tensor branch that reboxes it.
NATIVE_TENSOR_FAMILY_SOURCE = declare_page("native_tensor_family_source", (
    RowField("reference", K.NAME), RowField("operation", K.NAME),
    RowField("member", K.INDEX),
), tuple)
#: Exact source aggregate leaf -> selected raw backend family, native output
#: formal, aggregate layout/member and original receiver. No Any annotation is
#: changed by this selected-native representation receipt.
NATIVE_TENSOR_RESULT_FAMILY = declare_page("native_tensor_result_family", (
    RowField("scope", K.SCOPE), RowField("value", K.VALUE_ID),
), tuple)
#: ensure_tensor's storage-preserving wrapper, derived from its exact receiver,
#: raw argument, selected family receipt and revised result identity.
NATIVE_TENSOR_WRAP = declare_page("native_tensor_wrap", (
    RowField("scope", K.SCOPE), RowField("value", K.VALUE_ID),
), tuple)
#: A compiler-only reference whose object declares neither a module nor a
#: name: there is no definition to derive from.
STATIC_SYMBOL_UNDECLARED = declare_reason("static_symbol_undeclared")

__all__ += [
    "StaticSymbolKind", "StaticSymbolFact", "StaticReferenceUseFact",
    "STATIC_SYMBOL_DEFINITION", "STATIC_REFERENCE_USE",
    "STATIC_SYMBOL_UNDECLARED",
]


# ----------------------------------------------------------------------------
# External leaves and lowered external calls (2026-10-03, item 2 of
# ``CONTINUATION_symbolic_cache_and_external_rows.md``).  One compiled
# program is one book (``symbolic_equation_compiler.symbolic_program_book``):
# the leaves and the law are lowered on it.
#
# ``external_leaf`` (program, leaf): one specialization of a declared
# external at one callsite shape, NOVEL(``specialize_external_leaf``) from
# the ``external_function`` declaration cell.
# ``external_leaf_value`` (leaf function, value): each id the leaf's lowering
# minted, DERIVED from the ``external_leaf`` cell and the id's own mint cell.
# ``external_call_lowering`` (function, call result): each lowered call of
# an external leaf, DERIVED from every symbolic ``external_callsite`` row of
# that call, the ``external_leaf`` cell and the call result's identity cell.
# The C and LLVM slot-call emission units derive from it.
# ----------------------------------------------------------------------------

SPECIALIZE_EXTERNAL_LEAF = declare_transform("specialize_external_leaf", 1)
EXTERNAL_LOWERING = declare_stage("external_lowering")


@dataclass(frozen=True)
class ExternalLeafFact:
    external: str
    argument_shapes: tuple
    result_shape: tuple


@dataclass(frozen=True)
class ExternalLeafValueFact:
    leaf: str


@dataclass(frozen=True)
class ExternalCallLoweringFact:
    external: str
    leaf: str


EXTERNAL_LEAF = declare_page("external_leaf", (
    RowField("program", K.SCOPE), RowField("leaf", K.NAME),
), ExternalLeafFact)                   # NOVEL(SPECIALIZE_EXTERNAL_LEAF, external cell); CONCORD
EXTERNAL_LEAF_VALUE = declare_page("external_leaf_value", (
    RowField("function", K.NAME), RowField("value", K.VALUE_ID),
), ExternalLeafValueFact)              # DERIVED(leaf cell, the id's mint cell); CONCORD
EXTERNAL_CALL_LOWERING = declare_page("external_call_lowering", (
    RowField("function", K.NAME), RowField("call", K.VALUE_ID),
), ExternalCallLoweringFact)           # DERIVED(callsite rows, leaf cell, result cell); CONCORD

__all__ += [
    "SPECIALIZE_EXTERNAL_LEAF", "EXTERNAL_LOWERING", "ExternalLeafFact",
    "ExternalLeafValueFact", "ExternalCallLoweringFact", "EXTERNAL_LEAF",
    "EXTERNAL_LEAF_VALUE", "EXTERNAL_CALL_LOWERING",
]

# -- shared deterministic loop guard (``bounded_fixed_point.py``) -------------
FIXED_POINT_ROUND_STAGE = declare_stage("bounded_fixed_point_round")
#: The first round of a guarded loop has no earlier cell to derive from: it is
#: a root (no minted id); later rounds are DERIVED from the previous round.
FIXED_POINT_ROOT = declare_transform("bounded_fixed_point_root", 0)
#: One receipt per round of a guarded ``while changed:`` loop.  Row
#: ``(loop name, scope, round)``; fact ``(changed, state digest, first-N
#: changed ids, recurrence period)`` -- period 0 when the state did not
#: recur, else rounds since the earlier identical state.  Mode REVISE (a
#: loop re-run in one book appends a column).
FIXED_POINT_ROUND = declare_page("bounded_fixed_point_round", (
    RowField("name", K.NAME), RowField("scope", K.LABEL),
    RowField("round", K.INDEX),
), tuple)

__all__ += [
    "FIXED_POINT_ROUND_STAGE", "FIXED_POINT_ROOT", "FIXED_POINT_ROUND",
]

# -- repository-SSA call-edge shape publication (``tensor_ssa_lowering``) ----
#: ``_publish_exact_ssa_call_shapes``: one row per exact call edge position
#: ``(callee, formal id, caller, actual id)`` -> ``(extents, dtype)``, REVISE
#: (a later round may state a different contract), DERIVED(the actual's and
#: the formal's ``ssa_value`` cells, and the native result contract's
#: callee output and call-record projection where applicable).
#: ``ssa_call_shape_evidence`` names, on
#: the same row, which source the extents were read from (``str``), DERIVED
#: from the same cells.
SSA_CALL_SHAPE = declare_page("ssa_call_shape", (
    RowField("callee", K.SCOPE), RowField("formal", K.VALUE_ID),
    RowField("caller", K.NAME), RowField("actual", K.VALUE_ID),
), tuple)
SSA_CALL_SHAPE_EVIDENCE = declare_page("ssa_call_shape_evidence", (
    RowField("callee", K.SCOPE), RowField("formal", K.VALUE_ID),
    RowField("caller", K.NAME), RowField("actual", K.VALUE_ID),
), str)
TENSOR_METADATA_CALL_BINDING = declare_page("tensor_metadata_call_binding", (
    RowField("caller_scope", K.SCOPE), RowField("caller", K.NAME),
    RowField("block", K.NAME), RowField("call_result", K.VALUE_ID),
    RowField("callee", K.NAME),
), tuple)                              # DERIVED(shape/value cells); REVISE
#: A region's computed tensor result metadata projected through its exact
#: aggregate call. Row names the caller Call result and its selected result
#: identity. Fact is (callee result id, (callee shape, rank, count ids),
#: (caller shape, rank, count ids)); every caller id is a Load from that call's
#: positional aggregate output, never a copied callee-local integer id.
TENSOR_METADATA_RESULT_BINDING = declare_page("tensor_metadata_result_binding", (
    RowField("caller_scope", K.SCOPE), RowField("call_result", K.VALUE_ID),
    RowField("callee", K.NAME), RowField("result", K.VALUE_ID),
), tuple)                              # DERIVED(call, callee/caller output cells); CONCORD
#: A two-axis runtime reshape (-1, width) of one exact tensor storage.
#: Fact is (source, width, narrowed_width, source_count, safe_width, remainder, quotient,
#: shape_vector, rank, invalid_predicate, fault_block, passing_block).
#: The guarded quotient is a view dimension, while the source count is the
#: unchanged element count. Its branch and fault are live SSA, not a static
#: target-shape guess or an alternative tensor ABI.
TENSOR_RUNTIME_RESHAPE_VALIDITY = declare_page("tensor_runtime_reshape_validity", (
    RowField("function_scope", K.SCOPE), RowField("function", K.NAME),
    RowField("result", K.VALUE_ID),
), tuple)                              # DERIVED(SSA values/control edges); CONCORD
#: A runtime scatter retains the destination's geometry. Each update axis
#: must equal the destination's extent, except the selected axis which must
#: equal the number of selectors. Fact is (reduction, destination, selector,
#: updates, axis, destination extent triple, selector extent triple, updates
#: extent triple, invalid predicate, fault block, passing block).
TENSOR_RUNTIME_SCATTER_VALIDITY = declare_page("tensor_runtime_scatter_validity", (
    RowField("function_scope", K.SCOPE), RowField("function", K.NAME),
    RowField("result", K.VALUE_ID),
), tuple)                              # DERIVED(SSA values/control edges); CONCORD
#: An axis-changing runtime view retains storage but owns its geometry.
#: Unsqueeze fact: (operation, source, axis, normalized_axis, source_shape,
#: source_rank, source_count, result_shape, result_rank). Flatten fact:
#: (operation, source, source_shape, source_rank, source_count, result_shape,
#: result_rank). Each law retains the source's element count.
TENSOR_RUNTIME_VIEW_GEOMETRY = declare_page("tensor_runtime_view_geometry", (
    RowField("function_scope", K.SCOPE), RowField("function", K.NAME),
    RowField("result", K.VALUE_ID),
), tuple)                              # DERIVED(SSA values/axis transform); CONCORD
#: A source tensor's omitted-start/unit-step prefix Slice is projected to its
#: authored scalar upper bound before numerical region captures are formed.
#: Fact is (source tensor id, authored Slice id, upper bound id).  The Slice
#: keeps its own source identity; the scalar becomes the region feed.
SOURCE_TENSOR_PREFIX_SLICE = declare_page("source_tensor_prefix_slice", (
    RowField("lexical_scope", K.SCOPE), RowField("result", K.VALUE_ID),
), tuple)                              # DERIVED(source Slice/operand/ABI); CONCORD
#: Runtime execution of that authored prefix changes the view's first extent
#: and element count while retaining its source data pointer. Fact is
#: (source, source Slice, upper, source shape/rank/count, axis-zero extent,
#: normalized upper, result shape/rank/count).  All members are live SSA IDs.
TENSOR_RUNTIME_PREFIX_SLICE_GEOMETRY = declare_page(
    "tensor_runtime_prefix_slice_geometry", (
        RowField("function_scope", K.SCOPE), RowField("function", K.NAME),
        RowField("result", K.VALUE_ID),
    ), tuple,
)                                    # DERIVED(recipe/SSA/descriptor); CONCORD
#: A binary result's positive-rank runtime broadcast. Fact names the
#: ordered data operands, their shape/rank/count IDs, the aligned right
#: shape, output shape/rank/count, helper status, helper callee, and guarded
#: fault/pass blocks. The helper is the accepted authored
#: broadcast_shape_extents SSA, and a status-zero branch traps before any
#: result storage is read. Every identity and control edge is a direct cause.
TENSOR_RUNTIME_BROADCAST_VALIDITY = declare_page(
    "tensor_runtime_broadcast_validity", (
        RowField("function_scope", K.SCOPE), RowField("function", K.NAME),
        RowField("result", K.VALUE_ID),
    ), tuple,
)                                    # DERIVED(imported helper/SSA/control); CONCORD
#: A ternary selection composes the same checked pair helper with a third
#: independent runtime span. Fact is (third operand, shape, rank, count,
#: aligned third shape, first helper's output shape, second helper status,
#: first invalid predicate, second invalid predicate). The primary validity
#: row names the final output shape and the shared guarded continuation.
TENSOR_RUNTIME_BROADCAST_EXTENSION = declare_page(
    "tensor_runtime_broadcast_extension", (
        RowField("function_scope", K.SCOPE), RowField("function", K.NAME),
        RowField("result", K.VALUE_ID),
    ), tuple,
)
#: A dynamic tensor's logical element identity, native data carrier, and
#: allocation owner. Fact is (data id, owner id, count id, element dtype).
#: The unique owned-heap Alloca defines the carrier from the exact count and
#: owner; these are distinct identities, never a reinterpretation of the
#: logical tensor's semantic dtype.
TENSOR_OWNED_HEAP_BINDING = declare_page("tensor_owned_heap_binding", (
    RowField("function_scope", K.SCOPE), RowField("function", K.NAME),
    RowField("tensor", K.VALUE_ID),
), tuple)                              # DERIVED(tensor, carrier, owner, count); CONCORD
#: A caller-owned mutable owner cell passed to one exact allocating region
#: Call. Fact is (callee tensor id, caller owner actual, callee owner formal).
TENSOR_HEAP_OWNER_CALL_BINDING = declare_page("tensor_heap_owner_call_binding", (
    RowField("caller_scope", K.SCOPE), RowField("caller", K.NAME),
    RowField("call_result", K.VALUE_ID), RowField("callee", K.NAME),
    RowField("tensor", K.VALUE_ID),
), tuple)                              # DERIVED(call, tensor, actual, formal); CONCORD
#: A source Call returns a tensor whose native carrier was allocated in a
#: planned region below that source function. Row identifies the exact outer
#: Call and semantic source return. Fact is (source carrier, source owner
#: actual, caller carrier, caller owner actual, caller semantic result,
#: source count, element dtype). The region's owned binding and owner Call,
#: source Ret and metadata result, outer CALL_RECORD and live owner forwarding
#: are direct causes. This is an inherited carrier, not a local Alloca.
TENSOR_SOURCE_OWNED_RETURN = declare_page("tensor_source_owned_return", (
    RowField("caller_scope", K.SCOPE), RowField("caller", K.NAME),
    RowField("call_result", K.VALUE_ID), RowField("source", K.NAME),
    RowField("source_tensor", K.VALUE_ID),
), tuple)                              # DERIVED(region allocation/source Call); CONCORD
#: A private caller frame's explicit owner release after the last tensor use
#: and before its terminal return. Fact is (producer Call result, logical
#: tensor id, release block name). The native release instruction is the
#: executable effect; this page accounts for its exact lifetime decision.
TENSOR_HEAP_RELEASE_BINDING = declare_page("tensor_heap_release_binding", (
    RowField("caller_scope", K.SCOPE), RowField("caller", K.NAME),
    RowField("owner_actual", K.VALUE_ID),
), tuple)                              # DERIVED(call, tensor, owner, block); CONCORD
#: One private owned tensor consumer is proved to keep the borrowed storage
#: in its owning caller. A borrowed callee return is admitted only when its
#: Call is retired to void and an exact aggregate rebinding leaves no live
#: alias; a later distinct-storage consumer still precedes owner release.
#: Fact is (callee name, logical input id, consumed formal ids,
#: ((returned tensor id, native data id, alias id or None), ...)). This is
#: posted from the exact Call binding and the callee's live tensor table;
#: metadata outputs are excluded only by TENSOR_METADATA_RESULT_BINDING.
TENSOR_HEAP_CONSUMER_NONESCAPE = declare_page(
    "tensor_heap_consumer_nonescape", (
        RowField("caller_scope", K.SCOPE), RowField("caller", K.NAME),
        RowField("call_result", K.VALUE_ID),
        RowField("owner_actual", K.VALUE_ID),
    ), tuple,
)                                       # DERIVED(call, output SSA, metadata); CONCORD
@dataclass(frozen=True)
class TensorOutputCapacityBound:
    """Allocation capacity from one guarded tensor input, not logical shape."""

    input_cell: Ref
    selection_input_cell: Ref
    axis_bound_cell: Ref
    selection_cell: Ref
    output_cell: Ref
    shape_cell: Ref
    rank_cell: Ref
    count_cell: Ref
    layout_cell: Ref
    guard_cells: tuple[Ref, ...]
    axis: int
    capacity_shape: tuple[int, ...]


TENSOR_OUTPUT_CAPACITY_BOUND = declare_page("tensor_output_capacity_bound", (
    RowField("function_scope", K.SCOPE), RowField("output", K.VALUE_ID),
), TensorOutputCapacityBound)           # DERIVED(exact layout, guarded input, computed extents)

@dataclass(frozen=True)
class TensorRuntimeTopkSelection:
    """Runtime input axis and nonnegative k determine one named output extent."""

    input_cell: Ref
    input_shape_cell: Ref
    input_rank_cell: Ref
    input_count_cell: Ref
    selection_input_cell: Ref
    axis_extent_cell: Ref
    selection_cell: Ref
    output_cell: Ref
    shape_cell: Ref
    rank_cell: Ref
    count_cell: Ref
    layout_cell: Ref
    nonnegative_cell: Ref
    axis: int


TENSOR_RUNTIME_TOPK_SELECTION = declare_page("tensor_runtime_topk_selection", (
    RowField("function_scope", K.SCOPE), RowField("function", K.NAME),
    RowField("output", K.VALUE_ID),
), TensorRuntimeTopkSelection)          # DERIVED(source dimension/guard, SSA selection)
#: ``propagate_repository_ssa_call_metadata``: the functions of a module that
#: mention one value id of one source owner's id space, ``(owner scope, id)``
#: -> sorted function names, DERIVED(the value's ``ssa_value`` cell in each).
CROSS_FUNCTION_REFERENCES = declare_page("cross_function_references", (
    RowField("owner", K.SCOPE), RowField("value", K.VALUE_ID),
), tuple)
#: A unary tensor result, or a binary result with one proven scalar operand, retains the tensor
#: operand's exact runtime shape/rank/count values, whether local extent
#: operations or transported formals. The fact records
#: (canonical operation, tensor operand, shape, rank, count) for unary work,
#: and (canonical operation, tensor operand, scalar operand, shape, rank, count) for binary work;
#: the ordered SSA instruction operands remain the execution authority.
TENSOR_ELEMENTWISE_EXTENT_BINDING = declare_page(
    "tensor_elementwise_extent_binding", (
        RowField("scope", K.SCOPE), RowField("function", K.NAME),
        RowField("result", K.VALUE_ID),
    ), tuple,
)
#: A declared span input's length, read once.  The function that owns the
#: input (its PARAMETER_SEED / FIELD_INCUMBENT formal, shared by every planned
#: region of that control scope) reads ``extent`` of the pointer at entry;
#: each region that needs the length receives those same values as formals
#: (actual id == formal id, as the pointer itself crosses).  Row ``(scope,
#: value)`` -> ``(owner function, shape, rank, count)``; DERIVED from the
#: input's binding and SSA cells and the three extent values' cells.
TENSOR_DECLARED_INPUT_EXTENT = declare_page(
    "tensor_declared_input_extent", (
        RowField("scope", K.SCOPE), RowField("value", K.VALUE_ID),
    ), tuple,
)
#: A templated record field's runtime geometry is its sibling's: both are
#: field formals of one record parameter whose PROGRAM_ABI_RECORD_TEMPLATE
#: sizes them from the same ``(parameter, multiplier)``, so the field reads
#: the anchor's extent values (the first such field present, in template
#: order).  Fact: ``(anchor value, record identity, parameter, field, anchor
#: field, constructor parameter, multiplier)``; DERIVED from the template
#: cell and both formals' identity and binding cells.
TENSOR_TEMPLATE_EXTENT_BINDING = declare_page(
    "tensor_template_extent_binding", (
        RowField("scope", K.SCOPE), RowField("function", K.NAME),
        RowField("value", K.VALUE_ID),
    ), tuple,
)
#: How an elementwise kernel's operand at ``position`` meets the result's
#: shape (the mixed binary's conformance, ``tensor_ssa_lowering``). Fact:
#: (form, source id, conformed id, source shape, result shape, callee).
#: ``materialized``: a ``broadcast_*`` call copies the operand into a fresh
#: temporary of the result's shape (conformed id is that temporary).
#: ``storage_view``: the operand already holds the result's elements in the
#: result's order (its shape is the result's with leading unit axes removed),
#: so the kernel reads the operand's own storage under the result's shape
#: (conformed id is the source id; no copy, no new storage).
#: ``strided``: the kernel reads the operand by element strides, 0 on its
#: broadcast axes (``broadcast_binary_double``); conformed id is the source.
#: ``accumulate``: the kernel writes the result into this operand's own
#: storage -- it has the result's exact shape, is a temporary of this
#: function (or an earlier accumulator), and this instruction is its one use
#: -- and the result is a view of that storage (conformed id is the operand).
#: DERIVED from the operand's and the result's ``ssa_value`` cells (and the
#: temporary's, when one is minted).
TENSOR_OPERAND_CONFORMANCE = declare_page(
    "tensor_operand_conformance", (
        RowField("scope", K.SCOPE), RowField("function", K.NAME),
        RowField("result", K.VALUE_ID), RowField("position", K.INDEX),
    ), tuple,
)
#: A runtime prefix scan preserves its source's exact shape, rank and count,
#: then writes a distinct owned output carrier.  This is a scan relation,
#: not an elementwise opcode or a reduction domain.  Fact:
#: ("cumsum", source, authored_axis, normalized_axis, shape, rank, count,
#:  output_carrier, selected_kernel).  DERIVED from source/result/axis and
#: metadata SSA cells, the source geometry proof, the literal axis proof,
#: and the existing owned heap binding.
TENSOR_RUNTIME_SCAN_GEOMETRY = declare_page(
    "tensor_runtime_scan_geometry", (
        RowField("scope", K.SCOPE), RowField("function", K.NAME),
        RowField("result", K.VALUE_ID),
    ), tuple,
)
#: ``Unsourced`` reasons for the three pages above: the value has no
#: ``ssa_value`` cell in the function that holds it, or the contract changed
#: over the same cells.
SSA_CALL_EDGE_CELL_NOT_ON_BOOK = declare_reason("ssa_call_edge_cell_not_on_book")
SSA_CALL_EDGE_CAUSE_NOT_ON_BOOK = declare_reason("ssa_call_edge_cause_not_on_book")

# -- linked-value ABI phase stores (``_class_surface_ssa_program``) ----------
#: One page per shape store, so a value whose stores disagree is a row rather
#: than a hunt (``shape_store_report``).  ``(authored function, value id)`` ->
#: extents.  ``shape.node``: what the planned graph's node says; ``shape.linked``:
#: what the linked-value ABI contract declares.  REVISE, DERIVED(the node's
#: ``canonical_value`` cell, and for ``.node`` its shape-transformation state).
SHAPE_NODE_STORE = declare_page("shape.node", (
    RowField("function", K.SCOPE), RowField("value", K.VALUE_ID),
), tuple)
SHAPE_LINKED_STORE = declare_page("shape.linked", (
    RowField("function", K.SCOPE), RowField("value", K.VALUE_ID),
), tuple)
#: ``shape.ssa``: what the repository tensor lowering reads of a matmul
#: operand's extents, keyed by the shape scope of the copy.  REVISE,
#: DERIVED(the operand's ``ssa_value`` cell), stage TENSOR_SSA_LOWERING.
SHAPE_SSA_STORE = declare_page("shape.ssa", (
    RowField("function", K.SCOPE), RowField("value", K.VALUE_ID),
), tuple)
#: Every exact call edge the linked-value phase settles over:
#: ``(callee, formal id, caller, actual id)`` -> ``"argument"``, DERIVED(the
#: actual's and the formal's ``canonical_value`` cells).
CALL_EDGE = declare_page("call_edge", (
    RowField("callee", K.SCOPE), RowField("formal", K.VALUE_ID),
    RowField("caller", K.NAME), RowField("actual", K.VALUE_ID),
), str)

# -- source numeric scopes (``topological_reducer`` source pursuit) ----------
#: ``propagate_call_formal_numeric_types``: a call whose callee the source
#: pursuit reached.  ``(caller numeric scope, call node, callee numeric scope)``
#: -> True, CONCORD, DERIVED(the call node's identity cell, the callee's
#: ``function_address`` cell).
SOURCE_FUNCTION_REACHABILITY = declare_page(
    "source_function_reachability_concordance", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
        RowField("callee_scope", K.SCOPE),
    ), bool,
)
#: A source call's exact actual-to-formal relationship, before type transfer.
#: ``(caller scope, call, callee scope, formal)`` -> (actual cell, role,
#: formal-name, operand receipt, formal NAME_BINDING). CONCORD, DERIVED(reachability, call,
#: actual, formal, SOURCE_ACTIVITY_SCOPE, SOURCE_FORMAL_ORDER,
#: PROCESS_GRAPH_OPERANDS, NAME_BINDING). This says
#: only which value crosses the call frame; object alias and mutable mapping
#: state require separate proofs.
SOURCE_CALL_ACTUAL_FORMAL = declare_page(
    "source_call_actual_formal", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
        RowField("callee_scope", K.SCOPE), RowField("formal", K.VALUE_ID),
    ), tuple,
)
#: A reached source call presents one exact record actual to a formal whose
#: installed ParameterContract says ALIAS/INOUT/RECORD/CALLER.  Fact:
#: (actual identity, authored formal NAME_BINDING, memory-contract receipt,
#:  actual class receipt, authored class declaration).  This is call storage
#: aliasing only; mutable field effects require their own control proof.
SOURCE_CALL_OBJECT_ALIAS = declare_page(
    "source_call_object_alias", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
        RowField("callee_scope", K.SCOPE), RowField("formal", K.VALUE_ID),
    ), tuple,
)
#: A direct, effect-free function returns its sole formal. The authored
#: return and exact call operand prove the result is that existing value.
SOURCE_CALL_RETURN_ALIAS = declare_page(
    "source_call_return_alias", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
    ), Ref,
)
#: On normal return this call returns the record held at (owner, field, key).
#: Both the hit and the store are proved in source. The receipt does not
#: provide a native row handle or transport the record's field storage.
SOURCE_CALL_KEYED_RETURN_LOCATION = declare_page(
    "source_call_keyed_return_location", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
    ), tuple,
)
SOURCE_CALL_BORROWED_ROW_RETURN = declare_page(
    "source_call_borrowed_row_return", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
    ), SourceBorrowedRowReturn,
)
SOURCE_BORROWED_ROW_FIELD_WRITE = declare_page(
    "source_borrowed_row_field_write", (
        RowField("caller_scope", K.SCOPE), RowField("effect", K.VALUE_ID),
    ), tuple,
)
SOURCE_BORROWED_ROW_FIELD_READ = declare_page(
    "source_borrowed_row_field_read", (
        RowField("caller_scope", K.SCOPE), RowField("read", K.VALUE_ID),
    ), tuple,
)
#: A read of the keyed field on that result. Its two operands are the returned
#: row and the owner's mapping from which its field storage is selected.
SOURCE_CALL_KEYED_FIELD_VIEW = declare_page(
    "source_call_keyed_field_view", (
        RowField("caller_scope", K.SCOPE), RowField("read", K.VALUE_ID),
    ), tuple,
)
#: An exact source call needs a positional field's resident return frame.
#: The demand does not certify any physical result or allocate storage.
SOURCE_CALL_POSITIONAL_FIELD_DEMAND = declare_page(
    "source_call_positional_field_demand", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
        RowField("field", K.NAME),
    ), tuple,
)
SOURCE_POSITIONAL_FIELD_CONTENT_EFFECTS = declare_page(
    "source_positional_field_content_effects", (
        RowField("read_scope", K.SCOPE), RowField("read", K.VALUE_ID),
    ), Ref,
)  # The field declaration survives the recorded calls; the contents can change.
#: One reached call's successful completion of a straight-line field effect.
#: The callee's exact FunctionDef exit state is joined to the caller's Call
#: exit through reachability and the same actual/formal object-alias receipt.
#: This records completion only; no consumer field-state version is changed.
SOURCE_CALL_FIELD_EFFECT_COMPLETION = declare_page(
    "source_call_field_effect_completion", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
        RowField("callee_scope", K.SCOPE), RowField("formal", K.VALUE_ID),
        RowField("field", K.NAME),
    ), tuple,
)
#: The complete authored caller activity inventory certifies one normal
#: flow corridor from a successful field-effect Call exit to a later Call
#: entry on the same exact object actual. No field-state transfer is implied.
SOURCE_CALL_ACTIVITY_CORRIDOR = declare_page(
    "source_call_activity_corridor", (
        RowField("caller_scope", K.SCOPE),
        RowField("publisher_call", K.VALUE_ID),
        RowField("consumer_call", K.VALUE_ID),
        RowField("actual", K.PAGE_REF), RowField("field", K.NAME),
    ), tuple,
)
#: The publisher's completed field cursor is available at a later call's
#: observed formal field through two exact aliases and a closed normal
#: corridor. The consumer endpoint is its OBSERVED formal field cursor; this
#: receipt does not link that cursor to a mapping get or select payload class.
SOURCE_CALL_FIELD_STATE_TRANSFER = declare_page(
    "source_call_field_state_transfer", (
        RowField("caller_scope", K.SCOPE),
        RowField("publisher_call", K.VALUE_ID),
        RowField("consumer_call", K.VALUE_ID),
        RowField("consumer_scope", K.SCOPE),
        RowField("consumer_formal", K.VALUE_ID),
        RowField("field", K.NAME),
    ), tuple,
)
#: One step of the single-program-write field transfer
#: (source_field_state_transfer) that is not a call's actual -> formal alias:
#: ``constructed`` -- from ``__init__``'s ``self`` to the constructed Call
#: value through that Call's constructor SOURCE_CALL_OBJECT_ALIAS; or
#: ``field_held`` -- from the one written value of a single-written object
#: field to a read of that field the same transfer reached.  Row: the two
#: canonical values (read scope, value id) and the transferred field.  Fact:
#: (kind, the transferred field's WRITTEN cell, the receipt that reached the
#: step's source or None, the step's proof cell -- the constructor alias, or
#: the holding field's OBSERVED cell --, the transferred field's declaration,
#: the holding field's WRITTEN cell or None, the receipt that reached the
#: holding read's receiver or None).
SOURCE_FIELD_TRANSFER_OBJECT_STEP = declare_page(
    "source_field_transfer_object_step", (
        RowField("from_scope", K.SCOPE), RowField("from_value", K.VALUE_ID),
        RowField("to_scope", K.SCOPE), RowField("to_value", K.VALUE_ID),
        RowField("field", K.NAME),
    ), tuple,
)
#: One exact dict.get read of the field version transferred from a completed
#: keyed store. A selected earlier store additionally cites each later
#: unequal-key field revision; a later unknown key leaves a named demand.
#: The result keeps optional lookup semantics. This receipt identifies only
#: the present-key value and the pure prefix before the read.
SOURCE_MAPPING_GET_READ = declare_page(
    "source_mapping_get_read", (
        RowField("consumer_scope", K.SCOPE),
        RowField("get_call", K.VALUE_ID),
        RowField("field", K.NAME),
    ), tuple,
)
#: A get of the result of mapping.copy has exact dataflow from the observed
#: transferred field, but no published copy alias/state contract. This is a
#: demand on that missing contract, not a present-key read or payload fact.
SOURCE_MAPPING_GET_COPY_STATE_DEMAND = declare_page(
    "source_mapping_get_copy_state_demand", (
        RowField("consumer_scope", K.SCOPE),
        RowField("get_call", K.VALUE_ID),
        RowField("field", K.NAME),
    ), tuple,
)
#: A later keyed write has no literal key proof, so a transferred field
#: version cannot certify whether it overwrote an earlier get key.
SOURCE_MAPPING_GET_KEY_VERSION_DEMAND = declare_page(
    "source_mapping_get_key_version_demand", (
        RowField("consumer_scope", K.SCOPE),
        RowField("get_call", K.VALUE_ID),
        RowField("field", K.NAME),
    ), tuple,
)
#: A get result's stored value is present only on one exact source arm.
#: This is a guarded payload view, not a global class for optional get.
SOURCE_GUARDED_MAPPING_PAYLOAD = declare_page(
    "source_guarded_mapping_payload", (
        RowField("consumer_scope", K.SCOPE),
        RowField("get_call", K.VALUE_ID),
        RowField("borrowed_call", K.VALUE_ID),
    ), tuple,
)
#: The native keyed row slot is nonnegative. Only a missing key produces
#: the absent handle, while the authored result still has two classes.
SOURCE_KEYED_RECORD_LOOKUP = declare_page(
    "source_keyed_record_lookup", (
        RowField("source_scope", K.SCOPE),
        RowField("get_call", K.VALUE_ID),
    ), SourceKeyedRecordLookup,
)
SOURCE_KEYED_RECORD_PRESENCE_TEST = declare_page(
    "source_keyed_record_presence_test", (
        RowField("source_scope", K.SCOPE), RowField("comparison", K.VALUE_ID),
    ), tuple,
)
SOURCE_KEYED_RECORD_BIRTH = declare_page(
    "source_keyed_record_birth", (
        RowField("source_scope", K.SCOPE), RowField("constructor", K.VALUE_ID),
    ), SourceKeyedRecordBirth,
)
#: Each bounded whole-source evidence round cites only its changed cells and
#: direct edges. Its before/after fingerprints replay through that delta and
#: its incumbent FIXED_POINT_ROUND receipt; the settled fingerprint is audited
#: against the current source pages.
SOURCE_EVIDENCE_FLUSH_ROUND = declare_page(
    "source_evidence_flush_round", (
        RowField("source_scope", K.SCOPE), RowField("round", K.INDEX),
    ), tuple,
)
#: The one source-level result identity a reached call owns.  Duplicate table
#: entries for the same authored definition use their canonical address, so a
#: call vertex cannot acquire two identities merely because pursuit reached
#: both qualified spellings.  CONCORD, DERIVED(the call vertex, canonical
#: function address, and returned value-class cells).
SOURCE_CALL_RESULT_IDENTITY = declare_page(
    "source_call_result_identity_concordance", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
    ), tuple,
)
#: A reached call's exact one-value output has a closed tuple-arm length
#: domain. Fact: (SEMANTIC_OUTPUT cell, returned value cell,
#: closed-domain cell, reachability cell, call-result identity cell). The
#: output cell is the authoritative source output-to-value edge, and the
#: caller call owns its transport. This is source evidence, not a native ABI.
SOURCE_CALL_CLOSED_TUPLE_LENGTHS = declare_page(
    "source_call_closed_tuple_lengths", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
        RowField("callee_scope", K.SCOPE), RowField("returned", K.VALUE_ID),
    ), tuple,
)
#: A one-output reached call carries the callee's closed semantic class arms.
#: Fact: (SEMANTIC_OUTPUT, returned CANONICAL_VALUE, closed arms or a
#: complete formal closed-domain view, reachability, caller CANONICAL_VALUE).
#: No native ABI or one-class result.
SOURCE_CALL_CLOSED_CLASS_ALTERNATIVES = declare_page(
    "source_call_closed_class_alternatives", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
        RowField("callee_scope", K.SCOPE), RowField("returned", K.VALUE_ID),
    ), tuple,
)
#: An exact reached call presents a closed tuple-arm domain to one formal.
#: Row: (formal read scope, formal, caller scope, call). Fact:
#: (actual/formal cell, call-domain cell, arm-domain cell, output binding cell).
#: A formal with several reached calls must retain every binding; this page
#: does not claim a global runtime union representation.
SOURCE_FORMAL_CLOSED_TUPLE_LENGTHS = declare_page(
    "source_formal_closed_tuple_lengths", (
        RowField("formal_scope", K.SCOPE), RowField("formal", K.VALUE_ID),
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
    ), tuple,
)
#: A reached call binds a tuple actual with an exact member to a formal that
#: an Indexed consumer reads. No callee-local member identity has been
#: published, so the caller member cannot be used as a callee value.
SOURCE_CALL_TUPLE_MEMBER_PROJECTION_DEMAND = declare_page(
    "source_call_tuple_member_projection_demand", (
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
        RowField("callee_scope", K.SCOPE), RowField("formal", K.VALUE_ID),
        RowField("indexed", K.VALUE_ID), RowField("index", K.INDEX),
    ), tuple,
)
#: A grounded authored method Call has an exact Input receiver and operand,
#: but no SOURCE_VALUE_CLASS for that receiver. A ProgramABI or specialized
#: graph hint cannot select its class. The row names the missing source proof
#: without binding the method or manufacturing a class fact.
SOURCE_METHOD_RECEIVER_CLASS_DEMAND = declare_page(
    "source_method_receiver_class_demand", (
        RowField("function_scope", K.SCOPE), RowField("call", K.VALUE_ID),
        RowField("receiver", K.VALUE_ID),
    ), tuple,
)
#: One exact actual/formal binding carries a reached call's closed class
#: alternatives. Fact: (actual/formal, call domain, callee closed arms,
#: semantic output, formal binding). Several callers retain separate rows.
SOURCE_FORMAL_CLOSED_CLASS_ALTERNATIVES = declare_page(
    "source_formal_closed_class_alternatives", (
        RowField("formal_scope", K.SCOPE), RowField("formal", K.VALUE_ID),
        RowField("caller_scope", K.SCOPE), RowField("call", K.VALUE_ID),
    ), tuple,
)
#: One authored keyed store whose variable tuple key crosses an exact call
#: result and actual/formal binding without a runtime tuple-to-key-column
#: projection. Equality and hashing are downstream of that missing operation.
#: Fact: (formal id, lengths, formal-domain cell, store cell,
#: PROCESS_GRAPH_OPERANDS cell proving the index edge, missing operation).
#: A compiler refusal
#: consumes this receipt.
SOURCE_TUPLE_KEY_NATIVE_GAP = declare_page(
    "source_tuple_key_native_gap", (
        RowField("callee_scope", K.SCOPE), RowField("store", K.VALUE_ID),
    ), tuple,
)
#: ``specialize_python_precision_widths``: the numeric scope a callsite
#: specialization owns, ``(authored function, receipt digest)`` ->
#: ``(scope, receipt)``, CONCORD, NOVEL(SOURCE_NUMERIC_SPECIALIZATION) from the
#: authored function's ``function_address`` cell.
SOURCE_NUMERIC_SPECIALIZATION_PAGE = declare_page(
    "source_numeric_specialization_concordance", (
        RowField("authored_scope", K.SCOPE), RowField("digest", K.NAME),
    ), tuple,
)
SOURCE_NUMERIC_SPECIALIZATION = declare_transform(
    "source_numeric_specialization", 1,
)
#: ``resolve_expression``: the Python identity program a call node resolved
#: to, ``(numeric scope, node)`` -> descriptor, CONCORD, DERIVED(the node's
#: identity cell).
SOURCE_PYTHON_IDENTITY = declare_page("source_python_identity_concordance", (
    RowField("numeric_scope", K.SCOPE), RowField("node", K.VALUE_ID),
), tuple)
#: The inert builtin iterable row contract ingested from
#: ``python_identity_programs.BUILTIN_ITERABLE_ELEMENTS``. Row is the exact
#: builtin class identity, fact is (element class, native scalar dtype).
BUILTIN_ITERABLE_ELEMENT = declare_page("builtin_iterable_element", (
    RowField("iterable_class", K.NAME),
), tuple)
#: Numerical region extraction: an exact consumer/operand edge whose source
#: Python identity program produces a compile-time schema identity.  The
#: operand remains source semantic evidence but is absent from the numerical
#: value ABI.  The fact is its SOURCE_PYTHON_IDENTITY cell; the operand
#: snapshot and both value identities are direct causes at PLANNER_HIERARCHY.
NUMERICAL_SCHEMA_OPERAND = declare_page("numerical_schema_operand", (
    RowField("consumer", K.PAGE_REF), RowField("role", K.LABEL),
    RowField("parent", K.PAGE_REF),
), tuple)

#: Numerical region extraction: an exact dtype keyword operand whose source
#: literal proof resolves to the consumer's settled PLAN_REGION_VALUE_DTYPE.
#: The operand snapshot, literal proofs, settled dtype cell, and both value
#: identities are direct causes. Geometry need not be settled for this fact.
#: The fact is ``(literal proof refs, normalized dtype)``.
NUMERICAL_DTYPE_OPERAND = declare_page("numerical_dtype_operand", (
    RowField("consumer", K.PAGE_REF), RowField("role", K.LABEL),
    RowField("parent", K.PAGE_REF),
), tuple)

#: A rank-one tensor constructor's runtime shape tuple has one exact scalar
#: member. Fact is (member canonical cell, tuple layout cell, operand snapshot
#: cell); the numerical region consumes that member as its dimension. This
#: is a derived view of SOURCE_AGGREGATE_LAYOUT and PROCESS_GRAPH_OPERANDS,
#: not a second shape or class authority.
NUMERICAL_CONSTRUCTOR_DIMENSION = declare_page(
    "numerical_constructor_dimension", (
        RowField("consumer", K.PAGE_REF), RowField("role", K.LABEL),
        RowField("parent", K.PAGE_REF),
    ), tuple,
)

# -- the reducer's numeric source facts, one row per (numeric scope, node) ---
#: ``_concord_source_precision_boundary``: an authored Precision boundary,
#: ``(numeric scope, value)`` -> ``(boundary kind, operand, limbs)``, CONCORD,
#: DERIVED(the value's and the operand's node identity cells).
SOURCE_PRECISION_BOUNDARY = declare_page(
    "source_precision_boundary_concordance", (
        RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
    ), tuple,
)
#: ``specialize_python_precision_widths``: a ``Precision(aggregate, n)``
#: lowered to a limb pack, ``(numeric scope, pack)`` -> ``(limb ids, limbs,
#: aggregate)``, CONCORD, DERIVED(the pack's, the aggregate's and each
#: limb's node identity cells).
SOURCE_PRECISION_PACK = declare_page("source_precision_pack_concordance", (
    RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
), tuple)
#: ``specialize_python_precision_widths`` / ``lower_python_precision``: the
#: exact source operation a wide value carries, ``(numeric scope, value)``
#: -> ``(operation, receiver, class, limbs)``, CONCORD, DERIVED(the value's
#: and its operands' node identity cells).
SOURCE_PRECISION_OPERATOR = declare_page(
    "source_precision_operator_concordance", (
        RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
    ), tuple,
)
#: ``_precision_indivisible_node_groups``: one non-separable Precision region,
#: ``(numeric scope, closing value)`` -> ``(members, promotes, collapses,
#: widths)``, CONCORD, DERIVED(the members' node identity cells and the
#: boundary cells they were grouped from).
SOURCE_PRECISION_REGION = declare_page(
    "source_precision_region_concordance", (
        RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
    ), tuple,
)
#: ``_atomic_indivisible_node_groups``: one declared atomic update (the
#: pursued body of an ``indexing.ATOMIC_UPDATE_OPERATIONS`` method),
#: ``(numeric scope, store value)`` -> ``(operation, members, observed,
#: store, ordering)``, CONCORD, DERIVED(the members' node identity cells).
#: The read, combine and store it names are one non-separable region; a
#: concurrent target emits them as one atomic read-modify-write.
SOURCE_ATOMIC_SITE = declare_page(
    "source_atomic_site_concordance", (
        RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
    ), tuple,
)
#: ``_concord_numeric_feature_projection``: a structural numeric field
#: projection, ``(numeric scope, result)`` -> ``(receiver, attribute, path,
#: descriptor receipt)``, CONCORD, DERIVED(the result's and the receiver's
#: node identity cells).
SOURCE_NUMERIC_COMPONENT = declare_page(
    "source_numeric_component_concordance", (
        RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
    ), tuple,
)
#: ``propagate_numeric_field_projections``: a numeric intrinsic's component
#: results, ``(numeric scope, call)`` -> ``(receiver, method, results)``,
#: CONCORD, DERIVED(the call's and the receiver's node identity cells).
SOURCE_NUMERIC_INTRINSIC = declare_page(
    "source_numeric_intrinsic_concordance", (
        RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
    ), tuple,
)
#: ``specialize_concorded_same_type_numeric_operator``: a ``_composed_binary``
#: bound to the receiver class's ``_binary_same``, ``(numeric scope, call)``
#: -> ``(receiver, other, operation, descriptor receipt, method)``, CONCORD,
#: DERIVED(the call's and its three operands' node identity cells).
SOURCE_NUMERIC_OPERATOR_SPECIALIZATION = declare_page(
    "source_numeric_operator_specialization_concordance", (
        RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
    ), tuple,
)
#: ``resolve_concorded_receiver_constructor``: ``type(receiver)(...)`` bound
#: to the receiver's concorded class, ``(numeric scope, call)`` ->
#: ``(receiver, class, limbs)``, CONCORD, DERIVED(the call's and the
#: receiver's node identity cells and the receiver's ``source_value_class``
#: cell the class was read from).
SOURCE_RECEIVER_CONSTRUCTOR = declare_page(
    "source_receiver_constructor_concordance", (
        RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
    ), tuple,
)
#: ``lower_class_operator_calls``: an authored operator dispatched through
#: the receiver's class table, ``(numeric scope, operator)`` -> ``(receiver,
#: class, method, method reference, reflected)``, CONCORD, DERIVED(the
#: operator's and the receiver's node identity cells and the receiver's
#: ``source_value_class`` cell).
SOURCE_OPERATOR_DISPATCH = declare_page(
    "source_operator_dispatch_concordance", (
        RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
    ), tuple,
)
#: ``resolve_expression``: a schema-type-guard ``IfExp`` whose body is its
#: own subject, ``(numeric scope, ifexp)`` -> ``(subject, normalized,
#: ensured type, guarded type)``, CONCORD, DERIVED(the ifexp's, the
#: subject's and the normalizing call's node identity cells).
SOURCE_TYPE_NORMALIZATION = declare_page(
    "source_type_normalization_concordance", (
        RowField("numeric_scope", K.SCOPE), RowField("value_id", K.VALUE_ID),
    ), tuple,
)
#: ``_concorded_static_parameter_bindings``: a parameter whose identity
#: source pursuit proved static (a classmethod's receiver is its class),
#: ``(authored function identity, parameter)`` -> ``("static_class",
#: module, qualname)``, CONCORD, DERIVED(the parameter's ``source_span``
#: cell and the bound class's ``static_symbol_definition`` cell).
SOURCE_PARAMETER_IDENTITY = declare_page(
    "source_parameter_identity_concordance", (
        RowField("function_scope", K.SCOPE), RowField("parameter", K.NAME),
    ), tuple,
)
#: An authored function parameter's evaluated literal default.  The writer
#: derives this row from the exact function, ast.arg and default-expression
#: SOURCE_SPAN cells at INGESTION. A missing row means no proved literal
#: default; literal entries in graph parameter_defaults are its read view.
SOURCE_PARAMETER_DEFAULT = declare_page(
    "source_parameter_default", (
        RowField("function_scope", K.SCOPE), RowField("parameter", K.NAME),
    ), SpecializationFact,
)
#: ``_lower_ast_source_to_ssa_impl``: the coefficient closure of a numeric
#: type an authored parameter annotation names, ``(type name, limbs)`` ->
#: the closure's descriptor receipts, CONCORD, DERIVED(the
#: ``static_symbol_definition`` cells of the wrapper classes the closure
#: names, read from the numeric feature type registry).
SOURCE_NUMERIC_TYPE_DEPENDENCY = declare_page(
    "source_numeric_type_dependency_concordance", (
        RowField("type_name", K.NAME), RowField("limbs", K.INDEX),
    ), tuple,
)
#: ``_lower_ast_source_to_ssa_impl``: the authored same-type ``_binary_same``
#: bodies a numeric type's arithmetic delegates to, ``(type name, limbs)``
#: -> ``("Owner._binary_same", ...)`` down the class's MRO, CONCORD,
#: DERIVED(the ``static_symbol_definition`` cells of the class and of each
#: ``_binary_same`` it names).
SOURCE_NUMERIC_METHOD_DEPENDENCY = declare_page(
    "source_numeric_method_dependency_concordance", (
        RowField("type_name", K.NAME), RowField("limbs", K.INDEX),
    ), tuple,
)
#: ``_lower_ast_source_to_ssa_impl``: an authored parameter whose composite
#: numeric annotation is materialized as a physical record, ``(function
#: name, parameter)`` -> ``(schema name, type name, limbs)``, CONCORD,
#: DERIVED(the annotation's ``source_span`` cell and the numeric type's
#: ``static_symbol_definition`` cell).
SOURCE_NUMERIC_PARAMETER_ABI = declare_page(
    "source_numeric_parameter_abi_concordance", (
        RowField("function", K.NAME), RowField("parameter", K.NAME),
    ), tuple,
)
#: ``_lower_ast_source_to_ssa_impl.numeric_record_schema``: the physical
#: record a composite numeric type is materialized as, ``(type name, limbs)``
#: -> ``(schema name, receipt)``, CONCORD, DERIVED(the
#: ``static_symbol_definition`` cell of the numeric type whose features
#: shape it and, for a complex layer, the nested coefficient record's own
#: row cell).
SOURCE_NUMERIC_RECORD_ABI = declare_page(
    "source_numeric_record_abi_concordance", (
        RowField("type_name", K.NAME), RowField("limbs", K.INDEX),
    ), tuple,
)
#: ``_lower_ast_source_to_ssa_impl.numeric_parameter_record_views``: a
#: formal Input whose propagated composite numeric descriptor selects a
#: physical record, ``(numeric scope, parameter, input)`` -> ``(schema name,
#: type name, limbs)``, CONCORD, DERIVED(the Input's node identity cell, its
#: ``source_value_class`` cell the descriptor was concorded on, and the
#: record's ``source_numeric_record_abi`` cell).
SOURCE_NUMERIC_PARAMETER_RECORD_VIEW = declare_page(
    "source_numeric_parameter_record_view_concordance", (
        RowField("numeric_scope", K.SCOPE), RowField("parameter", K.NAME),
        RowField("value_id", K.VALUE_ID),
    ), tuple,
)
#: ``_class_surface_ssa_program``: which authored target each evaluate-once
#: aggregate position of a destructuring assignment denotes, as
#: ``assignment_normalization`` rewrote it, ``(source scope, aggregate
#: temporary, position)`` -> target name, CONCORD, DERIVED(the
#: ``source_span`` cell of the projection statement the normalizer wrote).
ASSIGNMENT_PROJECTION_SOURCE = declare_page(
    "assignment_projection_source_concordance", (
        RowField("source_scope", K.NAME), RowField("aggregate", K.NAME),
        RowField("projection", K.INDEX),
    ), str,
)

# -- operation-owned result domains and scalar kernel operands ---------------
#: ``plan_region_to_ssa_instrs``: the domain an operation owns after the
#: existing numeric promotion/conversion law. ``(function scope, closure,
#: region name, output value)`` -> ``(opcode, dtype)``, CONCORD, DERIVED
#: from the exact output identity and consumed operand/conversion identities.
OPERATOR_RESULT_TYPE = declare_page("operator_result_type_concordance", (
    RowField("function_scope", K.SCOPE), RowField("closure", K.INDEX),
    RowField("region", K.NAME), RowField("output", K.VALUE_ID),
), tuple)
#: ``lower_tensor_calls_to_repository_ssa``: an exact scalar operand that
#: crosses by value into a scalar kernel, ``(function, result id)`` ->
#: ``("scalar_operand", position)``, CONCORD, DERIVED(the result's and the
#: scalar operand's ``ssa_value`` cells).
SCALAR_KERNEL_OPERAND = declare_page("scalar_kernel_operand_concordance", (
    RowField("function", K.SCOPE), RowField("result", K.VALUE_ID),
), tuple)
#: ``lower_tensor_calls_to_repository_ssa``: a reduction's native domain,
#: ``(function, result id)`` -> either the all-axis flat view
#: ``(source id, operation, source shape, element count)`` or the tagged
#: ``('axis-runtime', source id, operation, axis, keepdim, source
#: shape/rank/count ids, result shape/rank/count ids)``. CONCORD,
#: DERIVED(the scoped result, source, and runtime geometry ``ssa_value`` cells).
TENSOR_REDUCTION_DOMAIN = declare_page("tensor_reduction_domain_concordance", (
    RowField("function", K.SCOPE), RowField("result", K.VALUE_ID),
), tuple)

#: ``_concord_call_argument_operands``: which operand of the call node produced
#: each argument binding, ``(read scope, callsite, argument position)`` ->
#: ``(role, ordinal)``, CONCORD, DERIVED(the operand position's transition /
#: lexical read binding cell, else the call node's identity cell).
CALL_ARGUMENT_OPERAND = declare_page("call_argument_operand", (
    RowField("read_scope", K.SCOPE), RowField("callsite", K.VALUE_ID),
    RowField("position", K.INDEX),
), tuple)

#: ``_concord_item_operands``: the operand position a captured ``item()`` node
#: reads, ``(read scope, item id)`` -> ``(operand id, role, ordinal)``, CONCORD,
#: DERIVED(the operand position's transition / lexical read binding cell, else
#: the item node's identity cell; and the operand node's identity cell).
ITEM_OPERAND = declare_page("item_operand", (
    RowField("read_scope", K.SCOPE), RowField("item", K.VALUE_ID),
), tuple)

#: ``_record_aggregate_ledger_lookup``: every aggregate-ledger lookup, found or
#: not, ``(owner, value, "ledger_lookup")`` -> ``(state, leaf count, resident
#: count, node type, expression type, ledger keys, ...)``.  REVISE (each lookup
#: restates it), DERIVED(the aggregate node's identity cell and the cells of the
#: leaves still resident in the graph).
AGGREGATE_LEDGER = declare_page("aggregate_ledger", (
    RowField("owner", K.SCOPE), RowField("value", K.VALUE_ID),
    RowField("key", K.LABEL),
), tuple)
AGGREGATE_LEDGER_CAUSE_NOT_ON_BOOK = declare_reason(
    "aggregate_ledger_cause_not_on_book"
)

# Native object admission owns representation, not source identity. Its facts
# are DERIVED from the incumbent producer/operand/loop cells. Control and SSA
# carry only this cell reference; they must read the book before allocating or
# projecting, rather than trust an independently copied row receipt.
NATIVE_OBJECT_SOURCE = declare_page("native_object_source", (
    RowField("read_scope", K.SCOPE), RowField("value", K.VALUE_ID),
    RowField("role", K.LABEL),
), tuple)

#: ``_callsite_specialized_shell_type.record_and_return``: the return shape a
#: callsite specialization published in one round, ``(caller, callee, call)``
#: -> ``(shape, dtype)`` per output, REVISE (one column per round, so
#: ``oscillating_rows`` names a shape that is left and returned to), DERIVED(the
#: callee's return cells).
CALLSITE_RETURN_SPECIALIZATION_PAGE = declare_page("callsite_return_specialization", (
    RowField("caller", K.SCOPE), RowField("callee", K.SCOPE),
    RowField("call", K.VALUE_ID),
), tuple)
#: A specialization round whose published shape changed over the same return
#: cells (the cause is the settled argument descriptors, which are not cells).
SPECIALIZATION_ROUND_CAUSE_NOT_ON_BOOK = declare_reason(
    "specialization_round_cause_not_on_book"
)

#: ``_propagate_callsite_tensor_specializations``: a call result descriptor
#: replaced by the callee's exact specialized return, ``(caller, call)`` ->
#: ``(previous receipt, replacement receipt)``, REVISE, DERIVED(the callee's
#: return cells, the call node's identity cell).
CALLSITE_TENSOR_RESULT_SPECIALIZATION = declare_page(
    "callsite_tensor_result_specialization", (
        RowField("caller", K.SCOPE), RowField("call", K.VALUE_ID),
    ), tuple,
)
#: ``tensor_ssa_lowering``'s shape/dtype enrichment log: one row per
#: (function, value, field), one revision per write, fact ``(round, step,
#: old, new, authoritative, source value id)``; REVISE, DERIVED(the value's
#: ``ssa_value`` cell, the source value's cell).  ``oscillating_rows`` over
#: it names a value that left a shape and came back to it.
TENSOR_SHAPE_ENRICHMENT = declare_page("tensor_shape_enrichment", (
    RowField("function", K.NAME), RowField("value", K.VALUE_ID),
    RowField("field", K.LABEL),
), tuple)
#: ``_call_result_bindings``: the Indexed or declared named projection of one output path
#: of a call, ``(exact lexical read scope, call node, projection node)`` -> path;
#: CONCORD, DERIVED(the call node's cell, the projection node's cell). Named
#: intrinsic members additionally cite their admitted return class/layout,
#: selected field and exact projection operand snapshot. Node
#: ids are local to one graph copy. Two functions, or two copies of the same
#: function, can share node ids while naming different operand snapshots.
CALL_RESULT_PROJECTION = declare_page("call_result_projection_concordance", (
    RowField("function", K.SCOPE), RowField("call", K.VALUE_ID),
    RowField("projection", K.VALUE_ID),
), tuple)
#: A call-result aggregate projection that was replaced after specialization
#: or structural folding, ``(callsite copy, slot, stale projection)`` -> the
#: resident projection id; CONCORD, DERIVED(the stale and resident projection
#: identity cells), stage PLANNER_TENSOR_SPECIALIZATION.
CALLSITE_PROJECTION_IDENTITY = declare_page(
    "callsite_projection_identity_concordance", (
        RowField("callsite", K.SCOPE), RowField("slot", K.INDEX),
        RowField("stale_projection", K.VALUE_ID),
    ), int,
)
#: ``_class_surface_ssa_program``: an assignment target's projection of a call
#: result (``a, b = f(n)``), ``(caller symbol, call node, projection node)`` ->
#: ``(aggregate temporary, target name, projection node, target identity
#: history)``; CONCORD, DERIVED(the ``assignment_projection_source`` cell of the
#: target, the ``call_result_projection`` cell of the projection, the call
#: node's and projection node's identity cells), stage FRAME_BINDING.
ASSIGNMENT_PROJECTION_IDENTITY = declare_page(
    "assignment_projection_identity_concordance", (
        RowField("caller", K.SCOPE), RowField("call", K.VALUE_ID),
        RowField("projection", K.INDEX),
    ), tuple,
)
#: The settlement pass's first receipt for a re-proved value, ``(function,
#: value)`` -> ``(extents, dtype)``, CONCORD, DERIVED(the value's identity cell).
TENSOR_SHAPE_SETTLEMENT = declare_page("tensor_shape_settlement_concordance", (
    RowField("function", K.SCOPE), RowField("value", K.VALUE_ID),
), tuple)
# Canonical source-language class identities are concordance data.  Writers
# normalize before publication so readers never repair aliases while making a
# semantic decision.
def canonical_python_type_identity(identity: object) -> str:
    text = str(identity)
    builtin = {
        "bool", "bytearray", "bytes", "complex", "dict", "float",
        "frozenset", "int", "list", "object", "set", "str", "tuple",
        "NoneType",
    }
    if text in builtin:
        return f"builtins.{text}"
    if text.startswith("<class '") and text.endswith("'>"):
        class_name = text[8:-2]
        if class_name in builtin:
            return f"builtins.{class_name}"
    return text


def ensure_builtin_class_topology(book: object) -> None:
    """Publish Python's builtin class edges once as concordance facts.

    Each edge is DERIVED from the two classes' ``static_symbol_definition``
    cells (row ``("builtins", name, "")``), the book's record of an external
    declaration ingested by reference; the reducer reads the same cells when
    it publishes an authored class's builtin base.
    """

    import builtins
    import types

    from .identity_concordance import Derived, Mode
    from ..common.tensors.topological_reducer import (
        _static_symbol_definition_cell,
    )

    declarations = (
        (builtins.bool, builtins.int),
        (builtins.bytearray, builtins.object),
        (builtins.bytes, builtins.object),
        (builtins.complex, builtins.object),
        (builtins.dict, builtins.object),
        (builtins.float, builtins.object),
        (builtins.frozenset, builtins.object),
        (builtins.int, builtins.object),
        (builtins.list, builtins.object),
        (types.NoneType, builtins.object),
        (builtins.set, builtins.object),
        (builtins.str, builtins.object),
        (builtins.tuple, builtins.object),
    )
    page = book.page(CLASS_SUBTYPE)
    for derived, base in declarations:
        row = (
            canonical_python_type_identity(derived.__name__),
            canonical_python_type_identity(base.__name__),
        )
        if page.latest(row) is None:
            book.post(
                CLASS_SUBTYPE, row, row, stage=INGESTION,
                provenance=Derived((
                    _static_symbol_definition_cell(derived),
                    _static_symbol_definition_cell(base),
                )),
                mode=Mode.CONCORD,
            )


def canonical_python_subtype_identities(
    identity: object, *, book: object,
) -> tuple[str, ...]:
    """Exact alternatives admitted by the concorded class topology."""

    canonical = canonical_python_type_identity(identity)
    ensure_builtin_class_topology(book)
    admitted = {canonical}
    changed = True
    page = book.page(CLASS_SUBTYPE)
    while changed:
        changed = False
        for row in page.rows():
            if not isinstance(row, tuple) or len(row) != 2:
                continue
            derived, base = map(canonical_python_type_identity, row)
            if base in admitted and derived not in admitted:
                admitted.add(derived)
                changed = True
    return tuple(sorted(admitted))

# -- Pure GLSL numerical function ingestion -----------------------------------
# Original shader text is the root; scalarized SSA operations derive from it.
@dataclass(frozen=True)
class GLSLPureFunctionSource:
    name: str
    source: str

GLSL_FUNCTION_INGESTION = declare_stage('glsl_function_ingestion')
AUTHORED_GLSL_FUNCTION = declare_transform('authored_glsl_function', 0)
GLSL_PURE_FUNCTION_SOURCE = declare_page('glsl_pure_function_source', (
    RowField('function', K.SCOPE),
), GLSLPureFunctionSource)

# Scalar-to-batch wrapper: generated control derives from the callee identity.
@dataclass(frozen=True)
class ScalarBatchContract:
    callee: str
    capacity: int
    input_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    shared_argument_ids: tuple[int, ...] = ()

SCALAR_BATCH_LOWERING = declare_stage('scalar_batch_lowering')
SCALAR_BATCH_CONTRACT = declare_page('scalar_batch_contract', (
    RowField('function', K.SCOPE),
), ScalarBatchContract)


@dataclass(frozen=True)
class SourceComprehensionCapacityBound:
    """One scalar mapping row per iteration of an exact source sequence."""

    destination_cell: Ref
    source_cell: Ref
    loop_cell: Ref
    materializer_cell: Ref
    publication_cell: Ref
    loop_operands_cell: Ref
    control_cell: Ref
    placement_cell: Ref
    publication_path: tuple[Ref, ...] = ()


SOURCE_COMPREHENSION_CAPACITY_BOUND = declare_page(
    "source_comprehension_capacity_bound", (
        RowField("source_scope", K.SCOPE),
        RowField("destination_value_id", K.VALUE_ID),
    ), SourceComprehensionCapacityBound,
)


class SequenceLifetimeKind(Enum):
    LOCAL_NEW = "local_new"
    BORROWED = "borrowed"
    ADOPTED = "adopted"


@dataclass(frozen=True)
class SequenceStorageLifetime:
    """Descriptor birth lifetime; not permission to escape its native frame."""
    kind: SequenceLifetimeKind
    source_cell: Ref
    contract_cell: Ref
    column_cells: tuple[Ref, ...]
    length_cell: Ref
    capacity_cell: Ref
    owner_cell: Ref | None
    birth_cells: tuple[Ref, ...]
    parent_cell: Ref | None = None


SEQUENCE_STORAGE_LIFETIME = declare_page("sequence_storage_lifetime", (
    RowField("function_scope", K.SCOPE), RowField("sequence_value_id", K.VALUE_ID),
), SequenceStorageLifetime)


@dataclass(frozen=True)
class BorrowedRecordSpanRole:
    """Birth role of one direct-input record field pool member."""
    control_cell: Ref
    parent_cell: Ref
    projection: tuple


BORROWED_RECORD_SPAN_ROLE = declare_page("borrowed_record_span_role", (
    RowField("function_scope", K.SCOPE),
    RowField("field_source", K.PAGE_REF),
    RowField("role", K.LABEL),
), BorrowedRecordSpanRole)
