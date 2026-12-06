from __future__ import annotations

from dataclasses import replace

import pytest

from src.common.tensors.fused_ir import FusedProgram, Meta, OpStep
from src.compiler.control_source import (
    ControlDeploymentLane,
    ControlDeploymentRegion,
    CallBlock,
    ConditionalBlock,
    ControlProgram,
    ControlExpression,
    ControlSequenceMutation,
    ControlUniform,
    ExternalReferenceCallBlock,
    LoopBlock,
    LoopControlBlock,
    ParallelDeployment,
    RecursionRegion,
    SequenceBlock,
    SequenceMutationBlock,
    SequenceQueryBlock,
    ScalarFieldWriteBlock,
    StatementBlock,
    StateMachineTick,
    StreamPublishBlock,
    WhileBlock,
    overlay_scheduled_control,
)
from src.compiler.precompile_to_ssa import (
    _ControlSSABuilder,
    _canonicalize_non_dominating_loop_result_uses,
    _inject_field_slot_access,
    _install_loop_owned_table_queries,
    _materialize_control_constants,
    _settle_child_pool_operation_dtypes,
    _scoped_value_type_abi,
    _typed_region_occurrence,
    ResolvedSequenceSchema,
    find_ssa_cycles,
    lower_control_program_to_ssa,
    lower_class_navigation_to_ssa,
    lower_fused_integral_to_repository_ssa,
    lower_fused_program_to_ssa,
    lower_precompile_and_control_to_ssa,
    lower_control_sections_to_ssa,
    link_verified_source_region_integrals,
    merge_repository_ssa_modules,
    resolve_sequence_schemas,
)
from src.compiler.concordance_declarations import (
    INGESTION,
    INGEST_SOURCE,
    SOURCE_SPAN,
    SSA_VALUE,
    VALUE_TYPE_ABI,
    SSAValueFact,
    SSAValueOrigin,
    SpanFact,
    ValueTypeABIAlternative,
    ValueTypeABIFact,
)


def test_scoped_value_type_handoff_cannot_invent_a_missing_concordance_row():
    scope = ("typed", 0)
    fact = ValueTypeABIFact(("builtins.int",), (), (
        ValueTypeABIAlternative(
            "builtins.int", "scalar", "int64", (), 0,
            (("primitive_class_abi", "int"),),
            (Ref(VALUE_TYPE_ABI, (scope, 7), 0),),
        ),
    ))
    _book, token = begin_identity_book()
    try:
        with pytest.raises(ValueError, match="no authoritative concordance row"):
            _scoped_value_type_abi(scope, {7: fact})
    finally:
        end_identity_book(token)
from src.compiler.identity_concordance import (
    Derived,
    Mode,
    Novel,
    Ref,
    begin_identity_book,
    commit_sequence_row_layout,
    current_identity_book,
    end_identity_book,
    record_proven_shape,
)


def _seed_value(scope, value_id, dtype="float64"):
    """A test-authored value's ``ssa_value`` root: the test is its
    ingestion, as a source construct's span is a root."""

    return current_identity_book().post(
        SSA_VALUE, (scope, int(value_id)),
        SSAValueFact(dtype, (), SSAValueOrigin.MINTED),
        stage=INGESTION, provenance=Novel(INGEST_SOURCE, ()),
        mode=Mode.CONCORD,
    )
from src.compiler.ssa_fortran_backend import emit_module
from src.compiler.ssa_self_check import check_definition_dominance
from tests.compiler_provenance_inputs import publish_authored_ssa
from src.compiler.shell_reference_tables import (
    ClassNavigationMember,
    ClassNavigationRecord,
    ClassNavigationTable,
)
from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue


@pytest.fixture(autouse=True)
def _isolated_control_fixture_book():
    # Independent synthetic programs reuse planned_control and graph IDs.
    # They are not revisions of one compile: each needs its own book, while
    # repeated lowerings inside a test still share and test concordance.
    _book, token = begin_identity_book()
    try:
        yield
    finally:
        end_identity_book(token)
from src.transmogrifier.function_table import ParameterContract


def _program(*steps):
    value_ids = {0}
    value_ids.update(step.result_id for step in steps)
    return FusedProgram(
        version=1,
        feeds={0},
        steps=list(steps),
        outputs={"result": steps[-1].result_id},
        meta={
            value_id: Meta((4,), "float32", "glsl")
            for value_id in value_ids
        },
    )


def test_field_receiver_uses_typed_columns_only_for_heterogeneous_slots():
    """Mixed receiver scalars retain one logical slot map, not tagged values."""

    control = Function(
        "Receiver__report",
        [SSAValue(2, dtype="bool"), SSAValue(7, dtype="int64")],
        {"entry": BasicBlock("entry", [
            Instr("Return", [SSAValue(2, dtype="bool")], None),
        ])},
    )
    lowered, locations = _inject_field_slot_access(
        control,
        self_value_id=10,
        non_self_param_ids=(7,),
        field_ops=(("read", 2, 0), ("write", 7, 1)),
        field_count=2,
        output_value_ids=(2,),
        field_dtypes={0: "bool", 1: "int64"},
    )

    from src.compiler.id_space import MINTED, has_flag
    integer_column = locations[1][0]
    assert has_flag(integer_column, MINTED)
    assert locations == {0: (10, 0, "bool"), 1: (integer_column, 0, "int64")}
    assert [(value.id, value.dtype, value.shape) for value in lowered.args] == [
        (10, "bool", (1,)), (integer_column, "int64", (1,)), (7, "int64", ()),
    ]
    assert lowered.metadata["receiver_field_locations"] == (
        (0, 10, 0, "bool"), (1, integer_column, 0, "int64"),
    )
    geps = [
        instruction for instruction in lowered.blocks["entry"].instrs
        if instruction.op == "GetElementPtr"
    ]
    assert [instruction.args[0].id for instruction in geps] == [10, integer_column]


def test_shared_receiver_column_is_the_declared_self_formal():
    """A one-arena receiver holds several slots, so no field names it, but it
    is still the authored ``self`` formal: it must carry the parameter claim
    (``unaccounted-formal`` otherwise)."""

    from src.compiler.identity_concordance import CorrelationTable
    from src.transmogrifier.ssa import IRModule

    control = Function(
        "Receiver__init",
        [SSAValue(7, dtype="int64")],
        {"entry": BasicBlock("entry", [Instr("Ret", [], None)])},
        metadata={"authored_parameters": ("self", "scope")},
    )
    lowered, _locations = _inject_field_slot_access(
        control,
        self_value_id=10,
        non_self_param_ids=(7,),
        field_ops=(("write", 7, 0),),
        field_count=1,
        field_dtypes={0: "float64"},
        receiver_accounting={
            "program_abi_record": "Receiver",
            "program_abi_parameter": "self",
        },
    )

    receiver = lowered.args[0]
    assert receiver.id == 10
    assert receiver.accounting["program_abi_parameter"] == "self"
    module = IRModule({lowered.name: lowered})
    assert not [
        finding for finding in CorrelationTable.build(module).findings(module)
        if finding.kind == "unaccounted-formal" and finding.value_id == 10
    ]


def test_field_only_parameter_use_keeps_its_exact_authored_identity():
    """``self.value = value`` acquires its use during slot injection."""

    control = Function(
        "Receiver__init",
        [SSAValue(7, dtype="float64")],
        {"entry": BasicBlock("entry", [Instr("Ret", [], None)])},
        metadata={
            "authored_parameters": ("self", "value"),
            "parameter_names": (),
        },
    )
    lowered, _locations = _inject_field_slot_access(
        control,
        self_value_id=10,
        non_self_param_ids=(7,),
        non_self_parameters=(("value", 7),),
        field_ops=(("write", 7, 0),),
        field_count=1,
        field_dtypes={0: "float64"},
        receiver_accounting={
            "program_abi_record": "Receiver",
            "program_abi_parameter": "self",
        },
    )

    assert lowered.metadata["parameter_names"] == (("value", 7),)
    value = next(argument for argument in lowered.args if argument.id == 7)
    assert value.accounting["program_abi_parameter"] == "value"


def test_field_only_parameter_replaces_later_public_lexical_version():
    later = SSAValue(
        13, dtype="float64",
        accounting={"program_abi_parameter": "dt_min"},
    )
    control = Function(
        "Controller__init",
        [later],
        {"entry": BasicBlock("entry", [Instr("Ret", [], None)])},
        metadata={
            "authored_parameters": ("self", "dt_min"),
            "parameter_names": (("dt_min", 13),),
        },
    )

    lowered, _locations = _inject_field_slot_access(
        control,
        self_value_id=10,
        non_self_param_ids=(1,),
        non_self_parameters=(("dt_min", 1),),
        field_ops=(("write", 1, 0),),
        field_count=1,
        field_dtypes={0: "float64"},
        receiver_accounting={
            "program_abi_record": "Controller",
            "program_abi_parameter": "self",
        },
    )

    assert lowered.metadata["parameter_names"] == (("dt_min", 1),)
    arguments = {argument.id: argument for argument in lowered.args}
    assert arguments[1].accounting["program_abi_parameter"] == "dt_min"
    assert "program_abi_parameter" not in arguments[13].accounting


def test_field_receiver_rewrite_preserves_cfg_successors():
    predicate = SSAValue(7, dtype="bool")
    control = Function(
        "Receiver__branch",
        [predicate],
        {
            "entry": BasicBlock(
                "entry",
                [Instr("CondBr", [predicate], None)],
                ["if_true", "if_false"],
            ),
            "if_true": BasicBlock(
                "if_true", [Instr("Ret", [], None)], [],
            ),
            "if_false": BasicBlock(
                "if_false", [Instr("Ret", [], None)], [],
            ),
        },
    )


    lowered, _locations = _inject_field_slot_access(
        control,
        self_value_id=10,
        non_self_param_ids=(7,),
        field_ops=(("read", 20, 0),),
        field_count=1,
        output_value_ids=(),
        field_dtypes={0: "float64"},
    )

    assert lowered.blocks["entry"].successors == ["if_true", "if_false"]
    assert lowered.blocks["if_true"].successors == []
    assert lowered.blocks["if_false"].successors == []


def test_external_utf8_sequence_status_is_checked_before_consumption():
    control = ControlProgram(ExternalReferenceCallBlock(
        callsite_id=10,
        identity="builtins.repr",
        argument_value_ids=(1,),
        keyword_argument_value_ids=(),
        result_value_id=10,
        result_dtype="utf8_sequence",
        native_abi="cpython-c-api",
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="repr_utf8_status",
        first_value_id=20,
        region_value_meta={1: Meta((), "float64")},
        sequence_declarations=((10, "duplicates", 1, True),),
        sequence_initializations=((10, "duplicates", 1),),
        sequence_column_dtypes={10: ("int64",)},
    )

    assert shortfalls == ()
    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
    ]
    external = next(
        instruction for instruction in instructions
        if instruction.attributes.get("external_reference")
    )
    assert external.attributes["external_result_sequence"] == "utf8"
    assert external.args[0].dtype == "float64"
    assert any(
        instruction.op in {"Eq", "equal"}
        and instruction.attributes.get("external_result_status")
        == "utf8_sequence"
        for instruction in instructions
    )
    failure = next(
        instruction for instruction in instructions
        if instruction.attributes.get("callee") == "turing_validation_error"
        and instruction.attributes.get("external_result_status")
        == "utf8_sequence"
    )
    assert failure.attributes["error_code"] == 73


def test_field_write_versions_result_colliding_with_receiver_storage():
    written = SSAValue(18, dtype="float64")
    compute = Instr("Compute", [], written)
    control = Function(
        "Controller__update_dt_max",
        [],
        {"entry": BasicBlock("entry", [compute, Instr("Return", [], None)])},
    )

    lowered, locations = _inject_field_slot_access(
        control,
        self_value_id=18,
        non_self_param_ids=(),
        field_ops=(("write", 18, 0),),
        field_count=1,
        output_value_ids=(),
        field_dtypes={0: "float64"},
    )

    assert locations == {0: (18, 0, "float64")}
    assert compute.res.id != 18
    stores = [
        instruction for instruction in lowered.blocks["entry"].instrs
        if instruction.op == "Store"
    ]
    assert len(stores) == 1
    assert stores[0].args[0] is compute.res
    address = stores[0].args[1]
    gep = next(
        instruction for instruction in lowered.blocks["entry"].instrs
        if instruction.res is address
    )
    assert gep.args[0].id == 18


def test_arm_owned_field_write_colliding_with_receiver_storage_stays_in_its_arm():
    """The result that collides with the receiver column is versioned, and
    the write authored inside the ``if`` is stored in that arm -- not after
    the producer, which dominates every path."""

    _book, token = begin_identity_book()
    try:
        from src.compiler.concordance_declarations import SSA_FIELD_VERSION

        cell = Ref(SSA_FIELD_VERSION, ("probe",), 0)
        written = SSAValue(18, dtype="float64")
        compute = Instr("Compute", [], written)
        predicate = SSAValue(40, dtype="bool")
        authored = Instr(
            "Store", [written, SSAValue(20, dtype="float64")], None,
            attributes={
                "binding": "scalar_record_field_assignment",
                "field_state_cell": cell,
            },
        )
        control = Function(
            "Controller__update_dt_max",
            [predicate],
            {
                "entry": BasicBlock("entry", [
                    compute, Instr("CondBr", [predicate], None),
                ]),
                "if_true": BasicBlock("if_true", [
                    authored, Instr("Br", [], None),
                ]),
                "if_merge": BasicBlock("if_merge", [Instr("Return", [], None)]),
            },
        )

        lowered, _locations = _inject_field_slot_access(
            control,
            self_value_id=18,
            non_self_param_ids=(40,),
            field_ops=(("write", 18, 0), ("read", 20, 0)),
            field_count=1,
            output_value_ids=(),
            field_dtypes={0: "float64"},
            field_write_state_cells=(cell,),
        )
    finally:
        end_identity_book(token)

    assert compute.res.id != 18
    entry_stores = [
        instruction for instruction in lowered.blocks["entry"].instrs
        if instruction.op == "Store"
    ]
    arm_stores = [
        instruction for instruction in lowered.blocks["if_true"].instrs
        if instruction.op == "Store"
    ]
    assert entry_stores == []
    assert len(arm_stores) == 1
    assert arm_stores[0].args[0] is compute.res


def _slot_placeholder_control(cell):
    """A write-only receiver field written in the true arm only: control
    lowering left a ``slot_placeholder`` Store (destination = the value)."""

    written = SSAValue(18, dtype="int64")
    compute = Instr("Compute", [], written)
    predicate = SSAValue(40, dtype="bool")
    placeholder = Instr(
        "Store", [written, written], None,
        attributes={
            "binding": "scalar_record_field_assignment",
            "field_state_cell": cell,
            "slot_placeholder": True,
        },
    )
    return Function(
        "Box__set_if",
        [predicate],
        {
            "entry": BasicBlock("entry", [
                compute, Instr("CondBr", [predicate], None),
            ]),
            "if_true": BasicBlock("if_true", [
                placeholder, Instr("Br", [], None),
            ]),
            "if_merge": BasicBlock("if_merge", [Instr("Return", [], None)]),
        },
    ), compute


def test_claimed_slot_placeholder_is_replaced_by_the_arm_slot_store():
    """b6227658 / case fcc5e16c: the claimed placeholder leaves no marker,
    and the one real slot Store stays in the arm that authored it."""

    _book, token = begin_identity_book()
    try:
        from src.compiler.concordance_declarations import SSA_FIELD_VERSION

        cell = Ref(SSA_FIELD_VERSION, ("probe",), 0)
        control, compute = _slot_placeholder_control(cell)
        lowered, locations = _inject_field_slot_access(
            control,
            self_value_id=10,
            non_self_param_ids=(40,),
            field_ops=(("write", 18, 0),),
            field_count=1,
            output_value_ids=(),
            field_dtypes={0: "int64"},
            field_write_state_cells=(cell,),
        )
    finally:
        end_identity_book(token)

    stores = {
        name: [i for i in block.instrs if i.op == "Store"]
        for name, block in lowered.blocks.items()
    }
    every = [i for group in stores.values() for i in group]
    assert not [i for i in every if (i.attributes or {}).get("slot_placeholder")]
    assert not [i for i in every if i.args[0].id == i.args[1].id]
    assert stores["entry"] == [] and stores["if_merge"] == []
    assert len(stores["if_true"]) == 1
    store = stores["if_true"][0]
    assert store.args[0] is compute.res
    gep = next(
        i for i in lowered.blocks["if_true"].instrs if i.res is store.args[1]
    )
    assert gep.op == "GetElementPtr"
    assert gep.args[0].id == locations[0][0]


def test_unclaimed_slot_placeholder_is_refused():
    """A placeholder Store with no field write to claim it would reach the
    emitted code with its value as its destination: refuse it."""

    _book, token = begin_identity_book()
    try:
        from src.compiler.concordance_declarations import SSA_FIELD_VERSION

        cell = Ref(SSA_FIELD_VERSION, ("probe",), 0)
        control, _compute = _slot_placeholder_control(cell)
        with pytest.raises(ValueError, match="slot placeholder Store"):
            _inject_field_slot_access(
                control,
                self_value_id=10,
                non_self_param_ids=(40,),
                field_ops=(),
                field_count=1,
                output_value_ids=(),
                field_dtypes={0: "int64"},
                field_write_state_cells=(),
            )
    finally:
        end_identity_book(token)


def test_region_output_versions_declared_inout_formal():
    control = ControlProgram(
        StatementBlock(("__scheduled_region_0__",)),
        region_indices=(0,),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={0: ((18,), (18,))},
        region_value_meta={18: Meta((), "float64")},
        inout_value_ids=(18,),
    )

    assert shortfalls == ()
    formal = next(value for value in function.args if value.id == 18)
    projection = next(
        instruction for instruction in function.blocks["entry"].instrs
        if instruction.op == "Load"
        and instruction.attributes.get("source_output_id") == 18
    )
    assert projection.res is not formal
    assert projection.res.id != formal.id
    assert projection.res.accounting["source_value_id"] == 18
    assert projection.res.accounting["ssa_inout_write_version"] is True


def test_structural_integral_lowers_resident_mapping_store_not_numeric_slots():
    program = FusedProgram(
        version=1,
        feeds={13, 19, 289},
        steps=[OpStep(0, "IndexedStore", [289, 13, 19], {}, 290)],
        outputs={"mutated": 290},
        meta={},
        extras={
            "structural_resident_table_contract": {
                "schema": "turing.structural-resident-table-integral.v1",
                "sequences": [{
                    "sequence_id": 289,
                    "policy": "unique",
                    "column_count": 2,
                    "writable": True,
                    "column_dtypes": ["int64", "int64"],
                    "storage_identity": "Builder.external_values",
                    "value_record": "SSAValue",
                    "value_optional": True,
                }],
                "stores": [{
                    "effect_value_id": 290,
                    "key_value_id": 13,
                    "stored_value_id": 19,
                    "sequence_value_id": 289,
                }],
            },
        },
    )

    module, outputs, exports, shortfalls = (
        lower_fused_integral_to_repository_ssa(
            program, function_name="restore_external_value",
        )
    )

    assert shortfalls == ()
    assert exports == ("restore_external_value",)
    assert outputs == {"restore_external_value": ()}
    function = module.functions["restore_external_value"]
    calls = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
    ]
    assert calls[0].attributes["ssa_sequence_operation"] == "table_store"
    assert calls[0].attributes["callee"] in module.functions
    assert module.sequence_tables["restore_external_value"].sequences[
        289
    ].column_dtypes == ("int64", "int64")
    previous = next(value for value in function.args if value.id == 19)
    assert previous.accounting == {
        "structural_record_identity": "SSAValue",
        "structural_record_handle": True,
    }



def test_control_wrapper_materializes_authored_constants_outside_its_abi():
    dynamic = SSAValue(0, dtype="int")
    literal = SSAValue(1, dtype="int")
    result = SSAValue(2, dtype="int")
    function = Function(
        "control",
        [dynamic, literal],
        {"entry": BasicBlock("entry", [Instr("Add", [dynamic, literal], result)])},
    )

    _materialize_control_constants(
        function, {1: 8}, value_dtypes={0: "int", 1: "int"},
    )

    assert [argument.id for argument in function.args] == [0]
    instruction = function.blocks["entry"].instrs[0]
    assert instruction.op == "Const"
    assert instruction.res.id == 1
    assert instruction.res.dtype == "int"
    assert instruction.attributes == {"value": 8}
    assert function.metadata["authored_constant_values"] == ((1, 8),)


def test_repeat_lowers_as_native_fortran_axis_tiling():
    program = FusedProgram(
        version=1,
        feeds={0},
        steps=[
            OpStep(
                0,
                "slice",
                [0],
                {
                    "slice_kind": "axis",
                    "dim": 1,
                    "start": 0,
                    "step": 1,
                    "count": 1,
                },
                1,
            ),
            OpStep(
                1,
                "repeat",
                [1],
                {"repeats": 2, "dim": 0},
                2,
            ),
        ],
        outputs={"result": 2},
        meta={
            0: Meta((3, 1, 4), "float32", "cpu"),
            1: Meta((3, 1, 4), "float32", "cpu"),
            2: Meta((6, 1, 4), "float32", "cpu"),
        },
    )

    function, shortfalls = lower_fused_program_to_ssa(program)
    output = next(
        instruction.res
        for instruction in function.blocks["entry"].instrs
        if instruction.res is not None and instruction.res.id == 2
    )
    module = emit_module(
        {function.name: function},
        outputs={function.name: [output]},
    )

    assert shortfalls == ()
    assert module.complete, [item.format() for item in module.shortfalls]
    assert "mod(" in module.source
    assert "= 1, 6" in module.source
    assert "1:1, :)([" not in module.source


def test_numerical_tensor_ops_call_real_imported_llvm_algorithms():
    program = _program(
        OpStep(0, "neg", [0], {}, 1),
        OpStep(1, "add", [1], {"right_scalar": 1.0}, 2),
    )

    function, shortfalls = lower_fused_program_to_ssa(program)

    assert shortfalls == ()
    assert [instruction.op for instruction in function.blocks["entry"].instrs] == [
        "Call",
        "Call",
        "Ret",
    ]
    assert function.blocks["entry"].instrs[0].res.id == 1
    assert function.blocks["entry"].instrs[0].attributes["callee"] == (
        "unary_double"
    )
    assert function.blocks["entry"].instrs[1].attributes["callee"] == (
        "binary_scalar_double"
    )
    assert function.blocks["entry"].instrs[1].attributes["right_scalar"] == 1.0


def test_tensor_normalization_and_cast_like_have_typed_ssa_identities():
    program = FusedProgram(
        version=1,
        feeds={0, 1, 9},
        steps=[
            OpStep(0, "tensor", [0], {}, 2),
            OpStep(
                1,
                "cast_like",
                [9, 2, 1],
                {
                    "target_from_operand": 1,
                    "python_replacement_kind": "operator",
                    "argument_count": 2,
                },
                3,
            ),
        ],
        outputs={"result": 3},
        meta={
            value_id: Meta((), "float64", "cpu")
            for value_id in (0, 1, 2, 3, 9)
        },
    )

    function, shortfalls = lower_fused_program_to_ssa(program)

    assert shortfalls == ()
    assert [item.op for item in function.blocks["entry"].instrs] == [
        "CastLike", "CastLike", "Ret",
    ]
    assert [item.id for item in function.blocks["entry"].instrs[1].args] == [
        2, 1,
    ]


def test_random_source_lowers_to_repository_ssa_feature_call():
    program = FusedProgram(
        version=1,
        feeds=set(),
        steps=[
            OpStep(
                0,
                "random_source",
                [],
                {"shape": (4,), "seed": 7, "seed0": 11, "seed1": 13},
                0,
            ),
        ],
        outputs={"result": 0},
        meta={0: Meta((4,), "float64", "cpu")},
    )

    function, shortfalls = lower_fused_program_to_ssa(program)
    call = function.blocks["entry"].instrs[0]

    assert shortfalls == ()
    assert call.op == "Call"
    assert call.attributes["callee"] == "xoroshiro128ss_fill_double"
    assert call.attributes["seed"] == 7


def test_native_fortran_ops_keep_mean_and_span_fill_in_ssa():
    program = _program(
        OpStep(0, "mean", [0], {}, 1),
        OpStep(1, "zeros_like", [0], {}, 2),
        OpStep(2, "add", [1, 2], {}, 3),
    )

    function, shortfalls = lower_fused_program_to_ssa(program)

    assert shortfalls == ()
    instructions = function.blocks["entry"].instrs
    assert [instruction.op for instruction in instructions] == [
        "Call",
        "Call",
        "Call",
        "Ret",
    ]
    assert instructions[0].attributes["tensor_operation"] == "mean"
    assert instructions[1].attributes['tensor_operation'] == 'zeros_like'


def test_class_navigation_has_general_ssa_semantic_procedures():
    navigation = ClassNavigationTable((ClassNavigationRecord(
        identity="Vault",
        permissions=("vault:enter",),
        members=(ClassNavigationMember(
            name="read",
            identity="Vault.read",
            kind="method",
            storage=None,
            function_reference=7,
            permissions=("vault:read",),
        ),),
        instantiation_functions=(),
    ),))

    module = lower_class_navigation_to_ssa(navigation)

    assert set(module.functions) == {
        "turing.class.lookup",
        "turing.class.instantiate",
        "turing.class.resolve_member",
        "turing.class.evaluate_permission",
    }
    operations = {
        instruction.op
        for function in module.functions.values()
        for instruction in function.blocks["entry"].instrs
    }
    assert operations <= {"Const", "Eq", "And", "LAnd", "Select", "Ret"}
    assert {"ClassLookup", "ClassInstantiate", "ResolveMember", "EvaluatePermission"}.isdisjoint(operations)
    resolve = module.functions["turing.class.resolve_member"]
    assert resolve.blocks["entry"].instrs[0].attributes[
        "class_navigation_lut"
    ]["classes"][0]["members"][0]["function_reference"] == 7
    assert [value.dtype for value in resolve.blocks["entry"].instrs[-1].args] == [
        "int32", "int32", "bool",
    ]
    emitted = emit_module(module, name="class_navigation_probe")
    assert emitted.api.metadata["class_table_schema"] == (
        "turing.repository-ssa-class-table.v1"
    )
    assert emitted.api.metadata["class_table"][0]["identity"] == "Vault"
    # The declaration derives from the method's source span; the test
    # authors that span as a root.
    span = current_identity_book().post(
        SOURCE_SPAN, ("vault_module", "Vault.read", ""),
        SpanFact("FunctionDef", 1, 0, 2, 0, "test"),
        stage=INGESTION, provenance=Novel(INGEST_SOURCE, ()),
        mode=Mode.CONCORD,
    )
    reference = module.function_table.declare(
        "read",
        qualified_name="Vault.read",
        parameter_contracts=(ParameterContract(
            "self", transfer="alias", access="inout", storage="record",
            scope="caller",
        ),),
        source=span,
    )
    emitted = emit_module(module, name="class_navigation_function_probe")
    assert emitted.api.metadata["function_table_schema"] == (
        "turing.repository-ssa-function-table.v1"
    )
    assert emitted.api.metadata["function_table"] == [{
        "reference": reference.address,
        "name": "read",
        "qualified_name": "Vault.read",
        "state": "declared",
        "recursive": False,
        "parameter_contracts": [{
            "name": "self",
            "transfer": "alias",
            "access": "inout",
            "storage": "record",
            "scope": "caller",
        }],
    }]


def test_numerical_lowering_routes_scatter_through_real_llvm_algorithm():
    program = _program(
        OpStep(0, "scatter", [0], {}, 1),
        OpStep(1, "add", [1], {"right_scalar": 1.0}, 2),
    )

    function, shortfalls = lower_fused_program_to_ssa(program)

    assert shortfalls == ()
    assert [instruction.op for instruction in function.blocks["entry"].instrs] == [
        "Call",
        "Call",
        "Ret"
    ]
    assert function.blocks["entry"].instrs[0].attributes["callee"] == (
        "scatter_sum_double"
    )


@pytest.mark.parametrize("reduce", ["sum", "mean", "max", "min"])
def test_precompile_scatter_reduction_policy_selects_exact_kernel(reduce):
    program = _program(OpStep(0, "scatter", [0], {"reduce": reduce}, 1))

    function, shortfalls = lower_fused_program_to_ssa(program)

    assert shortfalls == ()
    assert function.blocks["entry"].instrs[0].attributes["callee"] == (
        f"scatter_{reduce}_double"
    )


def test_precompile_scatter_invalid_reduction_policy_is_refused_by_name():
    program = _program(OpStep(0, "scatter", [0], {"reduce": "median"}, 1))

    _, shortfalls = lower_fused_program_to_ssa(program)

    scatter_shortfalls = [item for item in shortfalls if item.name == "scatter"]
    assert len(scatter_shortfalls) == 1
    assert "scatter reduce='median'" in scatter_shortfalls[0].reason


def test_planner_loop_becomes_phi_cfg_cycle_with_region_call():
    control = ControlProgram(
        LoopBlock(
            "iteration",
            "0",
            "frame_count",
            "1",
            StatementBlock(("__scheduled_region_7__",)),
        ),
        region_indices=(7,),
        uniforms=(ControlUniform("frame_count", 40, "int"),),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
    )
    cycles = find_ssa_cycles(function)

    assert shortfalls == ()
    assert len(cycles) == 1
    assert cycles[0].represented_by_phi
    assert cycles[0].phi_blocks == ("loop_header",)
    assert [
        instruction.op
        for instruction in function.blocks["loop_header"].instrs
    ] == ["Phi", "Lt", "CondBr"]
    assert function.blocks["loop_body"].instrs[0].op == "Call"
    assert function.blocks["loop_body"].instrs[0].attributes[
        "region_index"
    ] == 7


def test_combined_lowering_retains_sequence_order_and_cycle_report():
    program = _program(OpStep(0, "mul", [0], {"right_scalar": 2}, 1))
    control = ControlProgram(
        SequenceBlock((
            StatementBlock(("__scheduled_region_0__",)),
            LoopBlock(
                "i",
                "0",
                "count",
                "1",
                StatementBlock(("__scheduled_region_1__",)),
            ),
        )),
        region_indices=(0, 1),
        uniforms=(ControlUniform("count", 9, "int"),),
    )

    result = lower_precompile_and_control_to_ssa(program, control)

    assert {
        "numerical_precompile",
        "planned_control",
        "binary_scalar_double",
    } <= set(result.module.functions)
    assert len(result.cycles) == 1
    assert result.cycles[0].represented_by_phi
    assert result.shortfalls == ()


def test_structural_region_ops_are_ssa_values_and_indexes_are_legalized():
    root = _program(OpStep(0, "mul", [0], {"right_scalar": 2}, 1))
    region = FusedProgram(
        version=1,
        feeds={10, 11, 12},
        steps=[
            OpStep(0, "getattr", [10], {"attribute": "items"}, 13),
            OpStep(1, "Indexed", [13, 11], {}, 14),
            OpStep(2, "IndexedStore", [13, 11, 12], {}, 15),
            OpStep(3, "tolist", [14], {}, 16),
        ],
        outputs={"read": 14, "stored": 15, "host_view": 16},
        meta={
            value_id: Meta((), None, None)
            for value_id in range(10, 17)
        },
    )
    control = ControlProgram(
        StatementBlock(("__scheduled_region_0__",)),
        region_indices=(0,),
    )

    result = lower_precompile_and_control_to_ssa(
        root, control, region_programs={0: region},
    )

    assert result.shortfalls == ()
    operations = [
        instruction.op
        for block in result.module.functions["numerical_region_0"].blocks.values()
        for instruction in block.instrs
    ]
    assert "GetAttr" in operations
    assert "Call" in operations
    assert "Indexed" not in operations
    assert "IndexedStore" not in operations
    assert operations.count("GetElementPtr") == 2
    assert "Load" in operations
    assert "Store" in operations
    store = next(
        instruction
        for block in result.module.functions["numerical_region_0"].blocks.values()
        for instruction in block.instrs
        if instruction.op == "Store"
    )
    assert store.attributes["lowered_from"] == "IndexedStore"
    assert store.attributes["source_effect_value_id"] == 15


def test_index_dtype_propagation_is_scoped_per_function_identity():
    from src.compiler.ir_indexing import lower_indexing_to_ssa_addressing

    base = SSAValue(1, dtype="int64", shape=(3,))
    index = SSAValue(2, dtype="int64")
    loaded = SSAValue(3, dtype="float64")
    region = Function(
        "region", [base, index],
        {"entry": BasicBlock("entry", [Instr("Indexed", [base, index], loaded)])},
    )
    aggregate = SSAValue(3, dtype="ssa.aggregate")
    root = Function("root", [], {"entry": BasicBlock("entry", [])})
    root.args.append(aggregate)

    # Stands in for precompile_to_ssa's _mint_ssa_id/_value_cell ssa_value rows.
    publish_authored_ssa({"region": region, "root": root})
    lower_indexing_to_ssa_addressing({"region": region, "root": root})

    region_result = next(
        instruction.res
        for instruction in region.blocks["entry"].instrs
        if instruction.op == "Load"
    )
    assert region_result.dtype == "int64"
    assert aggregate.dtype == "ssa.aggregate"


def test_index_address_lowering_preserves_slice_semantics():
    from src.compiler.ir_indexing import lower_indexing_to_ssa_addressing

    base = SSAValue(1, dtype="float64", shape=(3,))
    selector = SSAValue(2)
    selected = SSAValue(3, dtype="float64", shape=(2,))
    replacement = SSAValue(4, dtype="float64", shape=(2,))
    stored = SSAValue(5, dtype="float64", shape=(3,))
    function = Function("slice_views", [base, replacement], {
        "entry": BasicBlock("entry", [
            Instr("Const", [], selector, attributes={
                "value": slice(None, 2),
            }),
            Instr("Indexed", [base, selector], selected),
            Instr("IndexedStore", [base, selector, replacement], stored),
            Instr("Ret", [stored], None),
        ]),
    })

    # Stands in for precompile_to_ssa's _mint_ssa_id/_value_cell ssa_value rows.
    publish_authored_ssa({function.name: function})
    lower_indexing_to_ssa_addressing({function.name: function})

    operations = [
        instruction.op
        for instruction in function.blocks["entry"].instrs
    ]
    assert operations == ["Const", "Indexed", "IndexedStore", "Ret"]


def test_record_field_getattr_becomes_a_loaded_region_capture():
    from src.compiler.hierarchical_plan import PlanClosure, PlanLine

    region = PlanClosure(
        "region_0",
        captures=(5, 7),
        items=(
            PlanLine.create(
                "getattr",
                inputs=(5,),
                outputs=(6,),
                attributes={"attribute": "gain"},
            ),
            PlanLine.create("Add", inputs=(6, 7), outputs=(8,)),
        ),
        value_shapes=tuple(
            (value_id, (), "float64") for value_id in (5, 6, 7, 8)
        ),
    )
    hierarchy = PlanClosure("root", (), (region,))
    control = ControlProgram(
        StatementBlock(("__scheduled_region_0__",)),
        region_indices=(0,),
    )

    module, shortfalls, _outputs = lower_control_sections_to_ssa(
        control,
        hierarchy_plan=hierarchy,
        identity_table={"self": (5,), "input": (7,), "result": (8,)},
        function_outputs=("result",),
        function_parameters=("self", "input"),
        self_value_id=5,
        receiver_parameter="self",
        field_ops=(("read", 6, 0),),
        field_count=1,
        field_names=("gain",),
        record_identity="Gain",
    )

    assert shortfalls == ()
    region_function = module.functions["planned_control__planned_region_0"]
    assert [value.id for value in region_function.args] == [7, 6]
    assert region_function.metadata["source_region_integral"] == {
        "schema": "turing.source-region-integral.v1",
        "owner": "planned_control",
        "plan_name": "region_0",
        "region_index": 0,
        "closure_id": -1,
        "identity_token_chain": (
            "source-region", "planned_control", "closure:-1", "region_0",
        ),
        "capture_value_ids": (7, 6),
        "output_value_ids": (8,),
    }
    assert [instruction.op for instruction in region_function.blocks["entry"].instrs] == [
        "Add", "Ret"
    ]
    assert [v.id for v in region_function.blocks['entry'].instrs[-1].args] == [8]
    control_operations = [
        instruction.op
        for block in module.functions["planned_control"].blocks.values()
        for instruction in block.instrs
    ]
    assert "GetAttr" not in control_operations
    assert "getattr" not in control_operations
    assert "GetElementPtr" in control_operations
    assert "Load" in control_operations


def test_control_section_lowering_reports_phase_progress():
    events = []
    control = ControlProgram(StatementBlock(()), region_indices=())

    module, shortfalls, _outputs = lower_control_sections_to_ssa(
        control, progress=events.append,
    )

    assert shortfalls == ()
    assert "planned_control" in module.functions
    assert any("start; regions=0" in event for event in events)
    assert any("control lowering complete" in event for event in events)
    assert any("complete; functions=" in event for event in events)


def test_region_body_free_value_supplements_planner_captures():
    from src.compiler.hierarchical_plan import PlanClosure, PlanLine

    region = PlanClosure(
        "region_0",
        captures=(2,),
        items=(PlanLine.create("Add", inputs=(1, 2), outputs=(3,)),),
        value_shapes=tuple(
            (value_id, (), "float64") for value_id in (1, 2, 3)
        ),
    )
    control = ControlProgram(
        StatementBlock(("__scheduled_region_0__",)),
        region_indices=(0,),
    )

    module, shortfalls, _outputs = lower_control_sections_to_ssa(
        control,
        hierarchy_plan=PlanClosure("root", (), (region,)),
        required_output_value_ids=(3,),
    )

    assert shortfalls == ()
    lowered = module.functions["planned_control__planned_region_0"]
    assert [value.id for value in lowered.args] == [2, 1]
    assert lowered.metadata["source_region_integral"][
        "capture_value_ids"
    ] == (2, 1)


def test_planning_concordance_canonicalizes_region_capture_and_call():
    from src.compiler.hierarchical_plan import PlanClosure, PlanLine
    from src.compiler.identity_concordance import IdentityPage

    region = PlanClosure(
        "region_0",
        captures=(378, 49),
        items=(PlanLine.create("Add", inputs=(378, 49), outputs=(385,)),),
        value_shapes=tuple(
            (value_id, (), "float64") for value_id in (49, 377, 378, 385)
        ),
    )
    control = ControlProgram(
        StatementBlock(("__scheduled_region_0__",)),
        region_indices=(0,),
    )

    concordance = IdentityPage("planning_value_concordance")
    concordance.bind_alias("planned_control", 378, 377)
    module, shortfalls, _outputs = lower_control_sections_to_ssa(
        control,
        hierarchy_plan=PlanClosure("root", (), (region,)),
        value_concordance=concordance,
        required_output_value_ids=(385,),
    )

    assert shortfalls == ()
    lowered = module.functions["planned_control__planned_region_0"]
    assert [value.id for value in lowered.args] == [377, 49]
    assert [value.id for value in lowered.blocks["entry"].instrs[0].args] == [
        377, 49,
    ]
    caller = module.functions["planned_control"]
    call = next(
        instruction
        for block in caller.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
    )
    assert [value.id for value in call.args] == [377, 49]
    assert call.attributes["feed_ids"] == (377, 49)
    assert concordance.resolve_alias("planned_control", 378) == 377


def test_planning_concordance_owns_alias_chains_and_rejects_cycles():
    import pytest

    from src.compiler.identity_concordance import IdentityPage

    concordance = IdentityPage("planning_value_concordance")
    concordance.bind_alias("step", 380, 379)
    concordance.bind_alias("step", 379, 377)

    assert concordance.resolve_alias("step", 380) == 377
    assert concordance.alias_bindings("step") == {380: 379, 379: 377}

    concordance.bind_alias("step", 377, 380)
    with pytest.raises(ValueError, match="cyclic planning identity concordance"):
        concordance.resolve_alias("step", 380)


def test_concordant_alias_bindings_reject_private_disagreement():
    import pytest

    from src.compiler.identity_concordance import (
        IdentityPage,
        concordant_alias_bindings,
    )

    concordance = IdentityPage("planning_value_concordance")
    concordance.bind_alias("step", 376, 375)

    assert concordant_alias_bindings(
        "step", {376: 375}, page=concordance,
    ) == {376: 375}
    with pytest.raises(ValueError, match="identity concordance disagreement"):
        concordant_alias_bindings(
            "step", {376: 374}, page=concordance,
        )


def test_verified_source_region_link_replaces_only_an_exact_structural_abi():
    token_chain = (
        "source-region", "planned_control", "closure:1", "region_0",
    )
    argument = SSAValue(1, dtype="float64")
    result = SSAValue(2, dtype="float64")
    metadata = {
        "source_region_integral": {
            "schema": "turing.source-region-integral.v1",
            "identity_token_chain": token_chain,
        },
    }
    current = Function(
        "planned_control__planned_region_0", [argument],
        {"entry": BasicBlock("entry", [Instr("Neg", [argument], result)])},
        metadata=dict(metadata),
    )
    linked = Function(
        current.name, [argument],
        {"entry": BasicBlock("entry", [Instr("Abs", [argument], result)])},
        metadata=dict(metadata),
    )
    module = IRModule({current.name: current})
    outputs = {current.name: (result,)}
    linked_module = IRModule({linked.name: linked})

    receipts = link_verified_source_region_integrals(
        module,
        outputs,
        {token_chain: (
            linked_module,
            {linked.name: (result,)},
            {
                "status": "verified",
                "identity_token_chain": token_chain,
                "probe_count": 3,
            },
        )},
    )

    assert receipts == ({
        "ssa_function": current.name,
        "identity_token_chain": list(token_chain),
        "status": "linked",
        "probe_count": 3,
    },)
    assert module.functions[current.name].blocks["entry"].instrs[0].op == "Abs"


def test_stale_source_region_link_falls_back_to_current_source_lowering():
    token_chain = (
        "source-region", "planned_control", "closure:1", "region_0",
    )
    argument = SSAValue(1, dtype="float64")
    result = SSAValue(2, dtype="float64")
    current = Function(
        "planned_control__planned_region_0", [argument],
        {"entry": BasicBlock("entry", [Instr("Neg", [argument], result)])},
        metadata={"source_region_integral": {
            "identity_token_chain": token_chain,
        }},
    )
    stale_argument = SSAValue(99, dtype="float64")
    linked = Function(
        current.name, [stale_argument], current.blocks,
        metadata=current.metadata,
    )
    module = IRModule({current.name: current})

    receipt, = link_verified_source_region_integrals(
        module,
        {current.name: (result,)},
        {token_chain: (
            IRModule({linked.name: linked}),
            {linked.name: (result,)},
            {
                "status": "verified",
                "identity_token_chain": token_chain,
                "probe_count": 3,
            },
        )},
    )

    assert receipt["status"] == "fallback"
    assert receipt["reason"] == "input-abi-mismatch"
    assert module.functions[current.name] is current


def test_repository_module_merge_retains_numerical_and_object_surfaces():
    from src.transmogrifier.ssa import (
        BasicBlock,
        Function,
        SSAClassDefinition,
        SSAClassField,
        SSAClassTable,
        SSARecordDescriptor,
        SSARecordFieldDescriptor,
        SSARecordFieldStorage,
        SSARecordTable,
    )

    numerical = Function("numeric", [], {"entry": BasicBlock("entry", [])})
    method = Function("Thing__run", [], {"entry": BasicBlock("entry", [])})
    record = SSARecordDescriptor(
        10,
        "Thing",
        (SSARecordFieldDescriptor(
            "value",
            SSARecordFieldStorage.SCALAR,
            value_ids=(10,),
            offset=0,
        ),),
    )
    primary = IRModule({numerical.name: numerical})
    # The record descriptor stands on its field value's cell.
    record_table = SSARecordTable(owner=method.name)
    record_table.register(record, sources=(_seed_value(method.name, 10),))
    objects = IRModule(
        {method.name: method},
        class_table=SSAClassTable((SSAClassDefinition(
            "Thing", (SSAClassField("value", 0),), (),
        ),)),
        record_tables={method.name: record_table},
    )

    merged = merge_repository_ssa_modules(primary, objects)

    assert set(merged.functions) == {"numeric", "Thing__run"}
    assert merged.class_table.by_identity("Thing") is not None
    assert merged.record_tables["Thing__run"].records[10] == record


def test_repository_module_merge_preserves_and_checks_backend_contracts():
    from src.compiler.ir_identities import PRECISION_PIPELINE_METADATA
    primary, dependency = IRModule({}), IRModule({})
    primary.metadata[PRECISION_PIPELINE_METADATA] = {"precision": "float64"}
    dependency.metadata["shell_io"] = {"inputs": ()}
    merged = merge_repository_ssa_modules(primary, dependency)
    assert merged.metadata[PRECISION_PIPELINE_METADATA] == {"precision": "float64"}
    assert merged.metadata["shell_io"] == {"inputs": ()}
    dependency.metadata[PRECISION_PIPELINE_METADATA] = {"precision": "float32"}
    with pytest.raises(ValueError, match="conflicting composed SSA module contract"):
        merge_repository_ssa_modules(primary, dependency)


def test_combined_lowering_uses_graph_region_without_fused_kernel():
    from src.compiler.hierarchical_plan import PlanClosure, PlanLine

    program = _program(OpStep(0, "mul", [0], {"right_scalar": 2}, 1))
    control = ControlProgram(
        StatementBlock(("__scheduled_region_4__",)),
        region_indices=(4,),
    )
    hierarchy = PlanClosure(
        "root",
        (10,),
        (
            PlanClosure(
                "region_4",
                (10,),
                (PlanLine.create("Store", inputs=(10,), outputs=(11,)),),
            ),
        ),
    )

    result = lower_precompile_and_control_to_ssa(
        program,
        control,
        hierarchy_plan=hierarchy,
    )

    assert "planned_region_4" in result.module.functions
    assert result.module.functions["planned_region_4"].blocks[
        "entry"
    ].instrs[0].op == "Store"
    assert not any(
        shortfall.domain == "planned-region"
        for shortfall in result.shortfalls
    )


def test_whole_object_region_signature_preserves_planner_value_shapes():
    from src.compiler.hierarchical_plan import PlanClosure, PlanLine

    control = ControlProgram(
        StatementBlock(("__scheduled_region_4__",)),
        region_indices=(4,),
    )
    hierarchy = PlanClosure(
        "root",
        (10,),
        (
            PlanClosure(
                "region_4",
                (10,),
                (PlanLine.create("transpose", inputs=(10,), outputs=(11,)),),
                value_shapes=(
                    (10, (2, 3), "float64"),
                    (11, (3, 2), "float64"),
                ),
            ),
        ),
    )

    module, shortfalls, outputs = lower_control_sections_to_ssa(
        control,
        hierarchy_plan=hierarchy,
    )

    assert shortfalls == ()
    region = module.functions["planned_control__planned_region_4"]
    assert region.args[0].shape == (2, 3)
    assert outputs[region.name][0].shape == (3, 2)


def test_whole_object_regions_preserve_distinct_views_of_one_storage_id():
    from src.compiler.hierarchical_plan import PlanClosure, PlanLine

    control = ControlProgram(
        SequenceBlock((
            StatementBlock(("__scheduled_region_3__",)),
            StatementBlock(("__scheduled_region_4__",)),
        )),
        region_indices=(3, 4),
    )
    hierarchy = PlanClosure(
        "root",
        (10,),
        (
            PlanClosure(
                "region_3",
                (10,),
                (PlanLine.create("sum", inputs=(10,), outputs=(11,)),),
                value_shapes=((10, (8, 4, 128), "float64"),),
            ),
            PlanClosure(
                "region_4",
                (10,),
                (PlanLine.create("equal", inputs=(10, 10), outputs=(12,)),),
                value_shapes=((10, (8, 4, 128, 1), "float64"),),
            ),
        ),
    )

    module, shortfalls, _outputs = lower_control_sections_to_ssa(
        control,
        hierarchy_plan=hierarchy,
    )

    assert shortfalls == ()
    assert module.functions[
        "planned_control__planned_region_3"
    ].args[0].shape == (8, 4, 128)
    assert module.functions[
        "planned_control__planned_region_4"
    ].args[0].shape == (8, 4, 128, 1)


def test_string_tokens_remain_typed_i64_without_numeric_projection():
    from src.compiler.hierarchical_plan import PlanClosure, PlanLine
    from src.compiler.string_table import string_token

    control = ControlProgram(
        StatementBlock(("__scheduled_region_0__",)),
        region_indices=(0,),
    )
    hierarchy = PlanClosure(
        "root",
        (),
        (
            PlanClosure(
                "region_0",
                (),
                (
                    PlanLine.create(
                        "Const",
                        outputs=(3,),
                        attributes={"value": "node-wasm"},
                    ),
                ),
            ),
        ),
    )

    module, shortfalls, outputs = lower_control_sections_to_ssa(
        control,
        hierarchy_plan=hierarchy,
    )
    token_instruction = module.functions[
        "planned_control__planned_region_0"
    ].blocks["entry"].instrs[0]
    emitted = emit_module(
        module,
        name="typed_string_record",
        outputs=outputs,
        extra_roots=tuple(module.functions),
    )

    assert shortfalls == ()
    assert token_instruction.op == "string_token"
    assert token_instruction.res.dtype == "int64"
    assert f"{string_token('node-wasm')}_c_int64_t" in emitted.source
    assert "transfer(" not in emitted.source


def test_control_region_call_wires_feeds_and_explicit_output_producers():
    control = ControlProgram(
        StatementBlock(("__scheduled_region_3__",)),
        region_indices=(3,),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={3: "numerical_region_3"},
        region_signatures={3: ((10, 11), (12, 13))},
    )
    instructions = function.blocks["entry"].instrs

    assert shortfalls == ()
    call = next(item for item in instructions if item.op == "Call")
    assert [value.id for value in call.args] == [10, 11]
    assert call.attributes["output_ids"] == (12, 13)
    loads = [item for item in instructions if item.op == "Load"]
    assert [item.res.id for item in loads] == [12, 13]


def test_region_calls_preserve_distinct_ordered_views_of_one_storage_identity():
    control = ControlProgram(
        SequenceBlock((
            StatementBlock(("__scheduled_region_3__",)),
            StatementBlock(("__scheduled_region_4__",)),
        )),
        region_indices=(3, 4),
    )
    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={3: "flat_consumer", 4: "matrix_consumer"},
        region_signatures={3: ((10,), ()), 4: ((10,), ())},
        region_feed_meta={
            3: (Meta((8,), "float64", "cpu"),),
            4: (Meta((2, 4), "float64", "cpu"),),
        },
        region_value_meta={10: Meta((8,), "float64", "cpu")},
    )
    calls = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
    ]

    assert shortfalls == ()
    assert [call.args[0].id for call in calls] == [10, 10]
    assert [call.args[0].shape for call in calls] == [(8,), (2, 4)]
    assert [call.attributes["feed_shapes"] for call in calls] == [
        ((8,),), ((2, 4),),
    ]


def test_region_dtype_reconciliation_does_not_erase_a_reshape_view():
    canonical = SSAValue(10, "float64", shape=(8, 4, 128, 3))
    plane_view = SSAValue(10, "float64", shape=(8, 4, 128, 1, 3))

    held = _typed_region_occurrence(
        plane_view, canonical, Meta(canonical.shape, "float64", "cpu"),
    )

    assert held.shape == (8, 4, 128, 1, 3)


def test_nested_conditionals_overlay_and_lower_each_region_exactly_once():
    def markers(*regions):
        return SequenceBlock(tuple(
            StatementBlock((f"__scheduled_region_{region}__",))
            for region in regions
        ))

    def conditional(predicate, body, orelse, regions):
        return ControlProgram(
            ConditionalBlock(
                predicate,
                markers(*body),
                markers(*orelse),
                predicate_expression=ControlExpression(
                    "value", value_id=predicate
                ),
            ),
            region_indices=regions,
        )

    flat = ControlProgram(markers(0, 1, 2, 3), region_indices=(0, 1, 2, 3))
    outer = conditional(10, (0, 1), (2, 3), (0, 1, 2, 3))
    nested_true = conditional(11, (0,), (1,), (0, 1))
    nested_else = conditional(12, (2,), (3,), (2, 3))
    control = overlay_scheduled_control(
        (0, 1, 2, 3),
        (flat, outer, nested_true, nested_else),
        known_nesting={0: (1,), 1: (2, 3)},
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={index: f"structural_region_{index}" for index in range(4)},
        region_signatures={index: ((), ()) for index in range(4)},
    )
    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
    ]

    assert shortfalls == ()
    assert sum(item.op == "CondBr" for item in instructions) == 3
    calls = [
        item.attributes.get("callee")
        for item in instructions if item.op == "Call"
    ]
    assert calls == [
        "structural_region_0",
        "structural_region_1",
        "structural_region_2",
        "structural_region_3",
    ]


def test_cross_region_live_out_survives_local_consumption():
    from src.compiler.hierarchical_plan import PlanCall, PlanClosure, PlanLine

    control = ControlProgram(
        SequenceBlock((
            StatementBlock(("__scheduled_region_0__",)),
            StatementBlock(("__scheduled_region_1__",)),
        )),
        region_indices=(0, 1),
    )
    hierarchy = PlanClosure(
        "root",
        (10,),
        (
            PlanClosure(
                "region_0",
                (10,),
                (
                    PlanLine.create("Add", inputs=(10, 10), outputs=(11,)),
                    PlanLine.create("Mul", inputs=(11, 10), outputs=(12,)),
                    PlanLine.create("Sub", inputs=(10, 10), outputs=(14,)),
                    PlanLine.create("Add", inputs=(10, 10), outputs=(15,)),
                ),
            ),
            PlanClosure(
                "region_1",
                (10, 11),
                (PlanLine.create("Sub", inputs=(11, 10), outputs=(13,)),),
            ),
            PlanCall(
                99,
                PlanClosure("callee", (100,), ()),
                argument_value_ids=(999,),
                argument_bindings=((14, 100),),
            ),
        ),
    )

    module, shortfalls, outputs = lower_control_sections_to_ssa(
        control,
        hierarchy_plan=hierarchy,
        identity_table={"result": (12,)},
        function_outputs=("result",),
    )

    region_0 = module.functions["planned_control__planned_region_0"]
    control_function = module.functions["planned_control"]
    calls = [
        instruction
        for block in control_function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
    ]
    assert shortfalls == ()
    assert [value.id for value in outputs[region_0.name]] == [11, 12, 14]
    assert calls[0].attributes["output_ids"] == (11, 12, 14)
    assert [value.id for value in calls[1].args] == [10, 11]


def test_in_place_store_chain_output_publishes_its_root_arena():
    """A returned name built by in-place slice stores is one storage.

    ``surface_velocity = point * 0.0`` followed by two slice stores names one
    arena in three versions.  Every version id aliases the root, so the
    region must publish the ROOT it produced and the required final version
    as itself (the identity every later stage keys on), and the function
    must return that final version.  Dropping every aliased id silently
    removed the authored output from the region and from the Ret (nine
    authored outputs, eight returned).
    """

    from src.compiler.hierarchical_plan import PlanClosure, PlanLine

    control = ControlProgram(
        SequenceBlock((
            StatementBlock(("__scheduled_region_0__",)),
            StatementBlock(("__scheduled_region_1__",)),
        )),
        region_indices=(0, 1),
    )
    hierarchy = PlanClosure(
        "root",
        (10, 20, 21),
        (
            PlanClosure(
                "region_0",
                (10, 20, 21),
                (
                    PlanLine.create("Mul", inputs=(10, 10), outputs=(11,)),
                    PlanLine.create(
                        "IndexedStore", inputs=(11, 20, 21), outputs=(12,)
                    ),
                    PlanLine.create(
                        "IndexedStore", inputs=(12, 20, 21), outputs=(13,)
                    ),
                ),
            ),
            PlanClosure(
                "region_1",
                (10,),
                (PlanLine.create("Add", inputs=(10, 10), outputs=(14,)),),
            ),
        ),
    )

    module, shortfalls, outputs = lower_control_sections_to_ssa(
        control,
        hierarchy_plan=hierarchy,
        identity_table={"out": (11, 12, 13), "other": (14,)},
        function_outputs=("out", "other"),
    )

    assert shortfalls == ()
    region_0 = module.functions["planned_control__planned_region_0"]
    assert [value.id for value in outputs[region_0.name]] == [11, 13]
    control_function = module.functions["planned_control"]
    ret = next(
        instruction
        for block in control_function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Ret"
    )
    assert [value.id for value in ret.args] == [13, 14]
    # Canonical aliases now point directly to the storage root, not through
    # incidental versions. Both authored store generations remain published.
    assert control_function.metadata["value_aliases"] == {12: 11, 13: 11}
def test_in_place_store_chain_on_a_parameter_publishes_nothing():
    """A store chain whose root is a CAPTURE is visible through that capture.

    ``material_state[:, :, 0] = ...`` on a parameter writes the caller's
    storage in place.  The region publishes no version of it (a copied output
    slot would turn an in/out write into a second value) and the function
    returns the parameter storage itself.
    """

    from src.compiler.hierarchical_plan import PlanClosure, PlanLine

    control = ControlProgram(
        SequenceBlock((
            StatementBlock(("__scheduled_region_0__",)),
            StatementBlock(("__scheduled_region_1__",)),
        )),
        region_indices=(0, 1),
    )
    hierarchy = PlanClosure(
        "root",
        (4, 20, 21),
        (
            PlanClosure(
                "region_0",
                (4, 20, 21),
                (
                    PlanLine.create(
                        "IndexedStore", inputs=(4, 20, 21), outputs=(12,)
                    ),
                    PlanLine.create(
                        "IndexedStore", inputs=(12, 20, 21), outputs=(13,)
                    ),
                ),
            ),
            PlanClosure(
                "region_1",
                (13,),
                (PlanLine.create("Add", inputs=(13, 13), outputs=(14,)),),
            ),
        ),
    )

    module, shortfalls, outputs = lower_control_sections_to_ssa(
        control,
        hierarchy_plan=hierarchy,
        identity_table={"state": (4, 12, 13), "other": (14,)},
        function_outputs=("state", "other"),
        function_parameters=("state",),
    )

    assert shortfalls == ()
    region_0 = module.functions["planned_control__planned_region_0"]
    assert [value.id for value in outputs[region_0.name]] == []
    assert region_0.metadata["source_region_integral"][
        "effect_value_ids"
    ] == (12, 13)
    control_function = module.functions["planned_control"]
    ret = next(
        instruction
        for block in control_function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Ret"
    )
    assert [value.id for value in ret.args] == [4, 14]
    calls = [
        instruction
        for block in control_function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
    ]
    assert [value.id for value in calls[1].args] == [4]


def test_generator_sequence_plan_call_is_scheduled_before_result_consumer():
    from src.compiler.control_source import (
        ControlProgram, ControlSequenceMutation, LoopBlock, SequenceBlock,
        StatementBlock,
    )
    from src.compiler.hierarchical_plan import PlanCall, PlanClosure, PlanLine
    from src.compiler.precompile_to_ssa import _schedule_loop_callsites

    producer = LoopBlock(
        "item", "0", "n", "1", SequenceBlock(()),
        source_loop_node_id=204,
        sequence_mutations=(ControlSequenceMutation(
            215, "append", (108,), 205, policy="duplicates",
        ),),
    )
    consumer = StatementBlock(("__scheduled_region_29__",))
    hierarchy = PlanClosure("root", (), (
        PlanCall(
            206,
            PlanClosure("vector", (0,), ()),
            argument_bindings=((215, 0),),
            result_bindings=((9, 206),),
        ),
        PlanClosure(
            "region_29", (206,),
            (PlanLine.create("Add", inputs=(206, 206), outputs=(207,)),),
        ),
    ))

    scheduled, bindings = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((consumer, producer))),
        hierarchy,
        {29: ((206,), (207,))},
        {29: ((206,), (207,))},
    )

    assert bindings[206] == ((215,), (206,))
    assert scheduled.root.blocks == (
        producer,
        StatementBlock(("__plan_callsite_206__",)),
        consumer,
    )


def test_ordinary_plan_call_is_ordered_after_argument_producer():
    from src.compiler.hierarchical_plan import PlanCall, PlanClosure, PlanLine
    from src.compiler.precompile_to_ssa import _schedule_loop_callsites

    producer = StatementBlock(("__scheduled_region_0__",))
    consumer = StatementBlock(("__scheduled_region_1__",))
    hierarchy = PlanClosure("root", (1,), (
        PlanClosure(
            "region_0", (1,),
            (PlanLine.create("Add", inputs=(1, 1), outputs=(2,)),),
        ),
        PlanCall(
            20,
            PlanClosure("child", (9,), ()),
            argument_bindings=((2, 9),),
            result_bindings=((10, 3),),
        ),
        PlanClosure(
            "region_1", (3,),
            (PlanLine.create("Mul", inputs=(3, 3), outputs=(4,)),),
        ),
    ))

    scheduled, bindings = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((consumer, producer))),
        hierarchy,
        {0: ((1,), (2,)), 1: ((3,), (4,))},
        {0: ((1,), (2,)), 1: ((3,), (4,))},
    )

    assert bindings[20] == ((2,), (3,))
    assert scheduled.root.blocks == (
        producer,
        StatementBlock(("__plan_callsite_20__",)),
        consumer,
    )


def test_plan_call_preserves_hierarchy_order_across_mutable_storage_alias():
    """Resident post-write aliases need not share the store result value id."""

    from src.compiler.hierarchical_plan import PlanCall, PlanClosure, PlanLine
    from src.compiler.precompile_to_ssa import _schedule_loop_callsites

    store = StatementBlock(("__scheduled_region_0__",))
    metrics = StatementBlock(("__scheduled_region_2__",))
    hierarchy = PlanClosure("root", (1,), (
        PlanClosure(
            "region_0", (1,),
            (PlanLine.create("IndexedStore", inputs=(1,), outputs=(11,)),),
        ),
        PlanCall(
            31,
            PlanClosure("step", (100,), ()),
            # 18 is the post-write resident-storage view.  Its identity is
            # intentionally distinct from the store effect/result id 11.
            argument_bindings=((18, 100),),
            result_bindings=((101, 32),),
        ),
        PlanClosure(
            "region_2", (11, 32),
            (PlanLine.create("Sub", inputs=(32, 11), outputs=(40,)),),
        ),
    ))

    scheduled, bindings = _schedule_loop_callsites(
        # The control overlay's stale region discovery order is consumer,
        # producer; hierarchy composition is the execution authority.
        ControlProgram(SequenceBlock((metrics, store))),
        hierarchy,
        {0: ((1,), (11,)), 2: ((11, 32), (40,))},
        {0: ((1,), (11,)), 2: ((11, 32), (40,))},
    )

    assert bindings[31] == ((18,), (32,))
    assert scheduled.root.blocks == (
        store,
        StatementBlock(("__plan_callsite_31__",)),
        metrics,
    )


def test_mapping_update_lowers_to_existing_table_store_identity():
    control = ControlProgram(LoopBlock(
        "item", "0", "1", "1", SequenceBlock(()),
        sequence_mutations=(ControlSequenceMutation(
            20,
            "update",
            (21, 22),
            23,
            policy="unique",
            argument_kind="mapping_items",
        ),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="mapping_update",
        first_value_id=1000,
        sequence_declarations=((20, "unique", 2, True),),
        sequence_column_dtypes={20: ("int64", "float64")},
    )
    calls = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if str(instruction.op).casefold() == "call"
    ]

    assert shortfalls == ()
    assert any(
        instruction.attributes.get("ssa_sequence_operation") == "table_store"
        for instruction in calls
    )


def test_table_store_status_full_raises_capacity_error_at_runtime():
    control = ControlProgram(LoopBlock(
        "item", "0", "1", "1", SequenceBlock(()),
        sequence_mutations=(ControlSequenceMutation(
            20,
            "update",
            (21, 22),
            23,
            policy="unique",
            argument_kind="mapping_items",
        ),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="mapping_update_full",
        first_value_id=1000,
        sequence_declarations=((20, "unique", 2, True),),
        sequence_column_dtypes={20: ("int64", "float64")},
    )
    checks = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "ssa_table_store_status"
    ]

    assert shortfalls == ()
    assert any(
        str(instruction.op).casefold() == "eq" for instruction in checks
    )
    assert any(
        str(instruction.op).casefold() == "call"
        and instruction.attributes.get("callee") == "turing_validation_error"
        and instruction.attributes.get("error_code") == 75
        for instruction in checks
    )


def test_table_store_operands_refine_provisional_row_dtypes():
    control = ControlProgram(LoopBlock(
        "item", "0", "1", "1", SequenceBlock(()),
        sequence_mutations=(ControlSequenceMutation(
            20,
            "update",
            (21, 22),
            23,
            policy="unique",
            argument_kind="mapping_items",
        ),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="mapping_update_refined",
        first_value_id=1000,
        region_value_meta={
            21: Meta((), "int64", "cpu"),
            22: Meta((), "opaque_ref", "cpu"),
        },
        sequence_declarations=((20, "unique", 2, True),),
        sequence_column_dtypes={20: ("unknown", "unknown")},
    )

    assert shortfalls == ()
    assert function.metadata["sequence_table"].by_id(
        20
    ).column_dtypes == ("int64", "opaque_ref")


def test_mapping_setdefault_returns_initialized_child_table_handle():
    control = ControlProgram(LoopBlock(
        "item", "0", "1", "1", SequenceBlock(()),
        sequence_mutations=(ControlSequenceMutation(
            20,
            "setdefault",
            (21, 22),
            23,
            policy="unique",
            argument_kind="mapping_setdefault",
        ),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="mapping_setdefault",
        first_value_id=1000,
        sequence_declarations=((20, "unique", 2, True),),
        sequence_column_dtypes={20: ("int64", "int64")},
        resolved_sequence_schemas={20: ResolvedSequenceSchema(
            column_count=2,
            policy="unique",
            writable=True,
            retains_deleted_rows=True,
            nested_table=True,
            nested_value_dtype="int64",
        )},
    )
    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
    ]

    assert shortfalls == ()
    assert any(
        instruction.attributes.get("ssa_sequence_operation")
        == "setdefault_lookup"
        for instruction in instructions
    )
    assert any(
        instruction.attributes.get("ssa_sequence_operation") == "table_store"
        for instruction in instructions
    )
    assert any(
        instruction.res is not None
        and instruction.res.id == 23
        and str(instruction.op).casefold() == "phi"
        for instruction in instructions
    )


def test_mapping_setdefault_returns_existing_or_inserted_scalar_value():
    control = ControlProgram(LoopBlock(
        "item", "0", "1", "1", SequenceBlock(()),
        sequence_mutations=(ControlSequenceMutation(
            20,
            "setdefault",
            (21, 22),
            23,
            policy="unique",
            argument_kind="mapping_setdefault",
        ),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="mapping_scalar_setdefault",
        first_value_id=1000,
        sequence_declarations=((20, "unique", 2, True),),
        sequence_column_dtypes={20: ("int64", "float64")},
        resolved_sequence_schemas={20: ResolvedSequenceSchema(
            column_count=2,
            policy="unique",
            writable=True,
            retains_deleted_rows=False,
            nested_table=False,
        )},
    )
    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
    ]

    assert shortfalls == ()
    assert any(
        instruction.attributes.get("ssa_sequence_operation")
        == "setdefault_lookup"
        for instruction in instructions
    )
    assert any(
        instruction.attributes.get("ssa_sequence_operation") == "table_store"
        for instruction in instructions
    )
    result = next(
        instruction
        for instruction in instructions
        if instruction.res is not None and instruction.res.id == 23
    )
    assert str(result.op).casefold() == "phi"
    assert result.attributes["binding"] == "ssa_mapping_setdefault_result"


def test_mapping_pop_none_lowers_to_typed_optional_lookup_then_delete():
    control = ControlProgram(LoopBlock(
        "item", "0", "1", "1", SequenceBlock(()),
        sequence_mutations=(ControlSequenceMutation(
            20,
            "pop",
            (21, 22),
            23,
            policy="unique",
            argument_kind="mapping_pop_default_none",
        ),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="mapping_pop_none",
        first_value_id=1000,
        sequence_declarations=((20, "unique", 2, True),),
        sequence_column_dtypes={20: ("int64", "int64")},
        resolved_sequence_schemas={20: ResolvedSequenceSchema(
            column_count=2,
            policy="unique",
            writable=True,
            retains_deleted_rows=True,
            nested_table=False,
        )},
    )
    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
    ]
    calls = [
        instruction for instruction in instructions
        if str(instruction.op).casefold() == "call"
    ]
    defaults = [
        instruction for instruction in instructions
        if str(instruction.op).casefold() == "const"
        and instruction.attributes.get("value") == -1
    ]

    assert shortfalls == ()
    assert len(defaults) == 1
    assert defaults[0].res.dtype == "int64"
    assert any(
        instruction.attributes.get("ssa_sequence_operation") == "lookup"
        for instruction in calls
    )
    assert any(
        instruction.attributes.get("ssa_sequence_operation") == "table_delete"
        for instruction in calls
    )


def test_zero_argument_sequence_pop_loads_last_value_and_commits_length():
    control = ControlProgram(LoopBlock(
        "item", "0", "1", "1", SequenceBlock(()),
        sequence_mutations=(ControlSequenceMutation(
            20,
            "pop",
            (),
            23,
            policy="duplicates",
        ),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="sequence_pop",
        first_value_id=1000,
        sequence_declarations=((20, "duplicates", 1, True),),
        sequence_column_dtypes={20: ("int64",)},
    )
    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
    ]
    pop_instructions = [
        instruction for instruction in instructions
        if instruction.attributes.get("binding") == "ssa_sequence_pop"
    ]

    assert shortfalls == ()
    assert any(
        str(instruction.op).casefold() == "sub"
        for instruction in pop_instructions
    )
    assert any(
        str(instruction.op).casefold() == "load"
        and instruction.res is not None
        and int(instruction.res.id) == 23
        for instruction in pop_instructions
    )
    assert any(
        str(instruction.op).casefold() == "store"
        for instruction in pop_instructions
    )


def test_sequence_remove_scans_shifts_rows_and_commits_length():
    control = ControlProgram(LoopBlock(
        "item", "0", "1", "1", SequenceBlock(()),
        sequence_mutations=(ControlSequenceMutation(
            20,
            "remove",
            (21,),
            23,
            policy="duplicates",
        ),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="sequence_remove",
        first_value_id=1000,
        sequence_declarations=((20, "duplicates", 1, True),),
        sequence_column_dtypes={20: ("int64",)},
    )
    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "ssa_sequence_remove"
    ]
    operations = {str(instruction.op).casefold() for instruction in instructions}

    assert shortfalls == ()
    assert {"eq", "load", "store", "sub"} <= operations
    assert any(
        str(instruction.op).casefold() == "call"
        and instruction.attributes.get("callee") == "turing_validation_error"
        for instruction in instructions
    )


def test_zero_argument_sequence_clear_commits_zero_length():
    control = ControlProgram(LoopBlock(
        "item", "0", "1", "1", SequenceBlock(()),
        sequence_mutations=(ControlSequenceMutation(
            20,
            "clear",
            (),
            23,
            policy="duplicates",
        ),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="sequence_clear",
        first_value_id=1000,
        sequence_declarations=((20, "duplicates", 1, True),),
        sequence_column_dtypes={20: ("int64",)},
    )
    clear_instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "ssa_sequence_clear"
    ]

    assert shortfalls == ()
    assert len(clear_instructions) == 1
    assert str(clear_instructions[0].op).casefold() == "store"


def test_structural_dependency_chain_delays_early_sequence_mutation():
    from src.compiler.control_source import (
        ControlProgram, ControlSequenceMutation, LoopBlock, SequenceBlock,
        SequenceMutationBlock, StatementBlock,
    )
    from src.compiler.hierarchical_plan import PlanCall, PlanClosure, PlanLine
    from src.compiler.precompile_to_ssa import _schedule_loop_callsites

    producer = LoopBlock(
        "item", "0", "n", "1", SequenceBlock(()),
        source_loop_node_id=204,
        sequence_mutations=(ControlSequenceMutation(
            215, "append", (108,), 205, policy="duplicates",
        ),),
    )
    final_mutation = SequenceMutationBlock(ControlSequenceMutation(
        188, "append", (208,), 209, policy="duplicates",
    ))
    region_29 = StatementBlock(("__scheduled_region_29__",))
    region_30 = StatementBlock(("__scheduled_region_30__",))
    hierarchy = PlanClosure("root", (), (
        PlanCall(
            206,
            PlanClosure("vector", (0,), ()),
            argument_bindings=((215, 0),),
            result_bindings=((9, 206),),
        ),
        PlanClosure(
            "region_29", (206,),
            (PlanLine.create("Add", inputs=(206, 206), outputs=(207,)),),
        ),
        PlanClosure(
            "region_30", (207,),
            (PlanLine.create("Add", inputs=(207, 207), outputs=(208,)),),
        ),
    ))

    scheduled, _bindings = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((
            final_mutation, region_29, region_30, producer,
        ))),
        hierarchy,
        {},
        {
            29: ((206,), (207,)),
            30: ((207,), (208,)),
        },
    )

    assert scheduled.root.blocks == (
        producer,
        StatementBlock(("__plan_callsite_206__",)),
        region_29,
        region_30,
        final_mutation,
    )


@pytest.mark.parametrize("action", ("return", "continue", "break"))
def test_nested_terminal_guard_separates_flat_effect_ranks(action):
    from src.compiler.hierarchical_plan import PlanCall, PlanClosure
    from src.compiler.precompile_to_ssa import _schedule_loop_callsites

    early = StatementBlock(("__scheduled_region_0__",))
    guard = ConditionalBlock(
        9, SequenceBlock((LoopControlBlock(action=action, return_value_ids=(10,)),)),
        source_node_id=30,
    )
    call = StatementBlock(("__plan_callsite_2__",))
    late = StatementBlock(("__scheduled_region_1__",))
    exit_edge = LoopControlBlock(action="return", return_value_ids=(21,))
    # The flat hierarchy omits the guarded terminal. Its inverted rank is
    # not permission to pull the late call's dependency cone across that edge.
    hierarchy = PlanClosure("root", (), (
        PlanClosure("region_1", (), ()),
        PlanClosure("region_0", (), ()),
        PlanCall(2, PlanClosure("tick", (), ()), result_bindings=((0, 20),)),
    ))
    scheduled, _ = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((early, guard, call, late, exit_edge))),
        hierarchy, {0: ((), (9, 10)), 1: ((20,), (21,))},
    )
    assert scheduled.root.blocks == (early, guard, call, late, exit_edge)


def test_loop_dependency_surface_moves_invariant_producer_before_loop():
    from src.compiler.hierarchical_plan import PlanClosure
    from src.compiler.precompile_to_ssa import _schedule_loop_callsites

    consumer = StatementBlock(("__scheduled_region_1__",))
    loop = LoopBlock("column", "0", "width", "1", SequenceBlock((consumer,)))
    producer = StatementBlock(("__scheduled_region_0__",))

    scheduled, _bindings = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((loop, producer))),
        PlanClosure("root", (), ()),
        {
            0: ((2, 9), (13, 16)),
            1: ((13, 16, 34), (35,)),
        },
    )

    assert scheduled.root.blocks == (producer, loop)


def test_keyed_read_is_installed_only_under_its_exact_source_loop():
    loop = LoopBlock(
        "iteration_432",
        "0",
        "4",
        "1",
        StatementBlock(("__scheduled_region_0__",)),
        source_loop_node_id=432,
    )
    control = ControlProgram(loop, region_indices=(0,))

    rewritten, installed, refusals = _install_loop_owned_table_queries(
        control,
        ((348, 26, 322),),
        {26: 432},
    )

    assert installed == (348,)
    assert refusals == ()
    assert isinstance(rewritten.root, LoopBlock)
    assert isinstance(rewritten.root.body, SequenceBlock)
    query, original = rewritten.root.body.blocks
    assert query == SequenceQueryBlock(
        result_value_id=348,
        sequence_value_id=322,
        operation="lookup",
        source_call_node_id=348,
        producer_loop_node_id=432,
        key_value_ids=(26,),
    )
    assert original is loop.body


def test_while_dependency_surface_moves_invariant_producer_before_loop():
    from src.compiler.hierarchical_plan import PlanClosure
    from src.compiler.precompile_to_ssa import _schedule_loop_callsites

    consumer = StatementBlock(("__scheduled_region_1__",))
    loop = WhileBlock(
        predicate_value_id=10,
        condition=SequenceBlock(()),
        body=consumer,
    )
    producer = StatementBlock(("__scheduled_region_0__",))

    scheduled, _bindings = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((loop, producer))),
        PlanClosure("root", (), ()),
        {
            0: ((2,), (13,)),
            1: ((13,), (14,)),
        },
    )

    assert scheduled.root.blocks == (producer, loop)


def test_joined_generator_singleton_appends_scalar_without_temporary_sequence():
    from src.compiler.control_source import (
        ControlProgram, ControlSequenceMutation, LoopBlock, SequenceBlock,
    )
    from src.compiler.precompile_to_ssa import lower_control_program_to_ssa

    control = ControlProgram(LoopBlock(
        "item", "0", "1", "1", SequenceBlock(()),
        sequence_mutations=(ControlSequenceMutation(
            215, "append", (108,), 205, policy="duplicates",
        ),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="joined_singleton",
        first_value_id=1000,
        sequence_declarations=((215, "duplicates", 1, True),),
        joined_sequence_ids=(215,),
        joined_singleton_values={108: 102},
    )

    calls = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if str(instruction.op).casefold() == "call"
    ]
    singleton = next(
        instruction for instruction in calls
        if instruction.attributes.get("ssa_sequence_operation")
        == "append_joined_singleton"
    )
    assert shortfalls == ()
    assert singleton.attributes["joined_source_sequence_id"] == 108
    assert singleton.attributes["joined_source_value_id"] == 102
    assert 108 not in function.metadata["sequence_table"].sequences


def test_region_outputs_consume_exact_dispatch_boundary():
    from src.compiler.hierarchical_plan import PlanClosure, PlanLine

    control = ControlProgram(
        StatementBlock(("__scheduled_region_0__",)),
        region_indices=(0,),
    )
    hierarchy = PlanClosure(
        "root",
        (10,),
        (PlanClosure(
            "region_0",
            (10,),
            (
                PlanLine.create("Add", inputs=(10, 10), outputs=(11,)),
                PlanLine.create("Mul", inputs=(11, 10), outputs=(12,)),
            ),
        ),),
    )

    module, shortfalls, outputs = lower_control_sections_to_ssa(
        control,
        hierarchy_plan=hierarchy,
        region_output_value_ids={0: (11,)},
    )

    assert shortfalls == ()
    region = module.functions["planned_control__planned_region_0"]
    assert [value.id for value in outputs[region.name]] == [11]

def test_control_ssa_returns_declared_region_output_for_shell_binding():
    control = ControlProgram(
        StatementBlock(("__scheduled_region_3__",)),
        region_indices=(3,),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={3: "numerical_region_3"},
        region_signatures={3: ((), (12,))},
        output_value_ids=(12,),
    )

    assert shortfalls == ()
    returned = function.blocks["entry"].instrs[-1]
    assert returned.op == "Ret"
    assert [value.id for value in returned.args] == [12]


def test_control_ssa_resolves_named_output_from_retained_id_history():
    control = ControlProgram(
        StatementBlock(("__scheduled_region_3__",)),
        region_indices=(3,),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={3: "numerical_region_3"},
        region_signatures={3: ((), (7,))},
        named_output_histories={"count": (4, 7, 8)},
        value_name_histories={"x": (0,), "count": (4, 7, 8)},
        parameter_names=("x",),
    )

    assert shortfalls == ()
    assert function.metadata["named_outputs"] == (("count", 7),)
    assert function.metadata["value_names"] == (("count", 7),)
    assert function.metadata["parameter_names"] == ()
    assert function.metadata["control_ir"] is True
    assert [value.id for value in function.blocks["entry"].instrs[-1].args] == [7]


def test_optional_physical_slot_keeps_following_named_output_alignment():
    program = ControlProgram(SequenceBlock(()))
    builder = _ControlSSABuilder(
        program,
        function_name="optional_then_named",
        first_value_id=100,
        region_callees=None,
        region_signatures=None,
        named_output_histories={
            "optional": (10,),
            "following": (20,),
        },
        value_name_histories={
            "optional": (10,),
            "following": (20,),
        },
    )
    payload = builder.external_value(10, dtype="int64")
    following = builder.external_value(20, dtype="int64")
    presence = builder.external_value(30, dtype="bool")
    builder.optional_glyph_presence_by_value[int(payload.id)] = presence
    builder.lower(program.root)

    function, shortfalls = builder.finish()

    assert shortfalls == ()
    returned = function.blocks["entry"].instrs[-1]
    assert [int(value.id) for value in returned.args] == [10, 30, 20]
    assert function.metadata["named_outputs"] == (
        ("optional", 10), ("following", 20),
    )
    assert function.metadata["aggregate_return_layouts"] == (
        (10, (10, 30)),
    )


def test_exact_none_edge_expands_to_open_tail_physical_return_width():
    """An early absent arm covers every lane of a physical tail result."""

    program = ControlProgram(SequenceBlock(()))
    builder = _ControlSSABuilder(
        program,
        function_name="optional_physical_tail",
        first_value_id=100,
        region_callees=None,
        region_signatures=None,
        constant_value_ids=(10,),
        none_value_ids=(10,),
        output_value_ids=(20, 21),
    )
    absence = builder.external_value(10, dtype="None")
    first = builder.external_value(20, dtype="int64")
    second = builder.external_value(21, dtype="float64")
    entry = builder.current
    early = builder.new_block("if_true")
    builder.current = early
    builder.branch(builder.function_exit_block())
    builder.function_return_edges.append((early, (absence,)))
    builder.current = entry

    function, shortfalls = builder.finish()

    assert shortfalls == ()
    return_phis = [
        instruction
        for instruction in function.blocks["function_exit"].instrs
        if instruction.attributes.get("binding") == "return_merge"
    ]
    assert len(return_phis) == 2
    assert tuple(value.id for value in return_phis[0].args) == (10, first.id)
    assert tuple(value.id for value in return_phis[1].args) == (10, second.id)


def test_sequence_row_load_resolves_an_earlier_provisional_argument():
    program = ControlProgram(SequenceBlock(()))
    builder = _ControlSSABuilder(
        program,
        function_name="late_row_load",
        first_value_id=100,
        region_callees=None,
        region_signatures=None,
        sequence_declarations=((1, "duplicates", 1, False),),
        sequence_column_dtypes={1: ("int64",)},
    )
    provisional = builder.external_value(14)

    builder._emit_sequence_row_load(14, 1, 7, 0, 0, 14)

    assert provisional not in builder.arguments
    load = next(
        instruction
        for instruction in builder.current.instrs
        if instruction.attributes.get("binding") == "ssa_sequence_row_load"
        and instruction.op == "Load"
    )
    assert load.res is provisional
    assert load.res.dtype == "int64"


def test_scheduled_row_type_tag_is_defined_at_its_earlier_predicate():
    scope = ("late_projected_type_tag",)
    target_id = 14
    value_cell = _seed_value(scope, target_id, dtype="opaque_ref")
    physical = tuple(
        ValueTypeABIAlternative(
            identity,
            "reference",
            "opaque_ref",
            (),
            0,
            (),
            (value_cell,),
        )
        for identity in ("builtins.bool", "builtins.int")
    )
    type_fact = ValueTypeABIFact(
        tuple(arm.identity for arm in physical),
        (("builtins.bool", 0), ("builtins.int", 1)),
        physical,
    )
    current_identity_book().post(
        VALUE_TYPE_ABI,
        (scope, target_id),
        type_fact,
        stage=INGESTION,
        provenance=Derived((value_cell,)),
        mode=Mode.CONCORD,
    )
    program = ControlProgram(SequenceBlock(()))
    builder = _ControlSSABuilder(
        program,
        function_name="late_projected_type_tag",
        first_value_id=100,
        region_callees=None,
        region_signatures=None,
        lexical_read_scope=scope,
        sequence_declarations=((1, "duplicates", 1, False),),
        sequence_column_dtypes={1: ("opaque_ref",)},
        table_region_operations={
            2: (("row_load", (target_id, 1, 7, 1, 0, target_id)),),
        },
        native_value_type_abi={target_id: type_fact},
    )

    predicate = builder._native_value_type_predicate(
        target_id, ("builtins.int",), subtype=True,
    )
    predicate_block = builder.current
    late_row_load = builder.new_block("if_merge")
    builder.current = late_row_load
    builder._emit_sequence_row_load(target_id, 1, 7, 1, 0, target_id)

    tag_index, tag_load = next(
        (index, instruction)
        for index, instruction in enumerate(predicate_block.instrs)
        if instruction.attributes.get("binding")
        == "projected_native_type_tag"
    )
    predicate_index = next(
        index
        for index, instruction in enumerate(predicate_block.instrs)
        if instruction.res is predicate
    )
    assert tag_index < predicate_index
    assert all(
        tag_load.res not in instruction.args
        for instruction in late_row_load.instrs
    )
    assert not any(
        instruction.attributes.get("binding")
        == "projected_native_type_tag"
        for instruction in late_row_load.instrs
    )
    assert all(
        int(argument.id) != target_id for argument in builder.arguments
    )


def test_projected_union_requires_its_producer_sequence_payload_column():
    scope = ("missing_projected_union_payload",)
    target_id = 14
    value_cell = _seed_value(scope, target_id, dtype="opaque_ref")
    physical = tuple(
        ValueTypeABIAlternative(
            identity, "reference", "opaque_ref", (), 0, (), (value_cell,),
        )
        for identity in ("builtins.bool", "builtins.int")
    )
    fact = ValueTypeABIFact(
        tuple(arm.identity for arm in physical),
        (("builtins.bool", 0), ("builtins.int", 1)), physical,
    )
    current_identity_book().post(
        VALUE_TYPE_ABI, (scope, target_id), fact,
        stage=INGESTION, provenance=Derived((value_cell,)),
        mode=Mode.CONCORD,
    )
    builder = _ControlSSABuilder(
        ControlProgram(SequenceBlock(())),
        function_name="missing_projected_union_payload",
        first_value_id=100,
        region_callees=None,
        region_signatures=None,
        lexical_read_scope=scope,
        native_value_type_abi={target_id: fact},
    )

    assert builder._native_type_tag_sequence_column(20, 1, target_id) is None
    assert len(builder.shortfalls) == 1
    assert builder.shortfalls[0].domain == "ssa-sequence"
    assert builder.shortfalls[0].name == "missing-union-payload-column"
    assert "iterable 20" in builder.shortfalls[0].reason
    assert (20, 1) not in builder.variant_type_tag_columns


def test_stream_publication_uses_retained_aggregate_members_not_tuple_formal():
    control = ControlProgram(StreamPublishBlock(
        stream_id=0,
        value_id=23,
        payload_value_ids=(18, 3, 2, 22),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_value_meta={
            18: Meta((), "int64"),
            3: Meta((), "opaque_ref"),
            2: Meta((), "opaque_ref"),
            22: Meta((), "int64"),
        },
    )

    assert shortfalls == ()
    publication = next(
        instruction
        for instruction in function.blocks["entry"].instrs
        if instruction.attributes.get("callee") == "turing_stream_publish"
    )
    assert tuple(value.id for value in publication.args) == (18, 3, 2, 22)
    assert publication.attributes["source_payload_value_id"] == 23
    assert 23 not in {value.id for value in function.args}


def test_control_ssa_names_authored_parameter_used_by_structured_predicate():
    control = ControlProgram(ConditionalBlock(
        0,
        SequenceBlock(()),
        SequenceBlock(()),
        predicate_expression=ControlExpression("value", value_id=0),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=10,
        value_name_histories={"flag": (0,)},
        parameter_names=("flag",),
    )

    assert shortfalls == ()
    assert function.metadata["parameter_names"] == (("flag", 0),)


def test_loop_collection_binding_is_indexed_store_after_region_publication():
    control = ControlProgram(
        LoopBlock(
            "iteration",
            "0",
            "count",
            "1",
            StatementBlock(("__scheduled_region_4__",)),
        ),
        region_indices=(4,),
        uniforms=(ControlUniform("count", 40, "int"),),
        collection_bindings=((12, 20, "iteration", 0),),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={4: "numerical_region_4"},
        region_signatures={4: ((), (12,))},
    )
    body = function.blocks["loop_body"].instrs

    assert shortfalls == ()
    call_index = next(
        index for index, item in enumerate(body) if item.op == "Call"
    )
    store_index = next(
        index for index, item in enumerate(body) if item.op == "Store"
    )
    assert call_index < store_index
    assert body[store_index].args[0].id == 12
    assert body[store_index].attributes["binding"] == (
        "collection_publication"
    )


def test_projected_enumerate_binding_lowers_extent_counter_and_element():
    control = ControlProgram(
        LoopBlock(
            "iteration_9",
            "0",
            "__iterable_extent_40__",
            "1",
            StatementBlock(("__scheduled_region_4__",)),
        ),
        region_indices=(4,),
        projected_iterable_bindings=(
            (40, 41, "iteration_9", "induction"),
            (40, 42, "iteration_9", None),
        ),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={4: "numerical_region_4"},
        region_signatures={4: ((41, 42), ())},
        region_value_meta={
            40: Meta((4,), "float64", "cpu"),
            41: Meta((), "int32", "cpu"),
            42: Meta((), "float64", "cpu"),
        },
    )

    assert shortfalls == ()
    assert any(
        instruction.attributes.get("tensor_operation") == "extent"
        for instruction in function.blocks["entry"].instrs
    )
    body = function.blocks["loop_body"].instrs
    assert any(
        instruction.attributes.get("binding") == "projected_iterable"
        and instruction.op == "Load"
        for instruction in body
    )


def test_projected_selected_child_sequence_loads_declared_value_column():
    control = ControlProgram(
        SequenceBlock((
            SequenceQueryBlock(
                result_value_id=11,
                sequence_value_id=5,
                operation="lookup",
                key_value_ids=(2,),
            ),
            LoopBlock(
                "iteration_9",
                "(__iterable_extent_11__ - 1)",
                "-1",
                "-1",
                StatementBlock(("__scheduled_region_4__",)),
            ),
        )),
        region_indices=(4,),
        projected_iterable_bindings=((11, 42, "iteration_9", None),),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={4: "numerical_region_4"},
        region_signatures={4: ((42,), ())},
        region_value_meta={
            2: Meta((), "int64", "cpu"),
            42: Meta((), "int64", "cpu"),
        },
        sequence_declarations=((5, "unique", 2, True),),
        sequence_column_dtypes={5: ("int64", "int64")},
        nested_sequence_ids=(5,),
        table_lookups=((11, 2, 5),),
    )

    assert shortfalls == ()
    descriptor = function.metadata["sequence_table"].by_id(5)
    assert descriptor is not None
    pool = descriptor.child_table_pool
    assert pool is not None
    value_column, = tuple(
        column
        for column in range(len(pool.column_value_ids))
        if column not in pool.key_columns
    )
    assert pool.column_dtypes[value_column] == "int64"
    element_address = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "GetElementPtr"
        and instruction.attributes.get("binding") == "child_table_element"
    )
    assert element_address.args[0].id == pool.column_value_ids[value_column]
    assert element_address.attributes["child_table_column"] == value_column
    assert not any(
        instruction.attributes.get("binding") == "projected_iterable"
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_final_child_pool_dtype_comes_from_exact_element_load():
    control = ControlProgram(
        SequenceBlock((
            SequenceQueryBlock(
                result_value_id=11,
                sequence_value_id=5,
                operation="lookup",
                key_value_ids=(2,),
            ),
            LoopBlock(
                "iteration_9", "0", "__iterable_extent_11__", "1",
                StatementBlock(("__scheduled_region_4__",)),
            ),
        )),
        region_indices=(4,),
        projected_iterable_bindings=((11, 42, "iteration_9", None),),
    )
    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={4: "numerical_region_4"},
        region_signatures={4: ((42,), ())},
        region_value_meta={
            2: Meta((), "int64", "cpu"),
            42: Meta((), "int64", "cpu"),
        },
        sequence_declarations=((5, "unique", 2, True),),
        sequence_column_dtypes={5: ("int64", "int64")},
        nested_sequence_ids=(5,),
        table_lookups=((11, 2, 5),),
    )
    assert shortfalls == ()
    table = function.metadata["sequence_table"]
    descriptor = table.by_id(5)
    pool = descriptor.child_table_pool
    value_column, = tuple(
        column for column in range(len(pool.column_value_ids))
        if column not in pool.key_columns
    )
    arena_id = pool.column_value_ids[value_column]
    unknown_dtypes = list(pool.column_dtypes)
    unknown_dtypes[value_column] = "unknown"
    table.sequences[5] = replace(
        descriptor,
        child_table_pool=replace(
            pool, column_dtypes=tuple(unknown_dtypes),
        ),
    )
    arena = next(value for value in function.args if value.id == arena_id)
    arena.dtype = "unknown"
    pointer_view = SSAValue(arena_id, dtype="ptr")
    address_consumer = Function(
        "address_consumer", [pointer_view],
        {"entry": BasicBlock("entry", [Instr("Ret", [], None)])},
    )
    numeric_view = SSAValue(arena_id, dtype="float64")
    numeric_consumer = Function(
        "numeric_consumer", [numeric_view],
        {"entry": BasicBlock("entry", [Instr("Ret", [], None)])},
    )
    child_block, child_load = next(
        (block, instruction)
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Load"
        and instruction.attributes.get("binding") == "child_table_element"
    )
    authored_integer = SSAValue(999_991, dtype="int")
    function.args.append(authored_integer)
    child_block.instrs.insert(
        child_block.instrs.index(child_load),
        Instr(
            "Store", [authored_integer, child_load.args[0]], None,
            attributes={"binding": "child_table_element"},
        ),
    )

    _settle_child_pool_operation_dtypes(
        {
            function.name: function,
            address_consumer.name: address_consumer,
            numeric_consumer.name: numeric_consumer,
        },
        {function.name: table},
    )

    assert arena.dtype == "int64"
    assert pointer_view.dtype == "ptr"
    assert numeric_view.dtype == "float64"
    assert authored_integer.dtype == "int64"
    assert table.by_id(5).child_table_pool.column_dtypes[
        value_column
    ] == "int64"


def test_nested_iterable_row_is_handle_stride_and_child_address():
    control = ControlProgram(
        LoopBlock(
            "iteration_9",
            "0",
            "__iterable_extent_40__",
            "1",
            StatementBlock(("__scheduled_region_4__",)),
        ),
        region_indices=(4,),
        iterable_bindings=((40, 42, "iteration_9"),),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={4: "numerical_region_4"},
        region_signatures={4: ((42,), ())},
        region_value_meta={
            40: Meta((4,), "int", "cpu"),
            42: Meta((3,), "int", "cpu"),
        },
        nested_row_target_ids=(42,),
    )

    assert shortfalls == ()
    bindings = [
        instruction.attributes.get("binding")
        for block in function.blocks.values()
        for instruction in block.instrs
    ]
    assert bindings.count("nested_row_handle") == 2
    assert "nested_row_offset" in bindings
    assert "nested_row_base" in bindings
    child_table = function.metadata["nested_child_tables"]
    assert len(child_table) == 1
    assert child_table[0][:3] == ("iterable", 40, -1)
    assert len(child_table[0]) == 7
    assert set(child_table[0][3:]) <= {value.id for value in function.args}
    call = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
        and instruction.attributes.get("callee") == "numerical_region_4"
    )
    row_address = next(
        instruction.res
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "nested_row_base"
    )
    # Call operands are derived typed/accounted views of the same identity.
    assert [(v.id, v.dtype, v.shape) for v in call.args] == [(row_address.id, row_address.dtype, row_address.shape)]
    assert row_address.accounting["ssa_call_rank"] == 1
    assert call.args[0].accounting["ssa_call_rank"] == 1
    assert call.args[0].accounting['ssa_storage_alias'] == row_address.id


def test_nested_iterable_row_length_uses_selected_child_length():
    control = ControlProgram(
        LoopBlock(
            "iteration_9",
            "0",
            "__iterable_extent_40__",
            "1",
            SequenceQueryBlock(
                result_value_id=43,
                sequence_value_id=42,
                operation="length",
                source_call_node_id=43,
                extraction_identity="builtins.len",
            ),
        ),
        iterable_bindings=((40, 42, "iteration_9"),),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={},
        region_signatures={},
        region_value_meta={
            40: Meta((4,), "int", "cpu"),
            42: Meta((3,), "int", "cpu"),
            43: Meta((), "int64", "cpu"),
        },
        nested_row_target_ids=(42,),
    )

    assert shortfalls == ()
    body = function.blocks["loop_body"].instrs
    length_address = next(
        instruction
        for instruction in body
        if instruction.op == "GetElementPtr"
        and instruction.attributes.get("binding") == "nested_row_length"
    )
    length_load = next(
        instruction
        for instruction in body
        if instruction.op == "Load"
        and instruction.attributes.get("binding") == "nested_row_length"
    )
    row_handle = next(
        instruction.res
        for instruction in body
        if instruction.op == "Load"
        and instruction.attributes.get("binding") == "nested_row_handle"
    )
    assert length_address.args[1].id == row_handle.id
    assert length_load.args[0].id == length_address.res.id
    assert any(
        instruction.op == "Cast"
        and instruction.res is not None
        and instruction.res.id == 43
        for instruction in body
    )


def test_explicit_iterable_binding_precedes_duplicate_closure_fallback():
    control = ControlProgram(
        LoopBlock(
            "iteration_9",
            "0",
            "__iterable_extent_40__",
            "1",
            StatementBlock(("__scheduled_region_4__",)),
        ),
        region_indices=(4,),
        iterable_bindings=((40, 42, "iteration_9"),),
        closure_iterable_bindings=((40, 42, "iteration_9", (41,)),),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={4: "numerical_region_4"},
        region_signatures={4: ((42,), ())},
        region_value_meta={
            40: Meta((4,), "float64", "cpu"),
            41: Meta((), "float64", "cpu"),
            42: Meta((), "float64", "cpu"),
        },
    )

    assert shortfalls == ()
    producers = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.res is not None and instruction.res.id == 42
    ]
    assert len(producers) == 1
    assert producers[0].attributes["binding"] == "iterable"
    assert not any(
        instruction.attributes.get("binding") == "closure_iterable"
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_empty_iterable_storage_inherits_exact_loop_target_dtype():
    control = ControlProgram(
        LoopBlock(
            "iteration_9",
            "0",
            "__iterable_extent_40__",
            "1",
            StatementBlock(("__scheduled_region_4__",)),
        ),
        region_indices=(4,),
        iterable_bindings=((40, 42, "iteration_9"),),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_callees={4: "numerical_region_4"},
        region_signatures={4: ((42,), ())},
        region_value_meta={
            40: Meta((0,), "bool", "cpu"),
            42: Meta((), "float64", "cpu"),
        },
    )

    assert shortfalls == ()
    iterable = next(value for value in function.args if value.id == 40)
    loaded = next(
        instruction.res
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Load"
        and instruction.attributes.get("binding") == "iterable"
    )
    assert iterable.dtype == "float64"
    assert iterable.accounting["iterable_target_value_id"] == 42
    assert loaded.dtype == "float64"


def test_loop_carried_value_is_a_phi_with_the_region_update():
    control = ControlProgram(
        LoopBlock(
            "iteration",
            "0",
            "4",
            "1",
            StatementBlock(("__scheduled_region_3__",)),
            carried_aliases=((20, 10),),
        ),
        region_indices=(3,),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_signatures={3: ((10,), (20,))},
    )

    assert shortfalls == ()
    phis = [
        instruction
        for instruction in function.blocks["loop_header"].instrs
        if instruction.attributes.get("binding") == "loop_carried"
    ]
    assert len(phis) == 1
    assert phis[0].attributes["initial_value_id"] == 10
    assert phis[0].attributes["updated_value_id"] == 20
    assert phis[0].args[0].id == 10
    assert phis[0].args[1].id == 20
    assert any(
        instruction.res is phis[0].args[1]
        for instruction in function.blocks["loop_body"].instrs
    )


def test_loop_carried_temporal_versions_survive_storage_concordance():
    control = ControlProgram(
        LoopBlock(
            "iteration",
            "0",
            "4",
            "1",
            StatementBlock(("__scheduled_region_3__",)),
            carried_aliases=((20, 10),),
            result_ports=((30, 10, 20),),
        ),
        region_indices=(3,),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_signatures={3: ((10,), (20,))},
        value_aliases={10: 30, 20: 30},
    )

    assert shortfalls == ()
    carried = next(
        instruction
        for instruction in function.blocks["loop_header"].instrs
        if instruction.attributes.get("binding") == "loop_carried"
    )
    result = next(
        instruction
        for instruction in function.blocks["loop_exit"].instrs
        if instruction.attributes.get("binding") == "loop_result_port"
    )
    assert [argument.id for argument in carried.args] == [10, 20]
    definitions = [
        (block.name, instruction)
        for block in function.blocks.values() for instruction in block.instrs
        if instruction.res is not None and instruction.res.id == 20
    ]
    assert len(definitions) == 1
    assert definitions[0][0] == "loop_body"
    assert definitions[0][1].res is carried.args[1]
    assert result.res.id == 30


def test_nested_loop_final_value_drives_enclosing_carried_phi():
    inner = LoopBlock(
        "inner",
        "0",
        "4",
        "1",
        StatementBlock(("__scheduled_region_3__",)),
        carried_aliases=((20, 10),),
    )
    control = ControlProgram(
        LoopBlock(
            "outer",
            "0",
            "4",
            "1",
            inner,
            carried_aliases=((20, 10),),
        ),
        region_indices=(3,),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_signatures={3: ((10,), (20,))},
    )

    assert shortfalls == ()
    outer_phi = next(
        instruction
        for instruction in function.blocks["loop_header"].instrs
        if instruction.attributes.get("binding") == "loop_carried"
    )
    inner_phi = next(
        instruction
        for instruction in function.blocks["loop_header.1"].instrs
        if instruction.attributes.get("binding") == "loop_carried"
    )
    assert outer_phi.args[1] is inner_phi.res
    assert any(
        instruction.res is outer_phi.args[1]
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_nested_resident_mapping_carry_uses_concorded_storage_backedge():
    inner = LoopBlock(
        "column", "0", "4", "1", SequenceBlock(()),
        result_ports=((440, 284, 288),),
    )
    outer = LoopBlock(
        "row", "0", "4", "1", inner,
        carried_aliases=((440, 447),),
    )
    control = ControlProgram(outer)

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="nested_mapping",
        first_value_id=1000,
        value_aliases={284: 56, 288: 56, 440: 56, 447: 56},
        sequence_declarations=((56, "unique", 2, True),),
    )

    assert shortfalls == ()
    assert any(
        value.accounting.get("ssa_storage_identity_backedge") is True
        for value in function.args
    )


def test_nested_loop_inner_result_port_rebinds_to_enclosing_exit():
    inner = LoopBlock(
        "inner",
        "0",
        "4",
        "1",
        StatementBlock(("__scheduled_region_3__",)),
        carried_aliases=((20, 10),),
        result_ports=((30, 10, 20),),
    )
    outer = LoopBlock(
        "outer",
        "0",
        "4",
        "1",
        inner,
        carried_aliases=((20, 10),),
        result_ports=((40, 10, 20),),
    )
    control = ControlProgram(
        SequenceBlock((outer, StatementBlock(("__scheduled_region_4__",)))),
        region_indices=(3, 4),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_signatures={
            3: ((10,), (20,)),
            4: ((30,), (50,)),
        },
    )

    assert shortfalls == ()
    outer_result = next(
        instruction.res
        for instruction in function.blocks["loop_exit"].instrs
        if instruction.attributes.get("binding") == "loop_result_port"
    )
    post_loop_call = next(
        instruction
        for instruction in function.blocks["loop_exit"].instrs
        if instruction.attributes.get("region_index") == 4
    )
    assert outer_result.id == 40
    assert [(v.id, v.dtype, v.shape) for v in post_loop_call.args] == [(outer_result.id, outer_result.dtype, outer_result.shape)]
    assert post_loop_call.args[0].accounting['ssa_storage_alias'] == outer_result.id
    assert function.metadata["carried_port_values"][30] is outer_result


def test_stale_inner_loop_result_is_rebound_only_when_outer_phi_dominates():
    seed = SSAValue(10, dtype="float64")
    predicate = SSAValue(11, dtype="bool")
    inner_result = SSAValue(30, dtype="float64")
    outer_result = SSAValue(40, dtype="float64")
    comparison = SSAValue(50, dtype="bool")
    function = Function(
        "nested_result_dominance",
        [seed, predicate],
        {
            "entry": BasicBlock("entry", [
                Instr("Br", [], None, attributes={"target": "header"}),
            ], successors=["header"]),
            "header": BasicBlock("header", [
                Instr("CondBr", [predicate], None, attributes={
                    "true_target": "body", "false_target": "exit",
                }),
            ], successors=["body", "exit"]),
            "body": BasicBlock("body", [
                Instr("Cast", [seed], inner_result),
                Instr("Br", [], None, attributes={"target": "header"}),
            ], successors=["header"]),
            "exit": BasicBlock("exit", [
                Instr("Phi", [seed], outer_result, attributes={
                    "incoming_blocks": ("header",),
                }),
                # Repository composition may reconstruct value wrappers while
                # preserving their exact numeric SSA identity.
                Instr("Eq", [SSAValue(30, dtype="float64"), seed], comparison),
                Instr("Ret", [comparison], None),
            ]),
        },
        metadata={"carried_port_values": {30: outer_result, 40: outer_result}},
    )

    from tests.compiler_provenance_inputs import publish_authored_ssa
    publish_authored_ssa({function.name: function})
    receipts = _canonicalize_non_dominating_loop_result_uses(function)

    assert receipts == (("exit", 1, 0, 30, 40),)
    assert function.blocks["exit"].instrs[1].args[0] is outer_result
    assert function.blocks["body"].instrs[0].args[0] is seed


def test_dynamic_arithmetic_loop_bound_lowers_to_ssa_values():
    control = ControlProgram(
        LoopBlock(
            "iteration",
            "0",
            "(((u_control_66 - u_control_80) / u_control_48) + 1)",
            "1",
            StatementBlock(("__scheduled_region_3__",)),
        ),
        region_indices=(3,),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_signatures={3: ((), ())},
    )

    assert shortfalls == ()
    entry_ops = [instruction.op for instruction in function.blocks["entry"].instrs]
    assert "Sub" in entry_ops
    assert "Div" in entry_ops
    assert "Add" in entry_ops


def test_recursion_table_lowers_to_phi_and_llvm_shaped_backedge():
    region = RecursionRegion(
        region_id=7,
        kind="irreducible_recursion",
        lower_as="while",
        members=(10, 20),
        feedback=((20, 10, "carried"),),
    )
    control = ControlProgram(
        LoopBlock(
            "iteration",
            "0",
            "4",
            "1",
            StatementBlock(("__scheduled_region_3__",)),
            carried_aliases=((20, 10),),
            recursion_region_id=7,
        ),
        region_indices=(3,),
        recursion_regions=(region,),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_signatures={3: ((10,), (20,))},
    )

    assert shortfalls == ()
    lowered = function.metadata["recursion_table"][7]
    assert lowered["lower_as"] == "while"
    loop, = lowered["loops"]
    assert loop["header"] == "loop_header"
    assert loop["latch"] == "loop_latch"
    assert loop["backedge"] == ("loop_latch", "loop_header")
    assert len(loop["phi_value_ids"]) == 2
    assert function.blocks["loop_latch"].successors == ["loop_header"]
    assert all(
        instruction.attributes.get("recursion_region_id") == 7
        for instruction in function.blocks["loop_header"].instrs
        if instruction.op == "Phi"
    )


def test_callblock_evaporates_and_parallel_lanes_linearize_without_fake_call():
    control = ControlProgram(
        CallBlock(
            7,
            ParallelDeployment((
                StatementBlock(("__scheduled_region_1__",)),
                StatementBlock(("__scheduled_region_2__",)),
            )),
            argument_bindings=((10, 10),),
            result_bindings=((30, 30),),
        ),
        region_indices=(1, 2),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            1: ((10,), (20,)),
            2: ((20,), (30,)),
        },
    )

    assert shortfalls == ()
    calls = [
        instruction
        for instruction in function.blocks["entry"].instrs
        if instruction.op == "Call"
    ]
    assert [call.attributes["callee"] for call in calls] == [
        "numerical_region_1",
        "numerical_region_2",
    ]
    assert [instruction.op for instruction in function.blocks["entry"].instrs][
        :1
    ] == ["Deploy"]
    assert function.blocks["entry"].instrs[-2].op == "Join"
    deployment, = function.metadata["deployment_regions"]
    assert deployment.schedule == "independent_lanes"
    assert deployment.deploy_site == ("entry", 0)
    assert deployment.join_site == (
        "entry",
        next(
            index
            for index, instruction in enumerate(
                function.blocks["entry"].instrs
            )
            if instruction.op == "Join"
        ),
    )
    assert [lane.callees for lane in deployment.lanes] == [
        ("numerical_region_1",),
        ("numerical_region_2",),
    ]
    assert [lane.source_region_indices for lane in deployment.lanes] == [
        (1,),
        (2,),
    ]
    module = IRModule({function.name: function})
    assert module.deployment_table[function.name] == (deployment,)


def test_parallel_loop_retains_iteration_deployment_region_in_ssa():
    control = ControlProgram(
        LoopBlock(
            "iteration",
            "0",
            "8",
            "1",
            StatementBlock(("__scheduled_region_7__",)),
            parallel_iterations=True,
        ),
        region_indices=(7,),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
    )

    assert shortfalls == ()
    deployment, = function.metadata["deployment_regions"]
    assert deployment.schedule == "independent_iterations"
    assert deployment.iteration_space == ("0", "8", "1")
    assert deployment.lanes[0].source_region_indices == (7,)
    call = next(
        instruction
        for instruction in function.blocks["loop_body"].instrs
        if instruction.op == "Call"
    )
    assert call.attributes["deployment_memberships"] == ((0, 0),)


def test_control_deployment_table_maps_scheduled_subgraphs_into_ssa():
    control = ControlProgram(
        SequenceBlock((
            StatementBlock(("__scheduled_region_3__",)),
            StatementBlock(("__scheduled_region_4__",)),
        )),
        region_indices=(3, 4),
        deployment_regions=(ControlDeploymentRegion(
            region_id=12,
            kind="parallel_candidate",
            schedule="independent_lanes",
            schedule_preference="asap",
            lanes=(
                ControlDeploymentLane(
                    0, (3,), (30,), (300, 301)
                ),
                ControlDeploymentLane(
                    1, (4,), (40,), (400, 401)
                ),
            ),
            origin="unrolled_loop",
            source_loop_node_id=22,
        ),),
    )

    function, shortfalls = lower_control_program_to_ssa(control)

    assert shortfalls == ()
    deployment, = function.metadata["deployment_regions"]
    assert deployment.region_id == 12
    assert deployment.origin == "unrolled_loop"
    assert deployment.schedule_preference == "asap"
    assert deployment.source_loop_node_id == 22
    assert deployment.lanes[0].instruction_sites == (("entry", 0),)
    assert deployment.lanes[0].source_region_indices == (3,)
    assert deployment.lanes[0].source_value_ids == (30,)
    assert deployment.lanes[0].source_node_ids == (300, 301)
    assert deployment.lanes[1].instruction_sites == (("entry", 1),)
    assert [
        instruction.attributes["deployment_memberships"]
        for instruction in function.blocks["entry"].instrs[:2]
    ] == [((12, 0),), ((12, 1),)]


def test_condition_loop_break_and_switch_default_lower_to_cfg_ssa():
    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=StatementBlock(("__scheduled_region_0__",)),
            body=SequenceBlock((
                StatementBlock(("__scheduled_region_1__",)),
                StateMachineTick(
                    state="value_20",
                    cases=(("1", LoopControlBlock("continue")),),
                    default=LoopControlBlock("break", predicate_value_id=11),
                ),
            )),
            recursion_region_id=4,
            source_loop_node_id=178,
        ),
        region_indices=(0, 1),
        recursion_regions=(RecursionRegion(
            4, "cycle", "while", (10, 11, 20)
        ),),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            0: ((), (10,)),
            1: ((10,), (11, 20)),
        },
    )

    assert shortfalls == ()
    assert function.blocks["while_header"].successors == [
        "while_body", "while_exit"
    ]
    assert function.blocks["while_latch"].successors == ["while_header"]
    assert any(
        instruction.op == "Phi"
        and instruction.attributes.get("binding") == "while_condition"
        and instruction.attributes.get("source_loop_node_id") == 178
        for instruction in function.blocks["while_header"].instrs
    )
    assert function.metadata["recursion_table"][4]["loops"][0][
        "domain"
    ] == "condition"


def test_while_result_port_is_an_exact_exit_phi():
    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=StatementBlock(("__scheduled_region_0__",)),
            body=StatementBlock(("__scheduled_region_1__",)),
            carried_aliases=((2, 1),),
            result_ports=((3, 1, 2),),
        ),
        region_indices=(0, 1),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            0: ((1,), (10,)),
            1: ((1,), (2,)),
        },
    )

    assert shortfalls == ()
    result_phi = next(
        instruction
        for instruction in function.blocks["while_exit"].instrs
        if instruction.attributes.get("binding") == "loop_result_port"
    )
    assert result_phi.res.id == 3
    assert result_phi.attributes["incoming_blocks"] == ("while_header",)
    assert function.metadata["carried_port_values"][3] is result_phi.res
    assert function.metadata["carried_port_values"][3].accounting[
        "carried_port_ids"
    ] == (3,)
    assert 3 not in {argument.id for argument in function.args}


def test_while_result_port_read_inside_body_uses_live_updated_value():
    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=StatementBlock(("__scheduled_region_0__",)),
            body=SequenceBlock((
                StatementBlock(("__scheduled_region_1__",)),
                StatementBlock(("__scheduled_region_2__",)),
            )),
            carried_aliases=((2, 1),),
            result_ports=((3, 1, 2),),
        ),
        region_indices=(0, 1, 2),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            0: ((1,), (10,)),
            1: ((1,), (2,)),
            # The source graph retained the post-loop spelling for a lexical
            # read still inside the body.
            2: ((3,), (4,)),
        },
    )

    assert shortfalls == ()
    second_call = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call" and instruction.attributes["region_index"] == 2
    )
    assert [argument.id for argument in second_call.args] == [2]
    result_phi = next(
        instruction
        for instruction in function.blocks["while_exit"].instrs
        if instruction.attributes.get("binding") == "loop_result_port"
    )
    assert result_phi.res.id == 3
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_while_result_port_storage_spelling_uses_live_updated_value_in_body():
    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=StatementBlock(("__scheduled_region_0__",)),
            body=SequenceBlock((
                StatementBlock(("__scheduled_region_1__",)),
                StatementBlock(("__scheduled_region_2__",)),
            )),
            carried_aliases=((2, 1),),
            result_ports=((3, 1, 2),),
        ),
        region_indices=(0, 1, 2),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            0: ((1,), (10,)),
            1: ((1,), (2,)),
            2: ((5,), (4,)),
        },
        value_aliases={3: 5},
    )

    assert shortfalls == ()
    second_call = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call" and instruction.attributes["region_index"] == 2
    )
    assert [argument.id for argument in second_call.args] == [2]
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_while_result_port_versions_an_already_defined_body_identity():
    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=StatementBlock(("__scheduled_region_0__",)),
            body=StatementBlock(("__scheduled_region_1__",)),
            carried_aliases=((2, 1),),
            result_ports=((2, 1, 2),),
        ),
        region_indices=(0, 1),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            0: ((1,), (10,)),
            1: ((1,), (2,)),
        },
    )

    assert shortfalls == ()
    result_phi = next(
        instruction
        for instruction in function.blocks["while_exit"].instrs
        if instruction.attributes.get("binding") == "loop_result_port"
    )
    assert result_phi.res.id != 2
    assert result_phi.res.accounting["source_value_id"] == 2
    assert result_phi.res.accounting["tie_policy"] == "incumbent_body_definition"
    assert function.metadata["carried_port_values"][2] is result_phi.res
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_while_break_bound_result_keeps_prebody_zero_trip_incumbent():
    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=StatementBlock(("__scheduled_region_0__",)),
            body=SequenceBlock((
                StatementBlock(("__scheduled_region_1__",)),
                ConditionalBlock(
                    predicate_value_id=11,
                    body=StatementBlock(("__scheduled_region_2__",)),
                    carried_aliases=((3, 2, 2, 3),),
                ),
            )),
            result_ports=((4, 2, 2),),
        ),
        region_indices=(0, 1, 2),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            0: ((1,), (10,)),
            1: ((1,), (11,)),
            2: ((2,), (3,)),
        },
    )

    assert shortfalls == ()
    result_phi = next(
        instruction
        for instruction in function.blocks["while_exit"].instrs
        if instruction.attributes.get("result_kind") == "break_bound"
    )
    assert [value.id for value in result_phi.args] == [2]
    assert result_phi.attributes["incoming_blocks"] == ("while_header",)
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_while_result_port_selects_the_value_visible_on_a_break_edge():
    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=StatementBlock(("__scheduled_region_0__",)),
            body=SequenceBlock((
                StatementBlock(("__scheduled_region_1__",)),
                LoopControlBlock("break"),
            )),
            carried_aliases=((2, 1),),
            result_ports=((3, 1, 2),),
        ),
        region_indices=(0, 1),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            0: ((1,), (10,)),
            1: ((1,), (2,)),
        },
    )

    assert shortfalls == ()
    result_phi = next(
        instruction
        for instruction in function.blocks["while_exit"].instrs
        if instruction.attributes.get("binding") == "loop_result_port"
    )
    assert result_phi.res.id == 3
    assert result_phi.args[1].id == 2
    assert result_phi.attributes["incoming_blocks"] == (
        "while_header", "while_body",
    )


def test_while_break_does_not_capture_a_later_carried_update():
    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=StatementBlock(("__scheduled_region_0__",)),
            body=SequenceBlock((
                LoopControlBlock("break", predicate_value_id=11),
                StatementBlock(("__scheduled_region_1__",)),
            )),
            carried_aliases=((2, 1),),
            result_ports=((3, 1, 2),),
        ),
        region_indices=(0, 1),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            0: ((1,), (10,)),
            1: ((1,), (2,)),
        },
    )

    assert shortfalls == ()
    carried_phi = next(
        instruction
        for instruction in function.blocks["while_header"].instrs
        if instruction.attributes.get("binding") == "loop_carried"
    )
    result_phi = next(
        instruction
        for instruction in function.blocks["while_exit"].instrs
        if instruction.attributes.get("binding") == "loop_result_port"
    )
    assert result_phi.args[1] is carried_phi.res


def test_while_latch_condition_cannot_rebind_carried_seed_phi():
    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=StatementBlock(("__scheduled_region_0__",)),
            body=SequenceBlock((
                StatementBlock(("__scheduled_region_0__",)),
                StatementBlock(("__scheduled_region_1__",)),
            )),
            carried_aliases=((2, 1),),
        ),
        region_indices=(0, 1),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            0: ((), (1, 10)),
            1: ((1,), (2,)),
        },
        region_value_meta={
            1: Meta((), "float64"),
            2: Meta((), "float64"),
            10: Meta((), "bool"),
        },
    )

    assert shortfalls == ()
    carried_phi = next(
        instruction
        for instruction in function.blocks["while_header"].instrs
        if instruction.attributes.get("binding") == "loop_carried"
    )
    latch_projection = next(
        instruction
        for instruction in function.blocks["while_latch"].instrs
        if instruction.attributes.get("discarded_carried_seed_projection")
    )
    assert latch_projection.attributes["source_output_id"] == 1
    assert latch_projection.res is not carried_phi.res
    body_projection = next(
        instruction
        for instruction in function.blocks["while_body"].instrs
        if instruction.attributes.get("discarded_carried_seed_projection")
    )
    body_update = next(
        instruction
        for instruction in function.blocks["while_body"].instrs
        if instruction.op == "Call"
        and instruction.attributes.get("callee") == "numerical_region_1"
    )
    assert body_projection.res is not carried_phi.res
    assert body_update.args[0].id == carried_phi.res.id
    assert body_update.args[0].accounting["ssa_storage_alias"] == (
        carried_phi.res.id
    )
    assert body_update.args[0].accounting["ssa_loop_carried_feed"] == 1


def test_while_carried_phi_uses_conditional_merge_as_backedge_definition():
    """A partial assignment publishes its merge, not a reserved placeholder."""

    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=StatementBlock(("__scheduled_region_0__",)),
            body=ConditionalBlock(
                predicate_value_id=11,
                body=StatementBlock(("__scheduled_region_1__",)),
                orelse=SequenceBlock(()),
                predicate_expression=ControlExpression("value", value_id=11),
                carried_aliases=((2, 1, 1, 2),),
            ),
            carried_aliases=((2, 1),),
        ),
        region_indices=(0, 1),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            0: ((1,), (10,)),
            1: ((1,), (2,)),
        },
        region_value_meta={
            1: Meta((), "float64"),
            2: Meta((), "float64"),
            10: Meta((), "bool"),
            11: Meta((), "bool"),
        },
    )

    assert shortfalls == ()
    carried_phi = next(
        instruction
        for instruction in function.blocks["while_header"].instrs
        if instruction.attributes.get("binding") == "loop_carried"
    )
    conditional_phi = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "conditional_carried"
    )
    assert carried_phi.args[1] is conditional_phi.res
    assert any(
        instruction.res is carried_phi.args[1]
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_predicated_continue_completes_partial_updates_with_incumbent():
    """A continue edge carries its update only on paths that define it."""

    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=StatementBlock(("__scheduled_region_0__",)),
            body=SequenceBlock((
                StatementBlock(("__scheduled_region_2__",)),
                ConditionalBlock(
                    predicate_value_id=11,
                    body=StatementBlock(("__scheduled_region_1__",)),
                    orelse=SequenceBlock(()),
                    predicate_expression=ControlExpression("value", value_id=11),
                ),
                LoopControlBlock(
                    "continue",
                    predicate_value_id=11,
                    site_node_id=99,
                ),
            )),
            carried_aliases=((2, 1),),
            control_site_ids=(99,),
        ),
        region_indices=(0, 1, 2),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={
            0: ((1,), (10,)),
            1: ((1,), (2,)),
            2: ((1,), (11,)),
        },
        region_value_meta={
            1: Meta((), "float64"),
            2: Meta((), "float64"),
            10: Meta((), "bool"),
            11: Meta((), "bool"),
        },
    )

    assert shortfalls == ()
    module = IRModule({function.name: function})
    assert check_definition_dominance(module) == []
    continue_phi = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "loop_continue_carried"
    )
    carried_phi = next(
        instruction
        for instruction in function.blocks["while_header"].instrs
        if instruction.attributes.get("binding") == "loop_carried"
    )
    latch_phi = next(
        instruction
        for instruction in function.blocks["while_latch"].instrs
        if instruction.attributes.get("binding") == "loop_latch_carried"
    )
    assert continue_phi.attributes["tie_policy"] == "incumbent"
    assert carried_phi.res in continue_phi.args
    assert any(value.id == 2 for value in continue_phi.args)
    assert continue_phi.res in latch_phi.args
    assert carried_phi.res in latch_phi.args
    assert carried_phi.args[1] is latch_phi.res


def test_while_identity_assignment_is_a_defined_phi_backedge():
    control = ControlProgram(WhileBlock(
        predicate_value_id=10,
        condition=StatementBlock(("__scheduled_region_0__",)),
        body=SequenceBlock(()),
        carried_aliases=((2, 1),),
    ), region_indices=(0,))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={0: ((1,), (10,))},
        region_value_meta={
            1: Meta((), "float64"),
            2: Meta((), "float64"),
            10: Meta((), "bool"),
        },
    )

    assert shortfalls == ()
    carried_phi = next(
        instruction
        for instruction in function.blocks["while_header"].instrs
        if instruction.attributes.get("binding") == "loop_carried"
    )
    assert carried_phi.args[1] is carried_phi.res
    assert carried_phi.res.accounting["ssa_identity_backedge"] is True


def test_while_union_backedge_claims_its_reserved_exact_tag():
    """A body-defined Optional update is a backedge definition, not a formal."""

    scope = ("while_union_backedge",)

    def type_fact(value_id, identities):
        cell = _seed_value(scope, value_id, dtype="int64")
        physical = tuple(
            ValueTypeABIAlternative(
                identity,
                "none" if identity == "builtins.NoneType" else "scalar",
                "" if identity == "builtins.NoneType" else "int64",
                (), 0,
                () if identity == "builtins.NoneType"
                else (("primitive_class_abi", "int"),),
                (cell,),
            )
            for identity in identities
        )
        fact = ValueTypeABIFact(
            tuple(identities),
            tuple((identity, index) for index, identity in enumerate(identities)),
            physical,
        )
        current_identity_book().post(
            VALUE_TYPE_ABI, (scope, value_id), fact,
            stage=INGESTION, provenance=Derived((cell,)), mode=Mode.CONCORD,
        )
        return fact

    optional_initial = type_fact(
        1, ("builtins.NoneType", "builtins.int"),
    )
    optional_update = type_fact(
        2, ("builtins.NoneType", "builtins.int"),
    )
    exact_integer = type_fact(3, ("builtins.int",))
    control = ControlProgram(WhileBlock(
        predicate_value_id=10,
        condition=SequenceBlock(()),
        body=ConditionalBlock(
            predicate_value_id=30,
            body=SequenceBlock(()),
            orelse=SequenceBlock(()),
            predicate_expression=ControlExpression("value", value_id=30),
            result_aliases=((3, 1, 2),),
            body_value_expressions=((
                3, ControlExpression("const", value_id=3, literal=7),
            ),),
        ),
        predicate_expression=ControlExpression("value", value_id=10),
        carried_aliases=((2, 1),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="while_union_backedge",
        lexical_read_scope=scope,
        region_value_meta={
            1: Meta((), "int64"), 2: Meta((), "int64"),
            3: Meta((), "int64"), 10: Meta((), "bool"),
            30: Meta((), "bool"),
        },
        value_name_histories={
            "asof": (1, 2), "keep_going": (10,), "choose": (30,),
        },
        parameter_names=("asof", "keep_going", "choose"),
        native_value_type_abi={
            1: optional_initial, 2: optional_update, 3: exact_integer,
        },
    )

    assert shortfalls == ()
    header_tag = next(
        instruction
        for instruction in function.blocks["while_header"].instrs
        if instruction.attributes.get("binding")
        == "while_carried_native_type_tag"
    )
    body_tag = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding")
        == "conditional_native_type_tag"
    )
    assert header_tag.args[1] is body_tag.res
    assert body_tag.res not in function.args
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_conditional_consumes_concorded_pending_call_result_tag():
    """A scheduled Optional result exposes its tag before frame linking."""

    scope = ("conditional_call_union",)

    def type_fact(value_id, identities):
        cell = _seed_value(scope, value_id, dtype="opaque_ref")
        physical = tuple(
            ValueTypeABIAlternative(
                identity,
                "none" if identity == "builtins.NoneType" else "reference",
                "" if identity == "builtins.NoneType" else "opaque_ref",
                (), 0,
                () if identity == "builtins.NoneType"
                else (("primitive_class_abi", "tuple"),),
                (cell,),
            )
            for identity in identities
        )
        fact = ValueTypeABIFact(
            tuple(identities),
            tuple((identity, index) for index, identity in enumerate(identities)),
            physical,
        )
        current_identity_book().post(
            VALUE_TYPE_ABI, (scope, value_id), fact,
            stage=INGESTION, provenance=Derived((cell,)), mode=Mode.CONCORD,
        )
        return fact

    type_fact(31, ("builtins.NoneType", "builtins.tuple"))
    type_fact(32, ("builtins.NoneType",))
    type_fact(63, ("builtins.NoneType", "builtins.tuple"))
    control = ControlProgram(ConditionalBlock(
        predicate_value_id=10,
        body=StatementBlock(("__plan_callsite_99__",)),
        orelse=SequenceBlock(()),
        predicate_expression=ControlExpression("value", value_id=10),
        result_aliases=((31, 32, 63),),
        orelse_value_expressions=((
            32, ControlExpression("const", value_id=32, literal=None),
        ),),
    ))

    # The sectional API receives the lexical scope, not a second manually
    # curated list of that scope's type rows. VALUE_TYPE_ABI must supply the
    # call arm even when a separate shell ABI view omits that value.
    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="conditional_call_union",
        lexical_read_scope=scope,
        region_value_meta={
            10: Meta((), "bool"), 12: Meta((), "int64"),
            31: Meta((), "opaque_ref"), 32: Meta((), "none"),
            63: Meta((), "opaque_ref"),
        },
        value_name_histories={"choose": (10,), "argument": (12,)},
        parameter_names=("choose", "argument"),
        plan_callsite_bindings={99: ((12,), (31,))},
    )

    assert shortfalls == ()
    result_tag = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding")
        == "conditional_native_type_tag"
    )
    provisional = result_tag.args[0]
    assert provisional.accounting["native_type_tag_pending_call_result"] is True
    assert provisional in function.args
    assert function.metadata["native_value_type_tags"] == (
        (31, int(provisional.id)), (63, int(result_tag.res.id)),
    )


def test_terminal_loop_return_runs_after_predicated_sequence_effects():
    predicate = ControlExpression("value", value_id=10)
    argument = ControlExpression(
        "bitand",
        (
            ControlExpression("value", value_id=0),
            ControlExpression("const", value_id=11, literal=127),
        ),
        value_id=12,
    )
    control = ControlProgram(WhileBlock(
        predicate_value_id=20,
        condition=SequenceBlock(()),
        body=SequenceBlock(()),
        predicate_expression=ControlExpression(
            "const", value_id=20, literal=True
        ),
        sequence_mutations=(ControlSequenceMutation(
            sequence_value_id=30,
            operator="append",
            argument_value_ids=(12,),
            effect_node_id=40,
            policy="duplicates",
            predicate_expression=predicate,
            argument_expressions=(argument,),
        ),),
        terminal_controls=(LoopControlBlock(
            "break",
            predicate_value_id=10,
            expect_true=False,
            predicate_expression=predicate,
            source_action="loop-return",
        ),),
    ))

    function, shortfalls = lower_control_program_to_ssa(control)

    assert shortfalls == ()
    append_block = next(
        block for block in function.blocks.values()
        if any(
            instruction.attributes.get("ssa_sequence_operation") == "append"
            for instruction in block.instrs
        )
    )
    return_block = next(
        block for block in function.blocks.values()
        if any(
            instruction.attributes.get("source_control") == "loop-return"
            for instruction in block.instrs
        )
    )
    assert return_block.name.startswith("sequence_mutation_merge")
    assert return_block.name in append_block.successors
    assert 12 not in {value.id for value in function.args}


def test_constant_true_while_does_not_create_a_synthetic_return_path():
    """The false header edge of ``while True`` cannot supply function results."""

    control = ControlProgram(WhileBlock(
        predicate_value_id=20,
        condition=SequenceBlock(()),
        body=SequenceBlock((
            StatementBlock(("__scheduled_region_1__",)),
            LoopControlBlock("return", return_value_ids=(2,)),
        )),
        predicate_expression=ControlExpression(
            "const", value_id=20, literal=True,
        ),
    ), region_indices=(1,))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_signatures={1: ((1,), (2,))},
        region_value_meta={
            1: Meta((), "float64"),
            2: Meta((), "float64"),
            20: Meta((), "bool"),
        },
        output_value_ids=(2,),
    )

    assert shortfalls == ()
    assert function.blocks["while_header"].successors == ["while_body"]
    header_branch = function.blocks["while_header"].instrs[-1]
    assert header_branch.attributes["constant_predicate"] is True
    assert header_branch.attributes["source_value_id"] == 20
    assert function.blocks["while_exit"].successors == []
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_lexical_sequence_mutation_block_stays_inside_conditional_arm():
    mutation = ControlSequenceMutation(
        sequence_value_id=30,
        operator="append",
        argument_value_ids=(12,),
        effect_node_id=40,
        policy="duplicates",
    )
    control = ControlProgram(ConditionalBlock(
        predicate_value_id=10,
        body=SequenceBlock((SequenceMutationBlock(mutation),)),
        orelse=SequenceBlock(()),
        predicate_expression=ControlExpression(
            "value", value_id=10
        ),
        source_node_id=50,
    ))

    function, shortfalls = lower_control_program_to_ssa(control)

    assert shortfalls == ()
    append_site = next(
        (block.name, instruction)
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("source_effect_node_id") == 40
    )
    assert append_site[0].startswith("if_true")
    assert append_site[1].attributes["ssa_sequence_operation"] == "append"


def test_scalar_field_write_effect_versions_feed_conditional_merge():
    """SetAttr identities denote the scalar value committed at that site."""

    control = ControlProgram(SequenceBlock((
        ScalarFieldWriteBlock(
            field_value_id=30,
            value_expression=ControlExpression("value", value_id=12),
            dtype="int64",
            effect_node_id=40,
        ),
        ConditionalBlock(
            predicate_value_id=10,
            body=SequenceBlock((ScalarFieldWriteBlock(
                field_value_id=30,
                value_expression=ControlExpression("value", value_id=13),
                dtype="int64",
                effect_node_id=41,
            ),)),
            orelse=SequenceBlock(()),
            predicate_expression=ControlExpression("value", value_id=10),
            carried_aliases=((41, 40, 40, 42),),
            source_node_id=50,
        ),
    )))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_value_meta={
            10: Meta((), "bool"),
            12: Meta((), "int64"),
            13: Meta((), "int64"),
            30: Meta((), "int64"),
        },
    )

    assert shortfalls == ()
    carried = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "conditional_carried"
    )
    assert [value.id for value in carried.args] == [13, 12]
    assert {40, 41}.isdisjoint(value.id for value in function.args)
    assert check_definition_dominance(IRModule({function.name: function})) == []


@pytest.fixture
def scalar_field_version_fixture():
    """Exact field-state revisions, rather than ambiguous reused effect IDs."""
    from src.compiler.concordance_declarations import (
        CANONICAL_VALUE, INGESTION, INGEST_SOURCE, READ_SCOPE_FORK,
        REDUCER_FIELD_STATE, FieldState, FieldStateKind,
    )
    from src.compiler.identity_concordance import Derived, Mode, Novel
    book, token = begin_identity_book()
    try:
        scope = book.mint_scope('scalar_field_fixture', READ_SCOPE_FORK)
        nodes = {value_id: book.post(CANONICAL_VALUE, (scope, value_id), (),
                    stage=INGESTION, provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD)
                 for value_id in (12, 30, 40, 42, 50)}
        def state(kind, value, effect):
            return book.post(REDUCER_FIELD_STATE, (scope, 1, 'field'),
                FieldState(kind, nodes[value], nodes[effect]), stage=INGESTION,
                provenance=Derived((nodes[value], nodes[effect])), mode=Mode.REVISE)
        observed = state(FieldStateKind.OBSERVED, 30, 30)
        written = state(FieldStateKind.WRITTEN, 12, 40)
        merged = state(FieldStateKind.MERGED, 42, 50)
        yield scope, observed, written, merged
    finally:
        end_identity_book(token)


def test_inplace_scalar_field_effect_uses_resident_incumbent_on_false_arm(scalar_field_version_fixture):
    scope, observed, written, merged = scalar_field_version_fixture
    control = ControlProgram(ConditionalBlock(
        predicate_value_id=10,
        body=SequenceBlock((ScalarFieldWriteBlock(
            field_value_id=30,
            value_expression=ControlExpression("value", value_id=12),
            dtype="int64",
            effect_node_id=40,
            field_state_cell=written,
        ),)),
        orelse=SequenceBlock(()),
        predicate_expression=ControlExpression("value", value_id=10),
        carried_aliases=((40, 40, 40, 42),),
        carried_field_cells=((written, observed, merged),),
        source_node_id=50,
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        lexical_read_scope=scope,
        region_value_meta={
            10: Meta((), "bool"),
            12: Meta((), "int64"),
            30: Meta((), "int64"),
        },
    )

    assert shortfalls == ()
    carried = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "conditional_carried"
    )
    assert [value.id for value in carried.args] == [12, 30]
    assert 40 not in {value.id for value in function.args}
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_name_carried_arm_lowers_its_exact_structural_producer_before_phi():
    """A regionless branch assignment still owns a concrete SSA producer."""

    arm_expression = ControlExpression(
        "or",
        (
            ControlExpression("value", value_id=12),
            ControlExpression("value", value_id=13),
        ),
        value_id=40,
    )
    control = ControlProgram(ConditionalBlock(
        predicate_value_id=10,
        body=SequenceBlock(()),
        orelse=SequenceBlock(()),
        predicate_expression=ControlExpression("value", value_id=10),
        carried_aliases=((40, 30, 30, 42),),
        source_node_id=50,
        body_value_expressions=((40, arm_expression),),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_value_meta={
            10: Meta((), "bool"),
            12: Meta((), "bool"),
            13: Meta((), "bool"),
            30: Meta((), "bool"),
        },
    )

    assert shortfalls == ()
    producer = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.res is not None and instruction.res.id == 40
    )
    assert producer.op == "LOr"
    carried = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "conditional_carried"
    )
    assert [value.id for value in carried.args] == [40, 30]
    assert 40 not in {value.id for value in function.args}
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_bound_whole_field_write_publishes_exact_carried_version(
    scalar_field_version_fixture,
):
    scope, observed, written, merged = scalar_field_version_fixture
    control = ControlProgram(ConditionalBlock(
        predicate_value_id=10,
        body=SequenceBlock((ScalarFieldWriteBlock(
            field_value_id=None,
            value_expression=ControlExpression("value", value_id=12),
            dtype="int64",
            effect_node_id=99,
            field_state_cell=None,
        ),)),
        orelse=SequenceBlock(()),
        predicate_expression=ControlExpression("value", value_id=10),
        carried_aliases=((12, 30, 30, 42),),
        carried_field_cells=((written, observed, merged),),
        source_node_id=50,
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        lexical_read_scope=scope,
        region_value_meta={
            10: Meta((), "bool"),
            12: Meta((), "int64"),
            30: Meta((), "int64"),
        },
    )

    assert shortfalls == ()
    carried = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "conditional_carried"
    )
    assert [value.id for value in carried.args] == [12, 30]
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_repeated_missing_field_arm_reuses_exact_unresolved_fact(
    scalar_field_version_fixture,
):
    from src.compiler.concordance_declarations import (
        CONTROL_SSA,
        FIELD_WRITE_DTYPE_UNPROVEN,
        SSA_FIELD_VERSION,
    )
    from src.compiler.identity_concordance import (
        Derived,
        Mode,
        Unresolved,
        current_identity_book,
    )

    scope, observed, written, merged = scalar_field_version_fixture
    current_identity_book().post(
        SSA_FIELD_VERSION,
        (scope, written),
        Unresolved(FIELD_WRITE_DTYPE_UNPROVEN, read=(written,)),
        stage=CONTROL_SSA,
        provenance=Derived((written,)),
        mode=Mode.REVISE,
    )
    control = ControlProgram(ConditionalBlock(
        predicate_value_id=10,
        body=SequenceBlock(()),
        orelse=SequenceBlock(()),
        predicate_expression=ControlExpression("value", value_id=10),
        carried_aliases=((40, 40, 40, 42),),
        carried_field_cells=((written, observed, merged),),
        source_node_id=50,
    ))
    arguments = {
        "lexical_read_scope": scope,
        "region_value_meta": {
            10: Meta((), "bool"),
            30: Meta((), "int64"),
        },
    }

    _first_function, first_shortfalls = lower_control_program_to_ssa(
        control, **arguments
    )
    _second_function, second_shortfalls = lower_control_program_to_ssa(
        control, **arguments
    )

    assert [item.name for item in first_shortfalls] == [
        "carried-field-arm-missing"
    ]
    assert [item.name for item in second_shortfalls] == [
        "carried-field-arm-missing"
    ]


def test_reassigned_parameter_name_has_one_control_abi_slot():
    control = ControlProgram(
        StatementBlock(("__scheduled_region_0__",)),
        region_indices=(0,),
    )

    function, shortfalls = lower_control_program_to_ssa(
        control,
        function_name="reassigned_parameter",
        region_callees={0: "reassigned_parameter_region_0"},
        region_signatures={0: ((14, 131), ())},
        region_value_meta={
            14: Meta((), "int64"),
            131: Meta((), "int64"),
        },
        value_name_histories={"class_navigation": (14, 131)},
        parameter_names=("class_navigation",),
    )

    assert shortfalls == ()
    assert len(function.metadata["parameter_names"]) == 1
    assert function.metadata["parameter_names"][0][0] == "class_navigation"


def test_sequential_conditional_uses_prior_merge_for_reused_arm_identity():
    """A later if sees the first if's merge, not its true-arm temporary."""

    control = ControlProgram(SequenceBlock((
        ConditionalBlock(
            predicate_value_id=10,
            body=SequenceBlock((ScalarFieldWriteBlock(
                field_value_id=30,
                value_expression=ControlExpression("value", value_id=12),
                dtype="int64",
                effect_node_id=40,
            ),)),
            orelse=SequenceBlock(()),
            predicate_expression=ControlExpression("value", value_id=10),
            carried_aliases=((40, 30, 30, 42),),
            source_node_id=50,
        ),
        ConditionalBlock(
            predicate_value_id=11,
            body=SequenceBlock((ScalarFieldWriteBlock(
                field_value_id=30,
                value_expression=ControlExpression("value", value_id=13),
                dtype="int64",
                effect_node_id=41,
            ),)),
            orelse=SequenceBlock(()),
            predicate_expression=ControlExpression("value", value_id=11),
            carried_aliases=((41, 40, 40, 43),),
            source_node_id=51,
        ),
    )))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_value_meta={
            10: Meta((), "bool"),
            11: Meta((), "bool"),
            12: Meta((), "int64"),
            13: Meta((), "int64"),
            30: Meta((), "int64"),
        },
    )

    assert shortfalls == ()
    carried = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "conditional_carried"
    ]
    assert len(carried) == 2
    assert [value.id for value in carried[0].args] == [12, 30]
    assert [value.id for value in carried[1].args] == [13, carried[0].res.id]
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_conditional_versions_join_when_graph_reuses_arm_identity():
    control = ControlProgram(ConditionalBlock(
        predicate_value_id=10,
        body=ConditionalBlock(
            predicate_value_id=11,
            body=SequenceBlock((ScalarFieldWriteBlock(
                field_value_id=30,
                value_expression=ControlExpression("value", value_id=12),
                dtype="int64",
                effect_node_id=41,
            ),)),
            orelse=SequenceBlock(()),
            predicate_expression=ControlExpression("value", value_id=11),
            carried_aliases=((41, 41, 41, 40),),
            source_node_id=51,
        ),
        orelse=SequenceBlock(()),
        predicate_expression=ControlExpression("value", value_id=10),
        carried_aliases=((40, 30, 30, 40),),
        source_node_id=50,
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_value_meta={
            10: Meta((), "bool"),
            11: Meta((), "bool"),
            12: Meta((), "int64"),
            30: Meta((), "int64"),
        },
    )

    assert shortfalls == ()
    carried = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "conditional_carried"
        and instruction.res.accounting.get("ssa_conditional_write_version")
    )
    assert [value.id for value in carried.args] == [40, 30]
    # first_value_id is no longer a private mint namespace. The shared book
    # mints globally, retaining graph 40 only as the source-version identity.
    from src.compiler.id_space import MINTED, has_flag
    assert has_flag(carried.res.id, MINTED)
    assert carried.res.id not in {10, 11, 12, 30, 40, 41}
    assert carried.res.accounting == {
        "source_value_id": 40,
        "ssa_conditional_write_version": True,
    }
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_shared_loop_incumbent_keeps_distinct_updates_and_rhs_identity():
    """Two logical bindings may begin as the same source value then diverge."""

    control = ControlProgram(WhileBlock(
        predicate_value_id=10,
        condition=SequenceBlock(()),
        body=SequenceBlock((
            ScalarFieldWriteBlock(
                field_value_id=None,
                value_expression=ControlExpression(
                    "const", value_id=20, literal=7.0,
                ),
                dtype="float64",
                effect_node_id=20,
            ),
            ConditionalBlock(
                predicate_value_id=11,
                body=SequenceBlock(()),
                orelse=SequenceBlock(()),
                predicate_expression=ControlExpression(
                    "value", value_id=11,
                ),
                carried_aliases=((20, 1, 1, 30),),
                source_node_id=12,
            ),
        )),
        carried_aliases=((30, 1), (20, 1)),
        result_ports=((40, 1, 30), (41, 1, 20)),
        predicate_expression=ControlExpression(
            "const", value_id=10, literal=True,
        ),
        source_loop_node_id=50,
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_value_meta={
            1: Meta((), "float64"),
            10: Meta((), "bool"),
            11: Meta((), "bool"),
        },
    )

    assert shortfalls == ()
    loop_phis = [
        instruction
        for instruction in function.blocks["while_header"].instrs
        if instruction.attributes.get("binding") == "loop_carried"
    ]
    assert [phi.attributes["updated_value_id"] for phi in loop_phis] == [
        30, 20,
    ]
    conditional_phi = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "conditional_carried"
    )
    assert conditional_phi.args[0] is loop_phis[1].args[1]
    assert conditional_phi.args[1] is loop_phis[0].res
    assert loop_phis[0].args[1] is conditional_phi.res
    assert loop_phis[1].args[1] is not conditional_phi.res
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_snapshot_update_reused_as_conditional_initial_stays_raw():
    """A continuation merge must not overwrite its raw result snapshot."""

    control = ControlProgram(WhileBlock(
        predicate_value_id=10,
        condition=SequenceBlock(()),
        body=SequenceBlock((
            ScalarFieldWriteBlock(
                field_value_id=None,
                value_expression=ControlExpression(
                    "const", value_id=20, literal=2.0,
                ),
                dtype="float64",
                effect_node_id=20,
            ),
            ConditionalBlock(
                predicate_value_id=11,
                body=SequenceBlock(()),
                orelse=SequenceBlock(()),
                predicate_expression=ControlExpression(
                    "value", value_id=11,
                ),
                carried_aliases=((20, 20, 20, 30),),
                source_node_id=12,
            ),
            ConditionalBlock(
                predicate_value_id=13,
                body=ScalarFieldWriteBlock(
                    field_value_id=None,
                    value_expression=ControlExpression(
                        "const", value_id=40, literal=4.0,
                    ),
                    dtype="float64",
                    effect_node_id=40,
                ),
                orelse=SequenceBlock(()),
                predicate_expression=ControlExpression(
                    "value", value_id=13,
                ),
                carried_aliases=((40, 30, 30, 40),),
                source_node_id=14,
            ),
        )),
        carried_aliases=((40, 1), (20, 1)),
        result_ports=((50, 1, 20),),
        predicate_expression=ControlExpression(
            "const", value_id=10, literal=True,
        ),
        source_loop_node_id=60,
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_value_meta={
            1: Meta((), "float64"),
            10: Meta((), "bool"),
            11: Meta((), "bool"),
            13: Meta((), "bool"),
        },
    )

    assert shortfalls == ()
    loop_phis = [
        instruction
        for instruction in function.blocks["while_header"].instrs
        if instruction.attributes.get("binding") == "loop_carried"
    ]
    assert [phi.attributes["updated_value_id"] for phi in loop_phis] == [
        40, 20,
    ]
    conditional_phis = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "conditional_carried"
    ]
    assert loop_phis[0].args[1] is conditional_phis[-1].res
    assert loop_phis[1].args[1] is not conditional_phis[0].res
    raw_backedge = loop_phis[1].args[1]
    raw_definition = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.res is raw_backedge
    )
    assert raw_definition.op == "Const"
    assert raw_definition.attributes["value"] == 2.0
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_local_record_scalar_state_versions_need_no_storage_formal():
    control = ControlProgram(SequenceBlock((
        ScalarFieldWriteBlock(
            field_value_id=None,
            value_expression=ControlExpression(
                "const", value_id=12, literal=False,
            ),
            dtype="bool",
            effect_node_id=40,
        ),
        ConditionalBlock(
            predicate_value_id=10,
            body=SequenceBlock((ScalarFieldWriteBlock(
                field_value_id=None,
                value_expression=ControlExpression(
                    "const", value_id=13, literal=True,
                ),
                dtype="bool",
                effect_node_id=41,
            ),)),
            orelse=SequenceBlock(()),
            predicate_expression=ControlExpression("value", value_id=10),
            carried_aliases=((41, 40, 40, 42),),
            source_node_id=50,
        ),
    )))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        first_value_id=100,
        region_value_meta={10: Meta((), "bool")},
    )

    assert shortfalls == ()
    assert not any(
        instruction.op == "Store"
        for block in function.blocks.values()
        for instruction in block.instrs
    )
    assert {40, 41}.isdisjoint(value.id for value in function.args)
    assert check_definition_dominance(IRModule({function.name: function})) == []


def test_conditional_sequence_assignment_replaces_one_resident_arena():
    control = ControlProgram(ConditionalBlock(
        predicate_value_id=10,
        body=SequenceBlock(()),
        orelse=SequenceBlock(()),
        predicate_expression=ControlExpression("value", value_id=10),
        carried_sequence_aliases=((31, 30, 30, 32),),
        source_node_id=50,
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        sequence_initializations=(
            (30, "duplicates", 1),
            (31, "duplicates", 1),
        ),
        sequence_declarations=(
            (30, "duplicates", 1, True),
            (31, "duplicates", 1, False),
        ),
        value_aliases={32: 30},
        plan_callsite_bindings={99: ((12,), (31,))},
    )

    assert shortfalls == ()
    replacements = [
        (block.name, instruction)
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("ssa_sequence_operation") == "replace"
    ]
    assert len(replacements) == 1
    assert replacements[0][0].startswith("if_true")
    planned_call = next(
        (block.name, instruction)
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("plan_callsite_id") == 99
    )
    assert planned_call[0].startswith("if_true")
    assert not any(
        instruction.attributes.get("binding")
        == "ssa_sequence_replace_clear"
        for block in function.blocks.values()
        for instruction in block.instrs
    )
    assert not any(
        instruction.op == "Phi"
        and instruction.attributes.get("binding") == "conditional_carried"
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_sequence_first_or_default_query_is_resident_and_receipted():
    control = ControlProgram(SequenceBlock((
        SequenceMutationBlock(ControlSequenceMutation(
            sequence_value_id=30,
            operator="append",
            argument_value_ids=(12,),
            effect_node_id=40,
            policy="duplicates",
        )),
        SequenceQueryBlock(
            result_value_id=50,
            sequence_value_id=30,
            operation="first_or_default",
            default_value_id=13,
            source_call_node_id=41,
            extraction_identity="builtins.next",
            result_alias_ids=(51,),
        ),
    )))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        sequence_initializations=((30, "duplicates", 1),),
        sequence_declarations=((30, "duplicates", 1, True),),
    )

    assert shortfalls == ()
    query_phi = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.res is not None and instruction.res.id == 50
    )
    assert query_phi.op == "Phi"
    assert query_phi.attributes["extraction_identity"] == "builtins.next"
    assert 50 not in {value.id for value in function.args}
    assert 51 not in {value.id for value in function.args}


def test_sequence_any_and_first_queries_are_resident_and_receipted():
    control = ControlProgram(SequenceBlock((
        SequenceQueryBlock(
            result_value_id=50,
            sequence_value_id=30,
            operation="any",
            source_call_node_id=41,
            extraction_identity="builtins.any",
        ),
        SequenceQueryBlock(
            result_value_id=51,
            sequence_value_id=30,
            operation="first",
            source_call_node_id=42,
            extraction_identity="builtins.next",
        ),
    )))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        sequence_declarations=((30, "duplicates", 1, False),),
        sequence_column_dtypes={30: ("bool",)},
    )

    assert shortfalls == ()
    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
    ]
    reduced = next(
        instruction for instruction in instructions
        if instruction.op == "Or"
        and instruction.attributes.get("binding") == "ssa_sequence_any"
    )
    assert reduced.op == "Or"
    first = next(
        instruction for instruction in instructions
        if instruction.res is not None and instruction.res.id == 51
    )
    assert first.op == "Cast"
    assert first.attributes["extraction_identity"] == "builtins.next"
    assert {50, 51}.isdisjoint(value.id for value in function.args)


def test_sequence_query_consumes_unique_resident_contract():
    control = ControlProgram(SequenceBlock((
        SequenceMutationBlock(ControlSequenceMutation(
            sequence_value_id=30,
            operator="add",
            argument_value_ids=(12,),
            effect_node_id=40,
            policy="unique",
        )),
        SequenceQueryBlock(
            result_value_id=50,
            sequence_value_id=30,
            operation="first_or_default",
            default_value_id=13,
            source_call_node_id=41,
            extraction_identity="builtins.next",
        ),
    )))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        sequence_initializations=((30, "unique", 1),),
        sequence_declarations=((30, "unique", 1, True),),
        resolved_sequence_schemas={30: ResolvedSequenceSchema(
            column_count=1,
            policy="unique",
            writable=True,
            retains_deleted_rows=False,
            nested_table=False,
        )},
    )

    assert shortfalls == ()


def test_sequence_maximum_query_carries_order_and_retains_incumbent_on_ties():
    control = ControlProgram(SequenceBlock((
        SequenceMutationBlock(ControlSequenceMutation(
            sequence_value_id=30,
            operator="append",
            argument_value_ids=(12,),
            effect_node_id=40,
            policy="duplicates",
        )),
        SequenceQueryBlock(
            result_value_id=50,
            sequence_value_id=30,
            operation="maximum",
            source_call_node_id=41,
            extraction_identity="builtins.max",
            result_alias_ids=(51,),
            reduction_prefix_value_ids=(10,),
            reduction_suffix_value_ids=(11,),
        ),
    )))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        region_value_meta={
            10: Meta((), "float64"),
            11: Meta((), "float64"),
            12: Meta((), "float64"),
        },
        sequence_initializations=((30, "duplicates", 1),),
        sequence_declarations=((30, "duplicates", 1, True),),
        sequence_column_dtypes={30: ("float64",)},
    )

    assert shortfalls == ()
    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
    ]
    ordered = [
        instruction for instruction in instructions
        if instruction.attributes.get("binding")
        == "ssa_sequence_ordered_maximum"
    ]
    assert len(ordered) == 2
    assert all(instruction.op == "Phi" for instruction in ordered)
    accumulator = next(
        candidate.res for candidate in instructions
        if candidate.attributes.get("binding")
        == "ssa_sequence_maximum_accumulator"
    )
    loop_comparison = next(
        instruction for instruction in instructions
        if instruction.op == "Gt" and instruction.args[1] is accumulator
    )
    loop_choice = ordered[0]
    assert loop_choice.args == [loop_comparison.args[0], accumulator]
    assert ordered[1].args[1] is not loop_comparison.args[0]
    assert 50 not in {value.id for value in function.args}
    assert 51 not in {value.id for value in function.args}

    descriptor = function.metadata["sequence_table"].sequences[30]
    arena_id = int(descriptor.column_value_ids[0])
    append = next(
        instruction for instruction in instructions
        if instruction.attributes.get("ssa_sequence_operation") == "append"
    )
    maximum_read = next(
        instruction for instruction in instructions
        if instruction.op == "GetElementPtr"
        and instruction.attributes.get("binding") == "ssa_sequence_maximum"
    )
    assert arena_id == 30
    assert int(append.args[0].id) == arena_id
    assert int(append.args[-1].id) == 12
    assert append.args[0] is not append.args[-1]
    assert int(maximum_read.args[0].id) == arena_id
    arena = next(value for value in function.args if int(value.id) == arena_id)
    assert arena.accounting["compiler_frame_sequence_id"] == 30
    assert arena.accounting["transformation_priority"] == (
        "compiler_storage_identity"
    )
    assert arena.accounting["transformation_tie_policy"] == "incumbent"


def test_fixed_width_sequence_append_passes_every_row_column():
    control = ControlProgram(SequenceBlock((
        SequenceMutationBlock(ControlSequenceMutation(
            sequence_value_id=30,
            operator="append",
            argument_value_ids=(12, 13),
            effect_node_id=40,
            policy="duplicates",
            argument_kind="row",
        )),
    )))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        sequence_initializations=((30, "duplicates", 2),),
        sequence_declarations=((30, "duplicates", 2, True),),
    )

    assert shortfalls == ()
    append = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("ssa_sequence_operation") == "append"
    )
    assert tuple(value.id for value in append.args[-2:]) == (12, 13)


def test_sequence_row_contract_follows_proven_append_value_identity():
    control = ControlProgram(SequenceBlock((
        SequenceMutationBlock(ControlSequenceMutation(
            sequence_value_id=30,
            operator="append",
            argument_value_ids=(12,),
            effect_node_id=40,
            policy="duplicates",
        )),
    )))

    _book, token = begin_identity_book()
    try:
        record_proven_shape(
            ("row_sequence|shape", 0), 12, (3,), "float64", level=2,
            sources=(_seed_value(("row_sequence|shape", 0), 12),),
        )
        function, shortfalls = lower_control_program_to_ssa(
            control,
            function_name="row_sequence",
            shape_scope=("row_sequence|shape", 0),
            # This stale stage summary deliberately says scalar/unknown.  The
            # exact graph proof above is the only row-layout authority.
            region_value_meta={12: Meta((), "unknown")},
            sequence_initializations=((30, "duplicates", 1),),
            sequence_declarations=((30, "duplicates", 1, True),),
        )

        assert shortfalls == ()
        descriptor = function.metadata["sequence_table"].sequences[30]
        assert descriptor.column_shapes == ((3,),)
        assert descriptor.column_dtypes == ("float64",)
    finally:
        end_identity_book(token)


def test_declared_sequence_reads_row_layout_from_identity_book():
    _book, token = begin_identity_book()
    try:
        commit_sequence_row_layout(
            ("row_sequence|shape", 0), 30, ((3,),), ("float64",),
            source="collection value edge",
            sources=(_seed_value(("row_sequence|shape", 0), 30),),
        )
        function, shortfalls = lower_control_program_to_ssa(
            ControlProgram(SequenceBlock(())),
            function_name="module__row_sequence__specialized_deadbeef",
            shape_scope=("row_sequence|shape", 0),
            sequence_initializations=((30, "duplicates", 1),),
            sequence_declarations=((30, "duplicates", 1, True),),
        )

        assert shortfalls == ()
        descriptor = function.metadata["sequence_table"].sequences[30]
        assert descriptor.column_shapes == ((3,),)
        assert descriptor.column_dtypes == ("float64",)
    finally:
        end_identity_book(token)


def test_local_sequence_lifetime_resets_without_erasing_source_sequence():
    function, shortfalls = lower_control_program_to_ssa(
        ControlProgram(SequenceBlock(())),
        sequence_declarations=(
            (30, "duplicates", 1, True),
            (40, "duplicates", 1, True),
        ),
        source_sequence_ids=(30,),
    )

    assert shortfalls == ()
    initialized = {
        int(instruction.attributes["sequence_id"])
        for instruction in function.blocks["entry"].instrs
        if instruction.attributes.get("binding")
        == "ssa_local_sequence_initialize"
    }
    assert initialized == {40}


def test_compile_time_mapping_initializes_a_typed_local_table():
    function, shortfalls = lower_control_program_to_ssa(
        ControlProgram(SequenceBlock(())),
        sequence_declarations=((30, "unique", 2, False),),
        sequence_initializations=((
            30, "literal_table=((101, 127), (202, 126))", 2,
        ),),
        sequence_column_dtypes={30: ("int64", "int64")},
    )

    assert shortfalls == ()
    entry = function.blocks["entry"].instrs
    literal_stores = [
        instruction for instruction in entry
        if instruction.attributes.get("binding")
        == "ssa_sequence_literal_table"
        and instruction.op == "Store"
    ]
    assert len(literal_stores) == 4
    assert all(instruction.args[0].dtype == "int64"
               for instruction in literal_stores)
    assert any(
        instruction.attributes.get("binding")
        == "ssa_sequence_literal_table_length"
        for instruction in entry
    )


def test_literal_table_initialization_agrees_with_unique_declaration():
    schemas, shortfalls = resolve_sequence_schemas(({
        "sequence_declarations": ((30, "unique", 2, False),),
        "sequence_initializations": ((
            30, "literal_table=((101, 127),)", 2,
        ),),
    },))

    assert shortfalls == ()
    assert schemas[30].policy == "unique"
    assert schemas[30].column_count == 2


def test_resident_iterable_loop_uses_logical_length_not_storage_extent():
    control = ControlProgram(LoopBlock(
        induction="iteration_9",
        start="0",
        stop="__iterable_extent_30__",
        step="1",
        body=SequenceBlock(()),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        sequence_declarations=((30, "duplicates", 1, False),),
        source_sequence_ids=(30,),
    )

    assert shortfalls == ()
    length_loads = [
        instruction
        for instruction in function.blocks["entry"].instrs
        if instruction.op == "Load"
        and instruction.attributes.get("binding")
        == "resident_iterable_length"
    ]
    assert len(length_loads) == 1
    assert length_loads[0].attributes["sequence_id"] == 30
    assert not any(
        instruction.op == "Call"
        and instruction.attributes.get("binding") == "iterable_extent"
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_zip_loop_uses_minimum_of_resident_source_lengths():
    control = ControlProgram(LoopBlock(
        induction="iteration_9",
        start="0",
        stop="min(__iterable_extent_30__, __iterable_extent_40__)",
        step="1",
        body=SequenceBlock(()),
    ))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        sequence_declarations=(
            (30, "duplicates", 1, False),
            (40, "duplicates", 1, False),
        ),
        source_sequence_ids=(30, 40),
    )

    assert shortfalls == ()
    entry = function.blocks["entry"].instrs
    assert sum(
        instruction.op == "Load"
        and instruction.attributes.get("binding")
        == "resident_iterable_length"
        for instruction in entry
    ) == 2
    assert any(
        instruction.op == "Lt"
        and instruction.attributes.get("binding") == "control_minimum"
        for instruction in entry
    )
    assert any(
        instruction.op == "Select"
        and instruction.attributes.get("binding") == "control_minimum"
        for instruction in entry
    )


def test_sequence_first_refuses_to_drop_aggregate_row_columns():
    control = ControlProgram(SequenceBlock((
        SequenceQueryBlock(
            result_value_id=50,
            sequence_value_id=30,
            operation="first",
            source_call_node_id=41,
            extraction_identity="builtins.next",
        ),
    )))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        sequence_declarations=((30, "unique", 2, False),),
        sequence_column_dtypes={30: ("int64", "int64")},
    )

    assert any(item.name == "first-aggregate-row" for item in shortfalls)
    assert not any(
        instruction.res is not None and instruction.res.id == 50
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_sequence_first_publishes_every_exact_aggregate_row_member():
    control = ControlProgram(SequenceBlock((
        SequenceQueryBlock(
            result_value_id=50,
            sequence_value_id=30,
            operation="first",
            source_call_node_id=41,
            extraction_identity="builtins.next",
            result_member_ids=(51, 52),
        ),
    )))

    function, shortfalls = lower_control_program_to_ssa(
        control,
        sequence_declarations=((30, "unique", 2, False),),
        sequence_column_dtypes={30: ("int64", "float64")},
    )

    assert shortfalls == ()
    member_casts = {
        instruction.res.id: instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Cast"
        and instruction.attributes.get("binding")
        == "sequence_first_aggregate_member"
    }
    assert tuple(member_casts) == (51, 52)
    assert member_casts[51].res.dtype == "int64"
    assert member_casts[52].res.dtype == "float64"
    assert not any(
        instruction.res is not None and instruction.res.id == 50
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_sequence_while_condition_reloads_length_at_latch():
    predicate = ControlExpression(
        "sequence_nonempty",
        (ControlExpression("value", value_id=10),),
        value_id=10,
        literal=False,
    )
    control = ControlProgram(
        WhileBlock(
            predicate_value_id=10,
            condition=SequenceBlock(()),
            body=SequenceBlock(()),
            predicate_expression=predicate,
        )
    )

    function, shortfalls = lower_control_program_to_ssa(control)

    assert shortfalls == ()
    length_loads = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Load"
        and instruction.attributes.get("binding") == "ssa_sequence_length"
    ]
    predicates = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Gt"
        and instruction.attributes.get("binding") == "sequence_nonempty"
    ]
    assert len(length_loads) == 2
    assert len(predicates) == 2
    assert predicates[1].res is function.blocks["while_header"].instrs[0].args[1]
