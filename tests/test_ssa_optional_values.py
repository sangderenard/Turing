import inspect
from pathlib import Path

import pytest

from src.common.tensors import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.common.dt_system import dt_controller
from src.common.dt_system.dt_scaler import Metrics, _scalar
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_c_backend import emit_ssa_to_c
from src.compiler.ssa_optional_values import lower_optional_scalar_returns
from src.compiler.identity_concordance import begin_identity_book, end_identity_book
from tests.compiler_provenance_inputs import publish_authored_ssa
from src.compiler.ssa_self_check import check_formal_parity, check_optional_merges
from src.compiler.vehicle_python_compilation import (
    balloon_tire_managed_extraction_contract,
    balloon_tire_managed_python_compilation_inputs,
)
from src.transmogrifier.ssa import (
    BasicBlock,
    Function,
    Instr,
    IRModule,
    SSARecordDescriptor,
    SSARecordFieldDescriptor,
    SSARecordTable,
    SSAValue,
)


@pytest.fixture(autouse=True)
def _fresh_compile_book():
    # One compile book per test, as the real pipeline opens one per compile.
    _book, token = begin_identity_book()
    try:
        yield
    finally:
        end_identity_book(token)

def test_scalar_optional_return_and_linked_none_test_split_into_payload_presence():
    absent = SSAValue(1, "none")
    value = SSAValue(2, "float64")
    merged = SSAValue(3)
    callee = Function("maybe", [], {
        "entry": BasicBlock("entry", [Instr("CondBr", [SSAValue(0, "bool")], None)]),
        "present": BasicBlock("present", [Instr("Br", [], None)]),
        "absent": BasicBlock("absent", [Instr("NoneValue", [], absent), Instr("Br", [], None)]),
        "exit": BasicBlock("exit", [
            Instr("Phi", [value, absent], merged, attributes={
                "incoming_blocks": ("present", "absent"),
                "binding": "return_merge",
            }),
            Instr("Ret", [merged], None),
        ]),
    }, metadata={"semantic_output_ids": (3,)})
    caller_result = SSAValue(10)
    none = SSAValue(11, "none")
    compared = SSAValue(12, "bool")
    caller = Function("root", [], {"entry": BasicBlock("entry", [
        Instr("Call", [], caller_result, attributes={"callee": "maybe", "source_linked": True}),
        Instr("NoneValue", [], none),
        Instr("Ne", [caller_result, none], compared),
        Instr("Ret", [compared], None),
    ])})
    module = IRModule({"maybe": callee, "root": caller})

    publish_authored_ssa(module.functions)  # stands in for precompile_to_ssa's ssa_value rows
    receipts = lower_optional_scalar_returns(module)

    assert receipts
    assert check_optional_merges(module) == []
    returned = callee.blocks["exit"].instrs[-1].args
    assert [value.dtype for value in returned] == ["float64", "bool"]
    call = caller.blocks["entry"].instrs[0]
    assert call.res.dtype == "ssa.aggregate"
    assert call.attributes["result_convention"] == "ssa.aggregate"
    assert len(call.attributes["native_result_contract"]) == 2
    comparison = next(i for i in caller.blocks["entry"].instrs if i.res is compared)
    assert comparison.op == "Cast"
    assert comparison.args[0].accounting["ssa_optional_presence"] is True
    assert module.metadata["optional_scalar_return_receipts"][-1][
        "tie_policy"
    ] == "incumbent"
    assert lower_optional_scalar_returns(module) == ()


def test_nested_optional_phi_presence_flows_into_return_presence():
    value = SSAValue(1, "float64")
    first_none = SSAValue(2, "none")
    nested = SSAValue(3)
    second_none = SSAValue(4, "none")
    returned = SSAValue(5)
    function = Function("nested_maybe", [], {
        "inner_present": BasicBlock("inner_present", [Instr("Br", [], None)]),
        "inner_absent": BasicBlock("inner_absent", [
            Instr("NoneValue", [], first_none), Instr("Br", [], None),
        ]),
        "inner_merge": BasicBlock("inner_merge", [
            Instr("Phi", [value, first_none], nested, attributes={
                "incoming_blocks": ("inner_present", "inner_absent"),
                "binding": "conditional_result",
            }),
            Instr("Br", [], None),
        ]),
        "outer_absent": BasicBlock("outer_absent", [
            Instr("NoneValue", [], second_none), Instr("Br", [], None),
        ]),
        "exit": BasicBlock("exit", [
            Instr("Phi", [nested, second_none], returned, attributes={
                "incoming_blocks": ("inner_merge", "outer_absent"),
                "binding": "return_merge",
            }),
            Instr("Ret", [returned], None),
        ]),
    })
    module = IRModule({function.name: function})

    publish_authored_ssa(module.functions)  # stands in for precompile_to_ssa's ssa_value rows
    lower_optional_scalar_returns(module)

    assert check_optional_merges(module) == []
    inner_presence = function.blocks["inner_merge"].instrs[1].res
    outer_presence = function.blocks["exit"].instrs[1]
    assert outer_presence.args[0] is inner_presence
    assert [value.dtype for value in function.blocks["exit"].instrs[-1].args] == [
        "float64", "bool",
    ]


def test_record_descriptor_reconciles_optional_field_frame_lease():
    payload = SSAValue(1, "float64", accounting={
        "linked_call_frame_storage": "callee",
    })
    presence = SSAValue(2, "bool", accounting={
        "linked_call_frame_storage": "callee",
    })
    function = Function(
        "root", [payload, presence],
        {"entry": BasicBlock("entry", [Instr("Ret", [], None)])},
        metadata={"storage_formals": (
            {"value_id": 1, "kind": "storage"},
            {"value_id": 2, "kind": "storage"},
        )},
    )
    record = SSARecordDescriptor(9, "State", (
        SSARecordFieldDescriptor(
            "limit", "scalar", value_ids=(1,), dtype="float64",
        ),
        SSARecordFieldDescriptor(
            "limit.__present", "scalar", value_ids=(2,), dtype="bool",
        ),
    ))
    module = IRModule(
        {function.name: function},
        record_tables={function.name: SSARecordTable({9: record})},
    )

    lower_optional_scalar_returns(module)

    for value in (payload, presence):
        assert "linked_call_frame_storage" not in value.accounting
        assert value.accounting[
            "record_descriptor_reconciled_frame_storage"
        ] == "callee"
        assert value.accounting["record_descriptor_storage_priority"] == (
            "exact_record_descriptor"
        )
    from src.compiler.identity_concordance import concordance_report
    assert "conflicting-storage-claims" not in concordance_report(module)


def test_optional_presence_closes_through_exact_forwarding_return():
    absent = SSAValue(1, "none")
    value = SSAValue(2, "float64")
    merged = SSAValue(3)
    leaf = Function("leaf", [], {
        "present": BasicBlock("present", [Instr("Br", [], None)]),
        "absent": BasicBlock("absent", [
            Instr("NoneValue", [], absent), Instr("Br", [], None),
        ]),
        "exit": BasicBlock("exit", [
            Instr("Phi", [value, absent], merged, attributes={
                "incoming_blocks": ("present", "absent"),
                "binding": "return_merge",
            }),
            Instr("Ret", [merged], None),
        ]),
    })
    forwarded = SSAValue(10)
    middle_call = Instr(
        "Call", [], forwarded,
        attributes={"callee": "leaf", "source_linked": True},
    )
    middle = Function("middle", [], {"entry": BasicBlock("entry", [
        middle_call, Instr("Ret", [forwarded], None),
    ])})
    caller_result = SSAValue(20)
    none = SSAValue(21, "none")
    compared = SSAValue(22, "bool")
    root_call = Instr(
        "Call", [], caller_result,
        attributes={"callee": "middle", "source_linked": True},
    )
    root = Function("root", [], {"entry": BasicBlock("entry", [
        root_call,
        Instr("NoneValue", [], none),
        Instr("Ne", [caller_result, none], compared),
        Instr("Ret", [compared], None),
    ])})
    module = IRModule({"leaf": leaf, "middle": middle, "root": root})

    publish_authored_ssa(module.functions)  # stands in for precompile_to_ssa's ssa_value rows
    receipts = lower_optional_scalar_returns(module)

    forwarding = next(
        receipt for receipt in receipts
        if receipt.get("function") == "middle"
        and receipt.get("priority") == "exact_forwarded_optional_return"
    )
    assert forwarding["forwarded_callee"] == "leaf"
    assert len(middle.blocks["entry"].instrs[-1].args) == 2
    assert middle_call.attributes["ssa_optional_result"] is True
    assert root_call.attributes["ssa_optional_result"] is True
    comparison = next(
        instruction for instruction in root.blocks["entry"].instrs
        if instruction.res is compared
    )
    assert comparison.op == "Cast"
    assert comparison.args[0].accounting["ssa_optional_presence"] is True


def test_energy_limit_exact_helper_has_closed_optional_and_structural_abi():
    prepared = balloon_tire_managed_python_compilation_inputs(1)
    strict = balloon_tire_managed_extraction_contract(
        prepared.feeds["material"]
    )
    contract = ExtractionContract(
        Path("extraction_contracts/program_extraction.yaml")
    ).with_program_abi(strict.program_abi.receipt())
    source = "\n\n".join((
        "import math",
        "from src.common.tensors import AbstractTensor",
        "from src.common.dt_system.error_channels import ENERGY_J, POWER_W",
        inspect.getsource(_scalar),
        inspect.getsource(dt_controller._energy_time_limit),
        "def root(metrics, targets):\n"
        "    limit, present = _energy_time_limit(metrics, targets)\n"
        "    return limit if present else -1.0\n",
    ))
    resolved = []

    module, _outputs, _exports = lower_ast_source_to_ssa(
        source,
        "root",
        name="test_energy_limit_optional",
        extraction_contract=contract,
        resolved_process_graph_sink=resolved.append,
        python_bindings={
            "AbstractTensor": AbstractTensor,
            "Metrics": Metrics,
            "Targets": dt_controller.Targets,
        },
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
    )

    assert check_formal_parity(module) == []
    assert check_optional_merges(module) == []
    helper = next(
        function for name, function in module.functions.items()
        if "___energy_time_limit" in name
        and "__planned_region_" not in name
    )
    assert any(
        (argument.accounting or {}).get("program_abi_optional_payload")
        for argument in helper.args
    )
    assert not any(
        instruction.attributes.get("ssa_sequence_operation") in ("contains", "table_load")
        for function in module.functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
    )
    energy_graph = next(
        entry.graph.G for entry in resolved[0].function_table
        if entry.qualified_name == "_energy_time_limit"
    )
    receipt = next(
        receipt for receipt in energy_graph.graph[
            "optional_record_presence_receipts"
        ]
        if receipt["field"] == "energy_exchange_fraction"
    )
    assert receipt["test_count"] == 1
    root_name = next(
        name for name in module.functions if name.endswith("__root")
    )
    emitted = emit_ssa_to_c(module, root_name)
    assert emitted.complete, emitted.shortfalls


_PROGRAM_CONTRACT = str(
    Path(__file__).resolve().parents[1]
    / "extraction_contracts" / "program_extraction.yaml"
)


def test_unit_returning_a_statement_merged_optional_exports_its_presence():
    # ``r = row + 1`` / ``r = None`` merge into a ``conditional_result`` Phi
    # that the unit's Ret returns.  The export is the output's whole
    # published surface -- payload and the member that says which arm ran --
    # exactly as for ``return row + 1 if flag > 0 else None``; before, Ret
    # was the payload alone.
    for body in (
        "    if flag > 0:\n"
        "        r = row + 1\n"
        "    else:\n"
        "        r = None\n"
        "    return r\n",
        "    return row + 1 if flag > 0 else None\n",
    ):
        module, _outputs, exports = lower_ast_source_to_ssa(
            "def root(row: int, flag: int):\n" + body,
            "root", name="optional_statement_unit",
            extraction_contract=_PROGRAM_CONTRACT, progress=lambda _: None,
        )
        root = module.functions[exports[0]]
        (ret,) = [
            instruction for block in root.blocks.values()
            for instruction in block.instrs if instruction.op == "Ret"
        ]
        layouts = dict(root.metadata["aggregate_return_layouts"])
        assert len(ret.args) == 2
        assert layouts == {
            int(ret.args[0].id): tuple(int(value.id) for value in ret.args)
        }
        assert ret.args[0].dtype == "int64"
        assert check_optional_merges(module) == []


def test_unit_returning_tuple_or_none_refuses_instead_of_returning_the_none():
    # The join of a tuple arm and a None arm has no value; the None arm used
    # to stand for the output and the tuple vanished from Ret.
    source = (
        "def root(row: int, flag: int):\n"
        "    if flag > 0:\n"
        "        return (row + 1, row * 2)\n"
        "    return None\n"
    )
    with pytest.raises(Exception):
        lower_ast_source_to_ssa(
            source, "root", name="optional_tuple_unit",
            extraction_contract=_PROGRAM_CONTRACT, progress=lambda _: None,
        )


def test_is_none_on_an_ifexp_union_call_result_reads_its_tag():
    # ``maybe`` returns ``row + 1 if flag > 0 else None``: a value union whose
    # call result is (payload, tag).  ``v is None`` used to compare the int
    # payload (or the call's container) with None; consumers of ``v`` read
    # the container.  The test reads the tag; every other use reads payload.
    source = (
        "def maybe(row: int, flag: int):\n"
        "    return row + 1 if flag > 0 else None\n"
        "def root(row: int, flag: int) -> int:\n"
        "    v = maybe(row, flag)\n"
        "    if v is None:\n"
        "        return -1\n"
        "    return v\n"
    )
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="optional_ifexp_callee",
        extraction_contract=_PROGRAM_CONTRACT, progress=lambda _: None,
    )
    root = module.functions[exports[0]]
    instructions = [
        instruction for block in root.blocks.values()
        for instruction in block.instrs
    ]
    (call,) = [instruction for instruction in instructions if instruction.op == "Call"]
    handle = int(call.res.id)
    assert all(
        instruction.op == "GetElementPtr"
        for instruction in instructions
        if any(int(argument.id) == handle for argument in instruction.args)
    )
    tags = dict(root.metadata["native_value_type_tags"])
    (payload_id, tag_id), = tags.items()
    none_operands = {
        int(instruction.res.id)
        for instruction in instructions
        if instruction.op == "NoneValue"
    }
    assert not [
        instruction for instruction in instructions
        if instruction.op in {"Eq", "Ne"}
        and any(int(argument.id) in none_operands for argument in instruction.args)
    ]
    assert any(
        instruction.op == "Eq"
        and int(instruction.args[0].id) == int(tag_id)
        for instruction in instructions
    )
    (merge,) = [
        instruction for instruction in instructions
        if instruction.op == "Phi"
    ]
    assert int(payload_id) in {int(argument.id) for argument in merge.args}


def test_a_wrapper_forwarding_a_union_result_exports_the_linked_tag():
    # ``wrap`` returns ``maybe(...)`` unchanged.  Its union frame was built
    # around the provisional call-result tag; the linked tag must replace it
    # in the wrapper's return layout and in its callers' call records.
    source = (
        "def maybe(row: int, flag: int):\n"
        "    return row + 1 if flag > 0 else None\n"
        "def wrap(row: int, flag: int):\n"
        "    return maybe(row, flag)\n"
        "def root(row: int, flag: int) -> int:\n"
        "    v = wrap(row, flag)\n"
        "    if v is None:\n"
        "        return -7\n"
        "    return v\n"
    )
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="optional_union_wrapper",
        extraction_contract=_PROGRAM_CONTRACT, progress=lambda _: None,
    )
    (wrap,) = [
        function for name, function in module.functions.items()
        if "__wrap" in name and "planned_region" not in name
    ]
    (ret,) = [
        instruction for block in wrap.blocks.values()
        for instruction in block.instrs if instruction.op == "Ret"
    ]
    ret_ids = tuple(int(value.id) for value in ret.args)
    assert len(ret_ids) == 2
    assert set(dict(wrap.metadata["aggregate_return_layouts"]).values()) == {ret_ids}
    root = module.functions[exports[0]]
    (call,) = [
        instruction for block in root.blocks.values()
        for instruction in block.instrs if instruction.op == "Call"
    ]
    assert tuple(map(int, call.attributes["callee_output_ids"])) == ret_ids


def test_a_bare_optional_field_read_stored_in_a_mapping_reads_its_presence(tmp_path):
    # Bootstrap unit 069 (``SSASequenceDescriptor.to_mapping``) puts the
    # ``int | None`` field ``self.s`` into a dict display with no ``is None``
    # test.  Only such a test used to link the read to the field's presence
    # slot, so the heterogeneous table store had no tag and refused.  The
    # read's tag is now selected from that presence slot.
    import numpy as np

    source = (
        "from dataclasses import dataclass\n"
        "from typing import Optional\n"
        "@dataclass(frozen=True)\n"
        "class Desc:\n"
        "    n: int\n"
        "    s: Optional[int] = None\n"
        "    def get(self) -> int:\n"
        "        m = {'n': self.n, 's': self.s}\n"
        "        p = m['s']\n"
        "        if p is None:\n"
        "            return -1\n"
        "        return p + m['n']\n"
        "def root(n: int, flag: int) -> int:\n"
        "    d = Desc(n, n + flag)\n"
        "    return d.get()\n"
    )
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="optional_field_in_mapping",
        extraction_contract=_PROGRAM_CONTRACT, progress=lambda _: None,
    )
    (get,) = [
        function for name, function in module.functions.items()
        if "__get__" in name and "planned_region" not in name
        and "ssa_sequence" not in name
    ]
    presence_formals = {
        int(argument.id) for argument in get.args
        if (argument.accounting or {}).get("program_abi_optional_presence")
    }
    (select,) = [
        instruction for block in get.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding")
        == "program_abi_optional_scalar_type_tag"
    ]
    assert int(select.args[0].id) in presence_formals
    root = module.functions[exports[0]]
    params = dict(root.metadata["parameter_names"])
    (ret,) = [
        instruction for block in root.blocks.values()
        for instruction in block.instrs if instruction.op == "Ret"
    ]
    artifact = emit_ssa_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "native")
    for n, flag in ((3, 1), (3, 0)):
        execution = artifact.prepare_execution({
            params["n"]: np.array([n]), params["flag"]: np.array([flag]),
        }).run()
        got = execution.buffers[ret.args[0].id].reshape(-1).tolist()
        assert got == [n + flag + n]


def test_a_none_guarded_operator_arm_keeps_its_ifexp_union():
    # ``None if s is None else s + 1`` with ``s: None | int``: ``s + 1`` had
    # no class (its operand is a union), so the IfExp got no type ABI.  In a
    # dict beside another union it refused; alone, its None arm was stored
    # as the payload filler 0.  The guarded arm reads ``s`` as ``int``.
    source = (
        "def root(a: int, b: int, flag: int) -> int:\n"
        "    s = None if flag > 0 else b\n"
        "    m = {'a': a, 'c': (None if s is None else s + 1)}\n"
        "    v = m['c']\n"
        "    if v is None:\n"
        "        return -1\n"
        "    return v\n"
    )
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="none_guarded_operator_arm",
        extraction_contract=_PROGRAM_CONTRACT, progress=lambda _: None,
    )
    root = module.functions[exports[0]]
    unions = {
        int(value_id) for value_id, fact in dict(
            root.metadata["native_value_type_abi"]
        ).items()
        if tuple(fact.alternatives) == ("builtins.NoneType", "builtins.int")
    }
    tagged = {
        int(instruction.attributes["payload_value_id"])
        for block in root.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding")
        == "conditional_native_type_tag"
    }
    assert len(unions & tagged) == 2


def test_a_union_valued_mapping_store_types_its_string_key_column():
    # ``{'a': a, 'c': s}`` with ``s: None | int`` stores through the tagged
    # (union) table writer.  That writer copied the key column dtype from
    # the declaration, which nothing had refined, so the mapping published
    # ``('unknown', 'unknown')`` and final concordance refused it with
    # "column 0 is declared a key but holds 'unknown'".  The key operand is
    # a string token (int64); the tagged writer must concord it exactly as
    # the untagged writer does.  (The union lookup has its own test below;
    # this test checks only the key-column finding.)
    from src.compiler.identity_concordance import ConcordanceRefusal

    source = (
        "def root(a: int, b: int, flag: int) -> int:\n"
        "    s = None if flag > 0 else b\n"
        "    m = {'a': a, 'c': s}\n"
        "    v = m['c']\n"
        "    if v is None:\n"
        "        return -1\n"
        "    return v\n"
    )
    try:
        lower_ast_source_to_ssa(
            source, "root", name="union_valued_mapping_key",
            extraction_contract=_PROGRAM_CONTRACT, progress=lambda _: None,
        )
        refusal = ""
    except ConcordanceRefusal as error:
        refusal = str(error)
    assert "is declared a key but holds" not in refusal, refusal


class _ReachedTaggedLookupProjection(Exception):
    pass


def _arm_layout(arm, **changes):
    from dataclasses import replace

    if "shape" in changes:
        changes.setdefault("rank", len(changes["shape"]))
    return replace(arm, **changes)


def _with_int_arm(fact, **changes):
    from dataclasses import replace

    return replace(fact, physical_alternatives=tuple(
        _arm_layout(arm, **changes) if str(arm.identity) == "builtins.int"
        else arm
        for arm in fact.physical_alternatives
    ))


@pytest.mark.parametrize("column_arm, result_arm, refused", [
    # Control: a result ABI equal to the column's passes the guard.
    ({}, {}, None),
    ({}, {"dtype": "float64"}, "dtype"),
    ({}, {"storage": "span"}, "storage"),
    # Same rank, dtype, storage, identities and tags; one dimension differs.
    ({"shape": (3,)}, {"shape": (4,)}, "shape"),
    # Control for the shape case: equal rank-1 layouts pass the guard.
    ({"shape": (3,)}, {"shape": (3,)}, None),
], ids=["matching", "dtype", "storage", "shape", "matching-rank-1"])
def test_a_tagged_lookup_refuses_a_result_abi_with_a_different_arm_layout(
    monkeypatch, column_arm, result_arm, refused,
):
    # ``m = {'a': a, 'c': s}; v = m['c']`` with ``s: None | int`` reads the
    # union column through ``_emit_tagged_table_lookup``, which publishes the
    # result from the column's physical arms.  A result ABI that agreed on
    # identities and tags but not on an arm's dtype, storage or shape passed
    # the old guard and was silently published against the column's layout.
    # The fixture hands the lookup a synthetic result ABI (the int arm
    # changed) and stops at the projection, so each case isolates the guard.
    from src.compiler import precompile_to_ssa as lowering

    original = lowering._ControlSSABuilder._emit_tagged_table_lookup

    def lookup(self, result_id, query_id, sequence_id, descriptor,
               tag_columns, **kwargs):
        (column, (tag, target, fact)), = tag_columns.items()
        column_fact = _with_int_arm(fact, **column_arm)
        self.native_value_type_abi[int(result_id)] = _with_int_arm(
            column_fact, **result_arm,
        )

        def projection(_sequence_id):
            raise _ReachedTaggedLookupProjection()

        self.sequence_native_value_union_columns = projection
        return original(
            self, result_id, query_id, sequence_id, descriptor,
            {column: (tag, target, column_fact)}, **kwargs,
        )

    monkeypatch.setattr(
        lowering._ControlSSABuilder, "_emit_tagged_table_lookup", lookup,
    )
    source = (
        "def root(a: int, b: int, flag: int) -> int:\n"
        "    s = None if flag > 0 else b\n"
        "    m = {'a': a, 'c': s}\n"
        "    v = m['c']\n"
        "    if v is None:\n"
        "        return -1\n"
        "    return v\n"
    )
    expected = (
        _ReachedTaggedLookupProjection if refused is None else ValueError
    )
    with pytest.raises(expected) as raised:
        lower_ast_source_to_ssa(
            source, "root", name="tagged_lookup_arm_layout",
            extraction_contract=_PROGRAM_CONTRACT, progress=lambda _: None,
        )
    if refused is not None:
        message = str(raised.value)
        assert "native union lookup result disagrees" in message, message
        assert "differing_arms=['builtins.int']" in message, message
