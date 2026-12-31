from __future__ import annotations

import ctypes
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.compiler.compiled_program_api import (
    CompiledProgramAPI,
    EntryPoint,
    Parameter,
)
from src.compiler.fortran_c_shell import (
    NativeObjectSection,
    compile_ast_fortran_c_shell,
    compile_fortran_module_c_shell,
    compile_native_program_c_shell,
    emit_native_c_shell_source,
)
from src.compiler.fortran_c_shell import emit_fortran_c_shell_source
from src.compiler.fortran_c_shell import (
    _drop_unused_private_sequences,
    _drop_unused_root_private_formals,
    _place_plan_callsites_lexically,
    _prune_unused_callee_formals,
    _rehome_structured_while_predicate_regions,
    _recover_late_source_literals,
    _recover_late_source_slice_offsets,
    _recover_module_late_source_literals,
    _reconcile_region_local_view_shortfalls,
    _region_resident_value_ids,
    _resolved_source_graphs_by_symbol,
    _resolved_source_literals_by_symbol,
    _source_graph_for_lowered_function,
    _without_plan_callsites,
)
from src.compiler.ssa_fortran_backend import FortranModule, fortran_compiler
from src.compiler.ssa_fortran_backend import FortranEmissionError
from src.compiler.ssa_fortran_backend import compile_module
from src.compiler.shell_io import (
    ShellIOManifest, ShellIORequest, SystemPort, attach_shell_io,
)


#: The repository's program extraction contract; the compiler refuses
#: to lower without one.
CONTRACT = (
    Path(__file__).resolve().parents[1]
    / "extraction_contracts"
    / "program_extraction.yaml"
)


def test_fortran_shell_name_is_alias_of_backend_neutral_native_renderer():
    assert emit_fortran_c_shell_source is emit_native_c_shell_source


def test_region_residency_contains_only_values_published_to_the_coordinator():
    region = SimpleNamespace(G=SimpleNamespace(graph={
        "deployment_nodes": (10, 11, 12),
        "deployment_outputs": (12,),
    }))

    assert _region_resident_value_ids((region,)) == frozenset({12})


def test_structured_while_operand_region_moves_from_flat_schedule_to_condition():
    from src.compiler.control_source import (
        ControlExpression,
        ControlProgram,
        SequenceBlock,
        StatementBlock,
        WhileBlock,
    )

    predicate = ControlExpression(
        "gt",
        (
            ControlExpression(
                "item",
                (ControlExpression(
                    "sub",
                    (
                        ControlExpression("value", value_id=1),
                        ControlExpression("value", value_id=2),
                    ),
                    value_id=3,
                ),),
                value_id=4,
            ),
            ControlExpression("const", value_id=5, literal=0.0),
        ),
        value_id=6,
    )
    loop = WhileBlock(
        predicate_value_id=6,
        condition=SequenceBlock(()),
        body=SequenceBlock(()),
        predicate_expression=predicate,
        source_loop_node_id=20,
    )
    control = ControlProgram(
        SequenceBlock((
            StatementBlock(("__scheduled_region_0__",)),
            loop,
        )),
        region_indices=(0,),
    )
    region = SimpleNamespace(G=SimpleNamespace(graph={
        "deployment_nodes": (3,),
    }))

    rewritten, receipts = _rehome_structured_while_predicate_regions(
        control, (region,)
    )

    rewritten_loop = rewritten.root.blocks[0]
    assert isinstance(rewritten_loop, WhileBlock)
    assert rewritten_loop.condition == SequenceBlock((
        StatementBlock(("__scheduled_region_0__",)),
    ))
    assert receipts == ((
        20, 0, (3,), "structured_while_predicate_operation",
    ),)


def test_plan_call_uses_exact_comprehension_loop_owner_without_source_span():
    import ast
    import contextlib
    import io

    from src.compiler.control_source import (
        ControlProgram,
        LoopBlock,
        SequenceBlock,
        StatementBlock,
    )
    from src.compiler.hierarchical_plan import PlanCall, PlanClosure
    from src.transmogrifier.graph.graph_express2 import ProcessGraph

    # Since #1207 (cf57b8c1) conditional ownership is read from ingestion,
    # not syntax: the placer's _branch_compartments refuses a graph that
    # build_from_ast never ingested (issue c2a20f27, test 1).  Build the
    # graph through ingestion so the call, its comprehension and the
    # comprehension's loop control are real ingested nodes.
    graph = ProcessGraph()
    with contextlib.redirect_stdout(io.StringIO()):
        graph.build_from_ast(ast.parse(
            "def helper(x):\n"
            "    return x + 1\n"
            "\n"
            "def root(n: int):\n"
            "    return sum([helper(i) for i in range(n)])\n"
        ))

    def ingested(predicate):
        (node_id,) = [
            node_id for node_id, data in graph.G.nodes(data=True)
            if predicate(data.get("expr_obj"))
        ]
        return int(node_id)

    call_id = ingested(lambda expr: (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "helper"
    ))
    comprehension_id = ingested(lambda expr: isinstance(expr, ast.ListComp))
    loop_id = ingested(lambda expr: isinstance(expr, ast.comprehension))
    # Persisted comprehension controls can lack an AST source span entirely.
    assert graph.G.nodes[loop_id].get("source_span") is None
    assert graph.G.nodes[call_id].get("source_span") is not None

    loop = LoopBlock(
        induction=f"iteration_{loop_id}",
        start="0",
        stop="4",
        step="1",
        body=SequenceBlock((
            StatementBlock(("__scheduled_region_0__",)),
        )),
        source_loop_node_id=loop_id,
    )
    control = ControlProgram(loop, region_indices=(0,))
    plan = PlanClosure(
        "root",
        (),
        (PlanCall(
            call_id,
            PlanClosure("scalar", (), ()),
            enclosing_loop_ids=(loop_id,),
        ),),
    )
    region = SimpleNamespace(G=SimpleNamespace(graph={
        "deployment_nodes": (comprehension_id,),
    }))

    placed = _place_plan_callsites_lexically(
        control, graph, plan, (region,)
    )

    assert isinstance(placed.root, LoopBlock)
    assert any(
        isinstance(block, StatementBlock)
        and block.lines == (f"__plan_callsite_{call_id}__",)
        for block in placed.root.body.blocks
    )


def test_region_local_reshape_receipt_closes_only_one_proven_internal_view():
    import networkx as nx

    from src.transmogrifier.ssa import (
        BasicBlock,
        Function,
        Instr,
        SSATensorDescriptor,
        SSATensorTable,
        SSAValue,
    )

    graph = nx.DiGraph()
    graph.add_node(7, op="reshape", type="reshape")
    wrapper = Function(
        "root", [], {"entry": BasicBlock("entry", [Instr("Ret", [], None)])}
    )
    storage = SSAValue(5, "float64", shape=(6,))
    region = Function(
        "root__planned_region_0",
        [],
        {"entry": BasicBlock("entry", [
            Instr("Call", [], storage, attributes={"callee": "fill_double"}),
            Instr("Ret", [storage], None),
        ])},
    )
    table = SSATensorTable(tensors={
        5: SSATensorDescriptor(
            tensor_id=5,
            data_value_id=5,
            dtype="float64",
            shape=(6,),
            byte_size=48,
        ),
        7: SSATensorDescriptor(
            tensor_id=7,
            data_value_id=5,
            dtype="float64",
            shape=(2, 3),
            storage="view",
            arena_id=5,
            allocation_owner=5,
            owns_allocation=False,
            byte_size=48,
            alias_of=5,
        ),
    })
    functions = {wrapper.name: wrapper, region.name: region}
    tables = {region.name: table}

    remaining, receipts = _reconcile_region_local_view_shortfalls(
        wrapper.name,
        graph,
        wrapper,
        functions,
        tables,
        ((7, "reshape", "operator"), (7, "reshape", "operator")),
        (),
    )
    assert remaining == ()
    assert receipts == ((
        7, "reshape", region.name, 5, (2, 3),
    ),)

    # A public output still needs a wrapper definition. If two regions claim
    # the same scoped identity, equal evidence also retains the open finding.
    public, _ = _reconcile_region_local_view_shortfalls(
        wrapper.name,
        graph,
        wrapper,
        functions,
        tables,
        ((7, "reshape", "operator"),),
        (7,),
    )
    assert public == ((7, "reshape", "operator"),)
    peer_name = "root__planned_region_1"
    functions[peer_name] = Function(
        peer_name, region.args, region.blocks,
    )
    tables[peer_name] = table
    tied, _ = _reconcile_region_local_view_shortfalls(
        wrapper.name,
        graph,
        wrapper,
        functions,
        tables,
        ((7, "reshape", "operator"),),
        (),
    )
    assert tied == ((7, "reshape", "operator"),)


def test_scalar_control_item_records_identity_instead_of_a_new_formal():
    from src.compiler.control_source import (
        ControlExpression,
        ControlProgram,
        SequenceBlock,
    )
    from src.compiler.precompile_to_ssa import _ControlSSABuilder
    from src.transmogrifier.ssa import SSAValue

    builder = _ControlSSABuilder(
        ControlProgram(SequenceBlock(())),
        function_name="scalar_control_item",
        first_value_id=100,
        region_callees={},
        region_signatures={},
    )
    resident = SSAValue(71, dtype="float64", shape=())
    builder.external_values[71] = resident
    expression = ControlExpression(
        "item",
        (ControlExpression("value", value_id=71),),
        value_id=73,
    )

    result = builder.lower_control_expression(expression)

    assert result is resident
    assert builder.external_values[73] is resident
    assert builder.control_identity_receipts == [
        (73, 71, "scalar_item_identity")
    ]
    assert builder.arguments == []
    assert not any(block.instrs for block in builder.blocks.values())


def test_item_while_test_reevaluated_by_the_latch_is_the_items_next_generation(
    tmp_path,
):
    # Lanes plan A4 (the tire's ``run_superstep``): the latch re-evaluates
    # ``(lim - total).item() > 0.5`` with ``total`` at its carried value.
    # The one ``scalar_item_merge`` row per function refused that second
    # operand as a disagreement; it is the item's next generation.
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_c_backend import emit_ssa_to_c

    source = (
        "from src.common.tensors.abstraction import AbstractTensor\n"
        "def root(n: float) -> float:\n"
        "    lim = AbstractTensor.tensor(n)\n"
        "    total = AbstractTensor.tensor(0.0)\n"
        "    while (lim - total).item() > 0.5:\n"
        "        total = total + 1.0\n"
        "    return float(total.item())\n"
    )
    contract = str(
        Path(__file__).resolve().parents[1]
        / "extraction_contracts" / "program_extraction.yaml"
    )
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="item_latch_generation",
        extraction_contract=contract, progress=lambda _: None,
    )
    root = module.functions[exports[0]]
    params = dict(root.metadata["parameter_names"])
    (ret,) = [
        instruction for block in root.blocks.values()
        for instruction in block.instrs if instruction.op == "Ret"
    ]
    artifact = emit_ssa_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "native")
    for n, want in ((0.0, 0.0), (3.2, 3.0), (7.0, 7.0)):
        execution = artifact.prepare_execution(
            {params["n"]: np.array([n])},
        ).run()
        got = execution.buffers[ret.args[0].id].reshape(-1).tolist()
        assert got == [want]


def test_list_rebound_on_one_branch_is_copied_into_its_initial_storage(
    tmp_path,
):
    # The tire's ``metrics.unresolved_report = list(lines)`` on one branch
    # of ``step_with_dt_control_used`` was refused ("bound to lists of
    # different shapes on two branches").  The conditional copies the arm
    # into the initial list's storage; the merge names that storage, the
    # storage is sized for the copy, and reductions read it after the copy.
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_c_backend import emit_ssa_to_c

    source = (
        "def root(k: int) -> int:\n"
        "    rep = [1]\n"
        "    if k > 2:\n"
        "        rep = [k, 1, 2]\n"
        "    return sum(rep) * 10 + len(rep) + max(rep)\n"
    )
    contract = str(
        Path(__file__).resolve().parents[1]
        / "extraction_contracts" / "program_extraction.yaml"
    )
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="list_rebound_on_one_branch",
        extraction_contract=contract, progress=lambda _: None,
    )
    root = module.functions[exports[0]]
    params = dict(root.metadata["parameter_names"])
    (ret,) = [
        instruction for block in root.blocks.values()
        for instruction in block.instrs if instruction.op == "Ret"
    ]
    artifact = emit_ssa_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "native")
    for k in (0, 3, 5):
        rep = [k, 1, 2] if k > 2 else [1]
        execution = artifact.prepare_execution(
            {params["k"]: np.array([k])},
        ).run()
        got = execution.buffers[ret.args[0].id].reshape(-1).tolist()
        assert got == [sum(rep) * 10 + len(rep) + max(rep)]


_COPIED_NAME_PROGRAMS = {
    # Two returned names bound to one value: each is its own output slot.
    "returned_twice": (
        "    p = k * 3\n"
        "    a = p\n"
        "    b = p\n"
        "    return a, b\n"
    ),
    # ``a``'s value is not an earlier identity of ``b``'s output.
    "rebound_after_copy": (
        "    a = k + 2\n"
        "    b = a\n"
        "    b += 5\n"
        "    return a, b\n"
    ),
    # Each name's arms belong to its own merge, not to the shared entry.
    "branch_rebinds_each": (
        "    a = k * 2\n"
        "    b = a\n"
        "    if k > 1:\n"
        "        b = b - 1\n"
        "    else:\n"
        "        a = a + 10\n"
        "    return b, a\n"
    ),
    # ``b`` is read in the loop as the preheader value, not ``c``'s Phi.
    "loop_reads_seed": (
        "    b = k + 2\n"
        "    c = b\n"
        "    while c < 40:\n"
        "        c = c + b\n"
        "    return c, b\n"
    ),
    # ... and in each unrolled copy.
    "unrolled_reads_seed": (
        "    b = k + 5\n"
        "    c = b\n"
        "    for i in range(3):\n"
        "        c = c * 2 + b\n"
        "    return c, b\n"
    ),
}


@pytest.mark.parametrize("program", sorted(_COPIED_NAME_PROGRAMS))
def test_a_copied_name_keeps_its_own_value_when_either_is_rebound(
    program, tmp_path,
):
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_c_backend import emit_ssa_to_c

    source = "def root(k: int):\n" + _COPIED_NAME_PROGRAMS[program]
    namespace = {}
    exec(source, namespace)
    contract = str(
        Path(__file__).resolve().parents[1]
        / "extraction_contracts" / "program_extraction.yaml"
    )
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "root", name=f"copied_name_{program}",
        extraction_contract=contract, progress=lambda _: None,
    )
    root = module.functions[exports[0]]
    params = dict(root.metadata["parameter_names"])
    (ret,) = [
        instruction for block in root.blocks.values()
        for instruction in block.instrs if instruction.op == "Ret"
    ]
    artifact = emit_ssa_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "native")
    for k in (0, 1, 3, 5):
        execution = artifact.prepare_execution(
            {params["k"]: np.array([k])},
        ).run()
        got = [
            execution.buffers[value.id].reshape(-1).tolist()[0]
            for value in ret.args
        ]
        assert got == list(namespace["root"](k)), (program, k)


def test_list_rebound_on_a_branch_while_another_name_holds_it_is_refused():
    # Copying the arm into the initial list would change ``keep`` too.
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    source = (
        "def root(k: int) -> int:\n"
        "    rep = [9]\n"
        "    keep = rep\n"
        "    if k > 2:\n"
        "        rep = [k, 1, 2]\n"
        "    return len(rep) * 100 + len(keep) * 10 + keep[0]\n"
    )
    contract = str(
        Path(__file__).resolve().parents[1]
        / "extraction_contracts" / "program_extraction.yaml"
    )
    with pytest.raises(ValueError, match="keep also holds it"):
        lower_ast_source_to_ssa(
            source, "root", name="list_rebound_while_shared",
            extraction_contract=contract, progress=lambda _: None,
        )


def test_validation_only_plan_call_is_removed_by_exact_callsite_identity():
    from src.compiler.hierarchical_plan import PlanCall, PlanClosure

    retained = PlanCall(8, PlanClosure("retained", (), ()))
    diagnostic = PlanCall(9, PlanClosure("diagnostic", (), ()))
    plan = PlanClosure("root", (), (retained, diagnostic))

    projected = _without_plan_callsites(plan, (9,))

    assert tuple(item.callsite_id for item in projected.items) == (8,)


def test_table_query_converts_declared_reference_to_descriptor_key_handle():
    from src.compiler.control_source import ControlProgram, SequenceBlock
    from src.compiler.precompile_to_ssa import _ControlSSABuilder
    from src.transmogrifier.ssa import SSASequenceDescriptor, SSAValue

    builder = _ControlSSABuilder(
        ControlProgram(SequenceBlock(())),
        function_name="reference_table_query",
        first_value_id=100,
        region_callees={},
        region_signatures={},
    )
    reference = SSAValue(
        7,
        dtype="opaque_ref",
        accounting={
            "native_exact_type": "builtins.str",
        },
    )
    builder.external_values[7] = reference
    descriptor = SSASequenceDescriptor(
        sequence_id=20,
        column_value_ids=(21, 22),
        length_address_id=23,
        capacity_value_id=24,
        status_address_id=25,
        column_dtypes=("int64", "int64"),
        key_columns=(0,),
    )

    (handle,) = builder._table_query_values(7, descriptor)

    assert handle is not reference
    assert handle.dtype == "int64"
    assert handle.accounting["native_reference_handle_for_value_id"] == 7
    cast = builder.current.instrs[-1]
    assert cast.op == "Cast"
    assert cast.args == [reference]
    assert cast.res is handle
    assert cast.attributes == {
        "reference_cast": True,
        "binding": "opaque_reference_identity",
        "sequence_key_column": 0,
    }


def test_resolved_source_graph_index_uses_only_qualified_names():
    function_graph = SimpleNamespace(G=SimpleNamespace(graph={
        "function_name": "step",
    }))
    entry = SimpleNamespace(
        name="step",
        qualified_name="package.controller.step",
        graph=function_graph,
    )
    resolved = SimpleNamespace(function_table=(entry,))

    indexed = _resolved_source_graphs_by_symbol(resolved)

    assert "step" not in indexed
    assert indexed["package.controller.step"] is function_graph.G


def test_module_literal_recovery_uses_specialized_source_receipt():
    import ast
    import networkx as nx

    from src.transmogrifier.ssa import BasicBlock, Function, SSAValue

    # _recover_late_source_literals indexes and addresses the graph like a
    # networkx graph, so use the same minimal real container as production.
    source = nx.DiGraph()
    source.add_node(
        8, value_id=8, type="Constant", op="const",
        expr_obj=ast.Constant("reason"),
    )
    entry = SimpleNamespace(
        name="step", qualified_name="package.step",
        graph=SimpleNamespace(G=source),
    )
    resolved = SimpleNamespace(function_table=(entry,))
    function = Function(
        "artifact__step__specialized_deadbeef",
        [SSAValue(8, dtype="unknown")],
        {"entry": BasicBlock("entry", [])},
        metadata={"source_qualified_name": "package.step"},
    )
    module = SimpleNamespace(
        functions={function.name: function}, metadata={},
    )

    recovered = _recover_module_late_source_literals(module, resolved)

    assert [(name, value_id) for name, value_id, _ in recovered] == [
        (function.name, 8),
    ]
    assert function.args == []
    assert function.blocks["entry"].instrs[0].op == "string_token"
    assert module.metadata["final_recovered_source_literals"] == (
        (function.name, 8),
    )


def test_specialized_source_graph_lookup_follows_qualified_name_receipt():
    graph = object()
    function = SimpleNamespace(metadata={
        "source_qualified_name": "package.controller.step",
    })

    resolved = _source_graph_for_lowered_function(
        {
            "step": graph,
            "package.controller.step": graph,
        },
        "artifact__step__specialized_deadbeef",
        function,
    )

    assert resolved is graph


def test_module_literal_recovery_survives_destroyed_deployment_graph():
    import ast
    import networkx as nx

    from src.transmogrifier.ssa import BasicBlock, Function, SSAValue

    source = nx.DiGraph()
    source.add_node(
        8, value_id=8, type="Constant", op="const",
        expr_obj=ast.Constant("reason"),
    )
    entry = SimpleNamespace(
        name="step", qualified_name="package.step",
        graph=SimpleNamespace(G=source),
    )
    resolved = SimpleNamespace(function_table=(entry,))
    catalogue = _resolved_source_literals_by_symbol(resolved)
    source.clear()
    function = Function(
        "artifact__step__specialized_deadbeef",
        [SSAValue(8, dtype="unknown")],
        {"entry": BasicBlock("entry", [])},
        metadata={"source_qualified_name": "package.step"},
    )
    module = SimpleNamespace(
        functions={function.name: function}, metadata={},
    )

    recovered = _recover_module_late_source_literals(
        module, source_literals_by_symbol=catalogue,
    )

    assert [(name, value_id) for name, value_id, _ in recovered] == [
        (function.name, 8),
    ]
    assert function.args == []


def test_native_object_section_records_mixed_link_language(tmp_path):
    object_path = tmp_path / "section.o"
    object_path.write_bytes(b"")

    section = NativeObjectSection(object_path, "LLVM", ("linked_helper",))

    assert section.language == "llvm"
    assert section.path == object_path.resolve()
    assert section.symbols == ("linked_helper",)
    with pytest.raises(ValueError, match="c, fortran, or llvm"):
        NativeObjectSection(object_path, "python")


def test_backend_neutral_c_shell_links_a_c_object(tmp_path):
    compiler = fortran_compiler()
    if compiler is None:
        pytest.skip("native toolchain is unavailable")
    gcc = Path(compiler).with_name("gcc.exe" if os.name == "nt" else "gcc")
    if not gcc.is_file():
        pytest.skip("C compiler beside gfortran is unavailable")
    source = tmp_path / "native_section.c"
    object_path = tmp_path / "native_section.o"
    source.write_text(
        "void native_entry(double *input, double *output) { "
        "output[0] = input[0] * 2.0; }\n",
        encoding="utf-8",
    )
    import subprocess

    subprocess.run(
        [
            sys.executable, "-m", "ziglang", "cc", "-c",
            "-fno-sanitize=all", source.name, "-o", object_path.name,
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    api = CompiledProgramAPI(
        module="native_section",
        language="mixed-native",
        entry="native_entry",
        entry_points=(EntryPoint(
            "native_entry", "native_entry", "numerical",
            parameters=(
                Parameter(
                    "input", "input", "float64", "double", "c_double",
                    "reference", (1,), source_name="input",
                ),
                Parameter(
                    "output", "output", "float64", "double", "c_double",
                    "reference", (1,), source_name="output",
                ),
            ),
        ),),
    )

    product = compile_native_program_c_shell(
        api,
        {"input": np.asarray([3.0], dtype=np.float64)},
        tmp_path / "product",
        object_sections=(NativeObjectSection(object_path, "c"),),
        entrypoint="native_entry",
        name="native_section_shell",
    )
    completed = product.run(frames=1)

    assert completed.returncode == 0
    assert np.fromfile(product.final_outputs_path, dtype=np.float64).tolist() == [6.0]


def test_unused_private_sequence_does_not_survive_as_native_workspace():
    from src.transmogrifier.ssa import (
        BasicBlock, Function, Instr, SSARecordDescriptor, SSARecordFieldDescriptor,
        SSARecordTable, SSASequenceDescriptor, SSASequenceTable, SSAValue, _owner_cell,
    )

    column = SSAValue(10, accounting={"compiler_frame_storage": "root"})
    length = SSAValue(11, "int64", (1,), accounting={
        "compiler_frame_storage": "root"
    })
    capacity = SSAValue(12, "int64", accounting={
        "compiler_frame_storage": "root"
    })
    status = SSAValue(13, "int32", (1,), accounting={
        "compiler_frame_storage": "root"
    })
    zero = SSAValue(14, "int64")
    address = SSAValue(15, "ptr")
    function = Function("root", [column, length, capacity, status], {
        "entry": BasicBlock("entry", [
            Instr("Const", [], zero, attributes={"constant": 0}),
            Instr("GetElementPtr", [length, zero], address, attributes={
                "binding": "ssa_local_sequence_length",
            }),
            Instr("Store", [zero, address], None),
            Instr("Ret", [], None),
        ]),
    })
    table = SSASequenceTable()
    table.register(SSASequenceDescriptor(
        sequence_id=10,
        column_value_ids=(10,),
        length_address_id=11,
        capacity_value_id=12,
        status_address_id=13,
        column_dtypes=("float64",),
        capacity_policy="fixed",
        writable=True,
    ), sources=(_owner_cell(table),))

    descriptor = SSARecordDescriptor(
        record_id=99, identity="RecordWithSequence",
        fields=(SSARecordFieldDescriptor("items", "sequence", sequence_id=10),),
    )
    records = SSARecordTable({99: descriptor})
    assert _drop_unused_private_sequences(function, table, records) == 0
    assert _drop_unused_private_sequences(function, table) == 1
    assert function.args == []
    assert table.sequences == {}
    assert all(
        instruction.op not in {"GetElementPtr", "Store"}
        for instruction in function.blocks["entry"].instrs
    )


@pytest.mark.parametrize("escapes", (False, True))
def test_absent_constructor_sequence_only_retires_for_private_record(escapes):
    from src.common.tensors.topological_reducer import reduce_abstract_tensor_topology
    from src.compiler.fortran_c_shell import _retire_absent_private_record_sequences
    from src.compiler.identity_concordance import begin_identity_book, end_identity_book
    from src.transmogrifier.graph.graph_express2 import ProcessGraph
    from src.transmogrifier.ssa import (
        BasicBlock, Function, Instr, SSARecordDescriptor, SSARecordFieldDescriptor,
        SSARecordTable, SSASequenceDescriptor, SSASequenceTable, SSAValue, _owner_cell,
    )

    _, token = begin_identity_book()
    try:
        graph = ProcessGraph(materialize_memory=False)
        graph.build_from_ast(
            "class Box:\n"
            "    def __init__(self):\n"
            "        self.items = None\n"
            "def entry():\n"
            "    box = Box()\n"
            "    return 1\n",
            resolve_unresolved_parents=True,
            pursuit_roots=("entry",),
        )
        reduce_abstract_tensor_topology(graph)
        constructor = graph.function_table.entry("Box.__init__").graph.G
        record_id = 99
        accounting = {"linked_call_frame_storage": "constructor", "constructor_callsite_id": record_id}
        handle, scalar, address = SSAValue(record_id), SSAValue(15, "int64"), SSAValue(16, "ptr")
        function = Function("root", [
            handle, SSAValue(10, accounting=accounting), SSAValue(11, "int64", accounting=accounting),
            SSAValue(12, "int64", accounting=accounting),
        ], {"entry": BasicBlock("entry", [
            Instr("Const", [], scalar, attributes={"value": 0}),
            Instr("GetElementPtr", [handle, scalar], address),
            Instr("Store", [scalar, address], None),
            Instr("Ret", [handle] if escapes else [scalar], None),
        ])})
        sequence = SSASequenceTable()
        sequence.register(SSASequenceDescriptor(
            sequence_id=10, column_value_ids=(10,), length_address_id=11, capacity_value_id=12,
            column_dtypes=("unknown",),
        ), sources=(_owner_cell(sequence),))
        field = SSARecordFieldDescriptor("items", "sequence", sequence_id=10)
        records = SSARecordTable({record_id: SSARecordDescriptor(record_id, "Box", (field,))})

        _retire_absent_private_record_sequences(
            function, sequence, records, {"constructor": constructor}, {"root": function},
        )
        assert records.records[record_id].fields == ((field,) if escapes else ())
    finally:
        end_identity_book(token)


def test_unused_unbound_variant_formal_does_not_reach_root_abi():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    dead = SSAValue(8, accounting={"unbound_variant_source_id": 3})
    live = SSAValue(9, "float64", accounting={"program_abi_parameter": "x"})
    function = Function("root", [dead, live], {
        "entry": BasicBlock("entry", [Instr("Ret", [live], None)]),
    }, metadata={"parameter_names": (("x", 9),)})

    assert _drop_unused_root_private_formals(function) == 1
    assert [argument.id for argument in function.args] == [9]


def test_unused_anonymous_formal_does_not_reach_root_abi():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    dead = SSAValue(8, "float64")
    live = SSAValue(9, "float64", accounting={"program_abi_parameter": "x"})
    function = Function("root", [dead, live], {
        "entry": BasicBlock("entry", [Instr("Ret", [live], None)]),
    }, metadata={"parameter_names": (("x", 9),)})

    assert _drop_unused_root_private_formals(function) == 1
    assert [argument.id for argument in function.args] == [9]


def test_late_source_literal_is_defined_internally_instead_of_becoming_input():
    import ast
    import networkx as nx
    from src.compiler.string_table import string_token
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    literal = SSAValue(8)
    function = Function("root", [literal], {
        "entry": BasicBlock("entry", [Instr("Ret", [literal], None)]),
    }, metadata={"parameter_names": (), "authored_parameters": ()})
    graph = nx.DiGraph()
    expression = ast.Constant("failure detail")
    graph.add_node(8, value_id=8, type="Constant", op="const",
                   expr_obj=expression, attributes={"value": "failure detail"})

    recovered = _recover_late_source_literals(function, graph)

    assert recovered == ((8, "failure detail"),)
    assert function.args == []
    instruction = function.blocks["entry"].instrs[0]
    assert instruction.op == "string_token"
    assert instruction.res.id == 8
    assert instruction.attributes == {
        "token": string_token("failure detail"), "text": "failure detail",
    }


def test_late_source_literal_prefers_its_exact_node_over_an_earlier_alias():
    import ast
    import networkx as nx
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    literal = SSAValue(8)
    function = Function("root", [literal], {
        "entry": BasicBlock("entry", [Instr("Ret", [literal], None)]),
    }, metadata={"parameter_names": (), "authored_parameters": ()})
    graph = nx.DiGraph()
    graph.add_node(3, value_id=8, type="Alias", op="alias")
    graph.add_node(8, value_id=8, type="Constant", op="const",
                   expr_obj=ast.Constant("authored"),
                   attributes={"value": "authored"})

    assert _recover_late_source_literals(function, graph) == ((8, "authored"),)
    assert function.args == []
    assert function.blocks["entry"].instrs[0].op == "string_token"


def test_late_source_literal_uses_specialized_constant_ledger_after_graph_rewrite():
    import networkx as nx
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    literal = SSAValue(8)
    function = Function("root", [literal], {
        "entry": BasicBlock("entry", [Instr("Ret", [literal], None)]),
    }, metadata={
        "parameter_names": (),
        "authored_parameters": (),
        "authored_constant_values": ((8, "specialized authored value"),),
    })
    rewritten_graph = nx.DiGraph()
    rewritten_graph.add_node(8, value_id=8, type="Call", op="Call")

    recovered = _recover_late_source_literals(function, rewritten_graph)

    assert recovered == ((8, "specialized authored value"),)
    assert function.args == []
    assert function.blocks["entry"].instrs[0].op == "string_token"


def test_late_static_slice_selectors_become_integer_base_offsets():
    import ast
    import networkx as nx
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    full = SSAValue(8)
    bounded = SSAValue(9)
    dynamic = SSAValue(10)
    function = Function("root", [full, bounded, dynamic], {
        "entry": BasicBlock("entry", [
            Instr("Call", [full, bounded, dynamic], SSAValue(20),
                  attributes={"callee": "region"}),
            Instr("Ret", [], None),
        ]),
    }, metadata={"parameter_names": (), "authored_parameters": ()})
    graph = nx.DiGraph()
    graph.add_node(8, value_id=8, type="Slice", expr_obj=ast.Slice(),
                   children=[(30, "index")])
    graph.add_node(
        9, value_id=9, type="Slice",
        expr_obj=ast.Slice(ast.Constant(3), ast.Constant(6)),
        children=[(31, "index")],
    )
    graph.add_node(
        10, value_id=10, type="Slice",
        expr_obj=ast.Slice(ast.Name("start"), ast.Constant(6)),
        children=[(32, "index")],
    )

    recovered = _recover_late_source_slice_offsets(function, graph)

    assert recovered == ((8, 0, None, 1), (9, 3, 6, 1))
    assert function.args == [dynamic]
    first, second = function.blocks["entry"].instrs[:2]
    assert (first.op, first.res, first.attributes) == (
        "Const", full,
        {
            "value": 0,
            "static_slice_bounds": (0, None, 1),
            "source_slice_value_id": 8,
        },
    )
    assert (second.op, second.res, second.attributes) == (
        "Const", bounded,
        {
            "value": 3,
            "static_slice_bounds": (3, 6, 1),
            "source_slice_value_id": 9,
        },
    )
    assert full.dtype == bounded.dtype == "int64"
    assert full.accounting["authored_static_slice"] is True


def test_locally_defined_call_result_does_not_remain_a_root_formal():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    local = SSAValue(8, "float64", accounting={
        "ssa_call_result_from": "region",
    })
    source = SSAValue(9, "float64", accounting={"program_abi_parameter": "x"})
    function = Function("root", [local, source], {
        "entry": BasicBlock("entry", [
            Instr("Add", [source, source], local),
            Instr("Mul", [local, source], SSAValue(10, "float64")),
            Instr("Ret", [], None),
        ]),
    }, metadata={"parameter_names": (("x", 9),)})

    assert _drop_unused_root_private_formals(function) == 1
    assert [argument.id for argument in function.args] == [9]


def test_dead_callee_formal_and_matching_region_operand_are_pruned_together():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    live = SSAValue(10, dtype="float64")
    dead = SSAValue(11, dtype="float64", accounting={
        "unbound_variant_source_id": 103, "variant_column": "row",
    })
    result = SSAValue(12, dtype="float64")
    callee = Function("region", [live, dead], {
        "entry": BasicBlock("entry", [
            Instr("Add", [live, live], result),
            Instr("Ret", [], None),
        ], []),
    }, metadata={
        "sequence_array_argument_ids": (dead.id,),
        "source_region_integral": {
            "capture_value_ids": (live.id, dead.id),
        },
    })
    actual_live = SSAValue(0, dtype="float64")
    actual_dead = SSAValue(1, dtype="float64")
    call = Instr(
        "Call", [actual_live, actual_dead], None,
        attributes={
            "callee": callee.name,
            "feed_ids": (actual_live.id, actual_dead.id),
            "feed_shapes": ((), ()),
            "feed_dtypes": ("float64", "float64"),
        },
    )
    caller = Function("root", [actual_live, actual_dead], {
        "entry": BasicBlock("entry", [call, Instr("Ret", [], None)], []),
    })

    removed = _prune_unused_callee_formals({
        caller.name: caller,
        callee.name: callee,
    })

    assert removed == 1
    assert [value.id for value in callee.args] == [live.id]
    assert [value.id for value in call.args] == [actual_live.id]
    assert call.attributes["feed_ids"] == (actual_live.id,)
    assert callee.metadata["source_region_integral"]["capture_value_ids"] == (
        live.id,
    )
    assert callee.metadata["sequence_array_argument_ids"] == ()


def test_dead_pure_structural_value_is_removed_but_public_value_is_kept():
    from src.compiler.ir_identities import (
        drop_dead_pure_structural_instructions,
    )
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    left = SSAValue(1, "float64")
    right = SSAValue(2, "float64")
    dead = SSAValue(3, "float64")
    public = SSAValue(4, "float64")
    function = Function("probe", [left, right], {
        "entry": BasicBlock("entry", [
            Instr("Sub", [left, right], dead, attributes={
                "structural_operation": "sub"
            }),
            Instr("Add", [left, right], public, attributes={
                "structural_operation": "add"
            }),
            Instr("Ret", [public], None),
        ])
    }, metadata={"source_output_value_ids": (4,)})

    assert drop_dead_pure_structural_instructions({function.name: function}) == 1
    assert [instruction.op for instruction in function.blocks["entry"].instrs] == [
        "Add", "Ret"
    ]


def test_pure_region_dce_preserves_an_exact_required_source_feed():
    from src.compiler.ir_identities import drop_dead_pure_region_calls
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    region_value = SSAValue(131, "int64")
    region = Function("probe__planned_region_13", [], {
        "entry": BasicBlock("entry", [
            Instr("Const", [], region_value, attributes={"value": 7}),
            Instr("Ret", [region_value], None),
        ]),
    })
    aggregate = SSAValue(200)
    index = SSAValue(201, "int64")
    pointer = SSAValue(202, "ptr")
    projected = SSAValue(131, "int64")
    caller = Function("probe", [], {
        "entry": BasicBlock("entry", [
            Instr(
                "Call", [], aggregate,
                attributes={
                    "callee": region.name,
                    "result_convention": "ssa.aggregate",
                },
            ),
            Instr("Const", [], index, attributes={"value": 0}),
            Instr("GetElementPtr", [aggregate, index], pointer),
            Instr("Load", [pointer], projected),
        ]),
    }, metadata={"required_source_value_ids": (131,)})
    functions = {caller.name: caller, region.name: region}

    assert drop_dead_pure_region_calls(functions) == 0
    assert region.name in functions
    assert any(
        instruction.res is projected
        for instruction in caller.blocks["entry"].instrs
    )


@pytest.mark.parametrize("use", ["dead", "return", "required", "phi", "effect", "inout"])
def test_pure_call_dce_preserves_results_and_effects(use):
    from src.compiler.ir_identities import drop_dead_pure_region_calls
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    formal, actual, result = SSAValue(1), SSAValue(2), SSAValue(3)
    body = [Instr("Ret", [formal], None)]
    if use == "effect":
        body.insert(0, Instr("Store", [formal, formal], None))
    if use == "inout":
        body.insert(0, Instr("Add", [formal, formal], formal))
    helper = Function("identity", [formal], {"entry": BasicBlock("entry", body)})
    instructions = [Instr("Call", [actual], result, attributes={"callee": helper.name})]
    if use == "return":
        instructions.append(Instr("Ret", [result], None))
    if use == "phi":
        instructions.append(Instr("Phi", [], SSAValue(4), attributes={
            "incoming": (("entry", result),),
        }))
    caller = Function("caller", [actual], {"entry": BasicBlock("entry", instructions)},
                      metadata={"required_source_value_ids": (3,) if use == "required" else ()})
    removed = drop_dead_pure_region_calls({caller.name: caller, helper.name: helper})
    assert removed == (1 if use == "dead" else 0)
    assert any(i.op == "Call" for i in caller.blocks["entry"].instrs) == (use != "dead")


def test_pure_region_dce_discards_only_an_outputless_uncalled_integral():
    from src.compiler.ir_identities import drop_dead_pure_region_calls
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    token = SSAValue(87, "int64")
    owner = Function("probe", [], {"entry": BasicBlock("entry", [])})
    region = Function("probe__planned_region_4", [], {
        "entry": BasicBlock("entry", [
            Instr(
                "string_token", [], token,
                attributes={"text": b"\x00asm", "token": 17},
            ),
        ]),
    }, metadata={
        "source_region_integral": {
            "owner": owner.name,
            "identity_token_chain": (
                "source-region", owner.name, "closure:53", "region_4",
            ),
            "output_value_ids": (),
        },
    })
    functions = {owner.name: owner, region.name: region}

    assert drop_dead_pure_region_calls(functions) == 1
    assert region.name not in functions
    assert owner.metadata["discarded_outputless_source_regions"] == ({
        "function": region.name,
        "identity_token_chain": (
            "source-region", owner.name, "closure:53", "region_4",
        ),
        "reason": "uncalled-pure-no-published-outputs",
    },)


def test_linked_method_record_fields_use_outer_authored_parameter_identity():
    from src.compiler.fortran_c_shell import (
        _linked_authored_parameter_aliases,
    )

    caller = SimpleNamespace(metadata={
        "parameter_names": (("body", 10),),
        "parameter_record_abi": {"body": {"identity": "Builder"}},
    })
    callee = SimpleNamespace(metadata={
        "parameter_names": (),
        "parameter_record_abi": {"self": {"identity": "Builder"}},
    })
    caller_graph = SimpleNamespace(graph={
        "identity_table": {"body": (10, 110)},
        "function_parameters": ("body",),
    })
    callee_graph = SimpleNamespace(graph={
        "identity_table": {"self": (3, 103)},
        "function_parameters": ("self",),
    })

    assert _linked_authored_parameter_aliases(
        caller, callee, caller_graph, callee_graph, ((10, 3),)
    ) == {"self": "body"}
    # Same-spelling SSA versions are not formal aliases.
    assert _linked_authored_parameter_aliases(
        caller, callee, caller_graph, callee_graph, ((110, 103),)
    ) == {}
    projected_callee_graph = SimpleNamespace(graph={
        "identity_table": {}, "function_parameters": (),
    })
    callee_records = SimpleNamespace(records={
        3: SimpleNamespace(identity="Builder"),
    })
    assert _linked_authored_parameter_aliases(
        caller,
        callee,
        caller_graph,
        projected_callee_graph,
        ((10, 3),),
        None,
        callee_records,
    ) == {"self": "body"}


def test_linked_sequence_argument_binds_its_complete_physical_descriptor():
    from src.compiler.fortran_c_shell import _bind_sequence_storage_members

    callee = SimpleNamespace(
        column_value_ids=(0,),
        length_address_id=10,
        capacity_value_id=11,
        status_address_id=12,
        live_flags_value_id=13,
    )
    caller = SimpleNamespace(
        column_value_ids=(191,),
        length_address_id=370,
        capacity_value_id=371,
        status_address_id=372,
        live_flags_value_id=373,
    )
    bindings = {}

    assert _bind_sequence_storage_members(bindings, callee, caller)
    assert bindings == {0: 191, 10: 370, 11: 371, 12: 372, 13: 373}

    incumbent = {0: 90, 10: 91, 11: 92, 12: 93, 13: 94}
    assert _bind_sequence_storage_members(incumbent, callee, caller)
    assert incumbent == {0: 90, 10: 91, 11: 92, 12: 93, 13: 94}


def test_authored_text_parameter_declares_its_utf8_sequence_view():
    from src.compiler.fortran_c_shell import (
        _authored_text_parameter_transforms,
    )

    graph = SimpleNamespace(graph={
        "identity_table": {"function_name": (8,), "memory_pages": (12,)},
        "function_parameter_annotations": {
            "function_name": "str",
            "memory_pages": "int",
        },
    })

    assert _authored_text_parameter_transforms(graph) == (
        (8, 8, "function_name", "utf8"),
    )


def test_optional_record_none_predicate_uses_row_handle_sentinel():
    from src.compiler.control_source import ControlExpression
    from src.compiler.fortran_c_shell import (
        _rewrite_optional_row_handle_none_predicate,
    )

    predicate = ControlExpression("eq", (
        ControlExpression("value", value_id=165),
        ControlExpression("const", value_id=180, literal=None),
    ))

    rewritten = _rewrite_optional_row_handle_none_predicate(predicate, (165,))

    assert rewritten.op == "eq"
    assert rewritten.operands[0].value_id == 165
    assert rewritten.operands[1].literal == -1


def test_mapping_pop_none_rewrites_predicate_without_record_parameters():
    import networkx as nx

    from src.compiler.control_source import (
        ConditionalBlock, ControlExpression, ControlProgram, ControlSequenceMutation,
        LoopBlock, SequenceBlock, StatementBlock,
    )
    from src.compiler.fortran_c_shell import (
        _record_sequence_projection_bindings,
    )

    graph = nx.DiGraph()
    graph.graph["parameter_sequence_record_abi"] = {}
    mutation = ControlSequenceMutation(
        20,
        "pop",
        (21, 22),
        23,
        policy="unique",
        argument_kind="mapping_pop_default_none",
    )
    predicate = ControlExpression("eq", (
        ControlExpression("value", value_id=23),
        ControlExpression("const", literal=None),
    ))
    control = ControlProgram(SequenceBlock((
        LoopBlock(
            "item", "0", "1", "1", SequenceBlock(()),
            sequence_mutations=(mutation,),
        ),
        ConditionalBlock(24, StatementBlock(("consume",)),
                         predicate_expression=predicate),
    )))

    rewritten, bindings, fields = _record_sequence_projection_bindings(
        graph, control,
    )
    conditional = rewritten.root.blocks[1]

    assert bindings == ()
    assert fields == ()
    assert conditional.predicate_expression.operands[1].literal == -1


def test_sequence_query_producer_is_scheduled_before_earlier_consumer():
    from src.compiler.control_source import (
        ConditionalBlock, ControlExpression, LoopBlock, SequenceBlock,
        SequenceQueryBlock, StatementBlock,
    )
    from src.compiler.fortran_c_shell import (
        _schedule_sequence_query_dependencies,
    )

    consumer = ConditionalBlock(
        180,
        StatementBlock(("consume",)),
        predicate_expression=ControlExpression("eq", (
            ControlExpression("value", value_id=165),
            ControlExpression("const", literal=-1),
        )),
    )
    producer = SequenceBlock((
        LoopBlock(
            "row", "0", "n", "1", StatementBlock(("produce",)),
            source_loop_node_id=164,
        ),
        SequenceQueryBlock(
            result_value_id=165,
            sequence_value_id=213,
            operation="first_or_default",
            default_value_id=62,
            producer_loop_node_id=164,
        ),
    ))

    scheduled = _schedule_sequence_query_dependencies(SequenceBlock((
        consumer, producer, StatementBlock(("tail",)),
    )))

    assert scheduled.blocks == (
        producer.blocks[0], producer.blocks[1], consumer,
        StatementBlock(("tail",)),
    )


def test_sequence_query_scheduler_repairs_a_query_separated_before_its_loop():
    from src.compiler.control_source import (
        ConditionalBlock, ControlExpression, LoopBlock, SequenceBlock,
        SequenceQueryBlock, StatementBlock,
    )
    from src.compiler.fortran_c_shell import (
        _schedule_sequence_query_dependencies,
    )

    consumer = ConditionalBlock(
        180,
        StatementBlock(("consume",)),
        predicate_expression=ControlExpression("eq", (
            ControlExpression("value", value_id=165),
            ControlExpression("const", literal=-1),
        )),
    )
    query = SequenceQueryBlock(
        result_value_id=165,
        sequence_value_id=213,
        operation="first_or_default",
        default_value_id=62,
        producer_loop_node_id=164,
    )
    producer = LoopBlock(
        "row", "0", "n", "1", StatementBlock(("produce",)),
        source_loop_node_id=164,
    )
    tail = StatementBlock(("tail",))

    scheduled = _schedule_sequence_query_dependencies(SequenceBlock((
        consumer, query, tail, producer,
    )))

    assert scheduled.blocks == (producer, query, consumer, tail)


def test_starred_generator_max_is_a_resident_ordered_reduction():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    module, outputs, _exports = lower_ast_source_to_ssa(
        "def root(initial, values, suffix):\n"
        "    return max(initial, *(value * 2.0 for value in values), suffix)\n",
        "root",
        name="starred_generator_max",
        extraction_contract=CONTRACT,
    )
    function = module.functions["starred_generator_max__root"]
    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
    ]

    assert outputs[function.name]
    assert any(
        instruction.attributes.get("binding")
        == "ssa_sequence_maximum_accumulator"
        for instruction in instructions
    )
    assert sum(
        instruction.attributes.get("binding")
        == "ssa_sequence_ordered_maximum"
        for instruction in instructions
    ) == 2
    assert not any(
        instruction.op == "Max" for instruction in instructions
    )


def test_joined_inline_list_recovers_dynamic_elements_from_consuming_call():
    import ast
    import networkx as nx

    from src.compiler.fortran_c_shell import _joined_list_literal_mutations

    expression = ast.parse("_vector([uleb(index)])", mode="eval").body
    element = expression.args[0].elts[0]
    graph = nx.DiGraph()
    graph.add_node(
        100,
        value_id=32,
        type="Constant",
        expr_obj=None,
        parents=(),
        attributes={"aggregate_kind": "list", "value": []},
    )
    graph.add_node(
        200, value_id=44, type="Call", expr_obj=element, parents=(),
    )
    graph.add_node(
        300,
        value_id=45,
        type="Call",
        expr_obj=expression,
        parents=((100, "arg:0"),),
    )

    mutations = _joined_list_literal_mutations(graph, (32,))

    assert len(mutations) == 1
    assert mutations[0].sequence_value_id == 32
    assert mutations[0].argument_value_ids == (44,)
    assert mutations[0].effect_node_id == 200


def test_singleton_bytes_view_retains_its_dynamic_scalar_materialization():
    import ast
    import networkx as nx

    from src.compiler.fortran_c_shell import _sequence_concat_ops

    singleton = ast.parse("[value]", mode="eval").body
    graph = nx.DiGraph()
    graph.add_node(100, value_id=102, type="Lookup", parents=())
    graph.add_node(
        101,
        value_id=103,
        type="List",
        expr_obj=singleton,
        parents=((100, "elts:0"),),
        attributes={
            "aggregate_kind": "list",
            "aggregate_leaf_value_ids": (102,),
        },
    )
    graph.add_node(
        108,
        value_id=108,
        type="Call",
        parents=((101, "arg:0"),),
        attributes={
            "aggregate_kind": "bytes",
            "producer_kind": "aggregate_materialization",
            "aggregate_leaf_value_ids": (103,),
        },
    )

    operations, aliases, singleton_values = _sequence_concat_ops(graph)

    assert operations == ()
    assert aliases == ((108, 103),)
    assert singleton_values == {108: 102}


def test_retained_control_expression_recursively_keeps_bitwise_masks():
    import ast
    import networkx as nx

    from src.compiler.fortran_c_shell import _graph_control_expression

    graph = nx.DiGraph()
    graph.add_node(0, type="Input", parents=())
    graph.add_node(
        1, type="Const", parents=(), attributes={"value": 0x40},
    )
    graph.add_node(
        2, type="BitAnd", op="bitand", expr_obj=ast.parse("x & 64").body[0].value,
        parents=((0, "lhs"), (1, "rhs")),
    )
    graph.add_node(
        3, type="LogicalNot", op="logical_not",
        parents=((2, "operand"),),
    )

    expression = _graph_control_expression(graph, 3)

    assert expression.op == "not"
    assert expression.operands[0].op == "bitand"
    assert expression.operands[0].operands[0].op == "value"
    assert expression.operands[0].operands[0].value_id == 0
    assert expression.operands[0].operands[1].op == "const"
    assert expression.operands[0].operands[1].literal == 0x40


def test_retained_control_expression_lowers_item_cast_and_isfinite():
    import ast
    import networkx as nx

    from src.compiler.fortran_c_shell import _graph_control_expression

    graph = nx.DiGraph()
    graph.add_node(0, type="Input", parents=())
    graph.add_node(
        1, type="item", op="item",
        expr_obj=ast.parse("value.item()").body[0].value,
        parents=((0, "operand"),),
    )
    graph.add_node(
        2, type="float", op="float",
        expr_obj=ast.parse("float(value.item())").body[0].value,
        parents=((1, "arg:0"),),
    )
    graph.add_node(
        3, type="isfinite", op="isfinite",
        expr_obj=ast.parse("math.isfinite(float(value.item()))").body[0].value,
        parents=((2, "arg:0"),),
    )

    expression = _graph_control_expression(graph, 3)

    assert expression.op == "isfinite"
    assert expression.operands[0].op == "float"
    assert expression.operands[0].operands[0].op == "item"
    assert expression.operands[0].operands[0].operands[0].value_id == 0

    from src.transmogrifier.ssa_registry import Handler

    assert Handler.IsFinite.value == "isfinite"


class _ArenaState:
    def __init__(self):
        self.values = np.arange(4.0)


def test_whole_object_library_refuses_numerical_projection_fallback(
    tmp_path, monkeypatch
):
    from src.common.tensors.accelerator_backends import aot_compile
    import src.compiler.fortran_c_shell as shell_module

    observed = {}

    def fake_compile(*args, **kwargs):
        observed.update(kwargs)
        return SimpleNamespace(
            public_output_value_ids={}, public_input_value_ids={}
        )

    monkeypatch.setattr(aot_compile, "compile_ast_aot", fake_compile)
    monkeypatch.setattr(
        shell_module, "_emit_class_surface_module",
        lambda *args, **kwargs: (None, ()),
    )

    with pytest.raises(FortranEmissionError, match="refusing to substitute"):
        compile_ast_fortran_c_shell(
            "def surface():\n    return object\n",
            "surface", {}, tmp_path, library=True,
        )

    assert observed["require_planned_shells"] is True
    assert observed["project_captured_hierarchy"] is False


def test_whole_object_qualified_name_is_mangled_before_fortran_emission(
    tmp_path, monkeypatch
):
    from src.common.tensors.accelerator_backends import aot_compile
    import src.compiler.fortran_c_shell as shell_module

    observed = {}
    monkeypatch.setattr(
        aot_compile,
        "compile_ast_aot",
        lambda *args, **kwargs: SimpleNamespace(
            public_output_value_ids={}, public_input_value_ids={}
        ),
    )

    def observe_name(_compilation, artifact_name, **_kwargs):
        observed["artifact_name"] = artifact_name
        return None, ()

    monkeypatch.setattr(
        shell_module, "_emit_class_surface_module", observe_name
    )

    with pytest.raises(FortranEmissionError, match="refusing to substitute"):
        compile_ast_fortran_c_shell(
            "def surface():\n    return object\n",
            "surface",
            {},
            tmp_path,
            name="ProcessGraph.build_from_ast",
            library=True,
        )

    assert observed["artifact_name"] == "ProcessGraph_build_from_ast"


def test_whole_object_sequence_field_is_real_record_storage_not_scalar_slot():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program
    from src.compiler.ssa_fortran_backend import emit_module

    source = """
class Bucket:
    def __init__(self):
        self.items = []

    def fill(self, value):
        for index in range(4):
            self.items.append(value)
        return self.items

def run(value):
    bucket = Bucket()
    return bucket.fill(value)
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"value": 2.5},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, outputs, exports = _class_surface_ssa_program(
        compilation, "bucket_record_probe"
    )

    fill_name = "bucket_record_probe__fill"
    init_name = "bucket_record_probe____init__"
    fill_record = next(iter(module.record_tables[fill_name].records.values()))
    init_record = next(iter(module.record_tables[init_name].records.values()))
    assert fill_record.fields[0].storage.value == "sequence"
    assert init_record.fields[0].storage.value == "sequence"
    assert fill_record.fields[0].storage_identity == "Bucket.items"
    assert init_record.fields[0].storage_identity == "Bucket.items"
    fill_sequence = module.sequence_tables[fill_name].by_id(
        fill_record.fields[0].sequence_id
    )
    assert set(fill_record.fields[0].value_ids) == {
        *fill_sequence.column_value_ids,
        fill_sequence.length_address_id,
        fill_sequence.capacity_value_id,
        fill_sequence.status_address_id,
    }
    assert any(
        instruction.op == "Store"
        and instruction.attributes.get("binding")
        == "ssa_sequence_initialize_length"
        for block in module.functions[init_name].blocks.values()
        for instruction in block.instrs
    )
    emitted = emit_module(
        module,
        name="bucket_record_probe",
        outputs=outputs,
        extra_roots=exports,
    )
    assert emitted.complete, [item.format() for item in emitted.shortfalls]


def test_whole_object_factory_dict_aliases_share_one_record_table_storage():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program
    from src.compiler.ssa_fortran_backend import emit_module

    source = """
class DiGraph:
    adjlist_outer_dict_factory = dict

    def __init__(self):
        self._adj = self.adjlist_outer_dict_factory()
        self._succ = self._adj

def run():
    return DiGraph()
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, outputs, exports = _class_surface_ssa_program(
        compilation, "digraph_alias_probe"
    )
    init_name = "digraph_alias_probe____init__"
    record = next(iter(module.record_tables[init_name].records.values()))
    fields = {field.name: field for field in record.fields}

    assert fields["_adj"].storage.value == "sequence"
    assert fields["_succ"].storage.value == "sequence"
    assert fields["_adj"].sequence_id == fields["_succ"].sequence_id
    assert fields["_adj"].value_ids == fields["_succ"].value_ids
    assert fields["_adj"].storage_identity == "DiGraph._adj"
    assert fields["_succ"].storage_identity == "DiGraph._adj"
    emitted = emit_module(
        module,
        name="digraph_alias_probe",
        outputs=outputs,
        extra_roots=exports,
    )
    assert emitted.complete, [item.format() for item in emitted.shortfalls]


def test_whole_object_dict_membership_is_source_linked_ssa_scan():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program
    from src.compiler.ssa_fortran_backend import emit_module

    source = """
class Store:
    def __init__(self):
        self.table = {}

    def has(self, key):
        return key in self.table

def run(key):
    return Store().has(key)
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"key": 1},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, outputs, exports = _class_surface_ssa_program(
        compilation, "dict_membership_probe"
    )
    has_name = "dict_membership_probe__has"
    calls = [
        instruction
        for block in module.functions[has_name].blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("ssa_sequence_operation") == "contains"
    ]
    assert len(calls) == 1
    assert calls[0].attributes["source_linked"] is True
    assert "ssa_sequence_2_contains" in module.functions
    assert any(
        instruction.op == "Ret" and instruction.args == [calls[0].res]
        for block in module.functions[has_name].blocks.values()
        for instruction in block.instrs
    )
    emitted = emit_module(
        module,
        name="dict_membership_probe",
        outputs=outputs,
        extra_roots=exports,
    )
    assert emitted.complete, [item.format() for item in emitted.shortfalls]


def test_constructed_record_arena_is_initialized_before_method_call():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program

    source = """
class Store:
    def __init__(self):
        self.table = {}

    def has(self, key):
        return key in self.table

def run(key):
    return Store().has(key)
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"key": 1},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, _outputs, _exports = _class_surface_ssa_program(
        compilation, "constructed_record_order"
    )
    run_name = "constructed_record_order__run"
    calls = [
        instruction
        for block in module.functions[run_name].blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
        and instruction.attributes.get("source_linked")
    ]
    records = tuple(module.call_table[run_name])
    assert [record.callee_name for record in records] == ["__init__", "has"]
    assert [
        (
            instruction.attributes.get("callee_reference"),
            instruction.attributes.get("plan_callsite_id"),
        )
        for instruction in calls
    ] == [
        (record.callee_reference, record.callsite_id)
        for record in records
    ]
    record = next(iter(module.record_tables[run_name].records.values()))
    storage_ids = record.fields[0].value_ids
    constructor_storage = tuple(
        int(source)
        for _formal, kind, source in records[0].frame_bindings
        if kind == "caller_storage" and int(source) in set(storage_ids)
    )
    assert constructor_storage
    assert set(constructor_storage).issubset(storage_ids)
    method_storage = tuple(value.id for value in calls[1].args[1:])
    assert method_storage
    assert set(method_storage).issubset(storage_ids)
    assert not any(
        item.resolution == "unresolved"
        for records in module.call_table.values()
        for item in records
    )


def test_conditional_constructor_call_is_the_carried_arm_producer():
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    source = """
class Box:
    def __init__(self, detached=False):
        self.detached = detached

def run(flag):
    box = None
    if flag:
        box = Box(detached=True)
    return box
"""
    policy = ExtractionContract(CONTRACT).with_program_abi({
        "bindings": [],
        "values": [{
            "function": "run", "parameter": "flag", "storage": "scalar",
            "dtype": "bool", "rank": 0, "python_type": "builtins.bool",
        }],
    })
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "run", name="conditional_constructor",
        extraction_contract=policy, progress=lambda _message: None,
    )
    function = module.functions[exports[0]]
    calls = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
        and instruction.attributes.get("plan_callsite_id") is not None
    ]
    carried = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Phi"
        and instruction.attributes.get("binding") == "conditional_carried"
    ]
    assert len(calls) == 1
    assert len(carried) == 1
    assert carried[0].args[0].id == calls[0].attributes["plan_callsite_id"]


def test_two_constructed_records_have_distinct_arenas_and_constructor_values():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program

    source = """
class Bucket:
    def __init__(self, value):
        self.items = []
        self.items.append(value)

def run(left, right):
    first = Bucket(left)
    second = Bucket(right)
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"left": 1, "right": 2},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, _outputs, _exports = _class_surface_ssa_program(
        compilation, "two_constructed_records"
    )
    run_name = "two_constructed_records__run"
    records = tuple(module.record_tables[run_name].records.values())
    assert len(records) == 2
    first_storage = records[0].fields[0].value_ids
    second_storage = records[1].fields[0].value_ids
    assert set(first_storage).isdisjoint(second_storage)
    constructor_records = [
        record
        for record in module.call_table[run_name]
        if record.callee_name == "__init__"
    ]
    assert len(constructor_records) == 2
    calls = [
        instruction
        for block in module.functions[run_name].blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
        and instruction.attributes.get("callee_reference")
        in {record.callee_reference for record in constructor_records}
        and instruction.attributes.get("plan_callsite_id")
        in {record.callsite_id for record in constructor_records}
    ]
    assert len(calls) == 2
    authored_values = {
        tuple(
            caller_id
            for caller_id, callee_id in record.argument_bindings
            if caller_id != record.callsite_id
        )
        for record in constructor_records
    }
    assert authored_values == {(1,), (2,)}
    storage_by_callsite = {
        record.callsite_id: {
            source_id
            for _callee_id, kind, source_id in record.frame_bindings
            if kind == "caller_storage"
        }
        for record in constructor_records
    }
    assert set(first_storage) <= storage_by_callsite[calls[0].attributes[
        "plan_callsite_id"
    ]]
    assert set(second_storage) <= storage_by_callsite[calls[1].attributes[
        "plan_callsite_id"
    ]]


def test_non_escaping_constructor_inside_loop_reuses_arena_in_loop_body():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program

    source = """
class Bucket:
    def __init__(self):
        self.items = []

def run(count):
    for index in range(count):
        bucket = Bucket()
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"count": 2},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, _outputs, _exports = _class_surface_ssa_program(
        compilation, "loop_constructor"
    )
    records = module.call_table["loop_constructor__run"]
    assert len(records) == 1
    record = records[0]
    assert record.callee_name == "__init__"
    assert record.enclosing_loop_ids
    assert record.resolution == "native_call"
    entry_calls = [
        instruction
        for instruction in module.functions[
            "loop_constructor__run"
        ].blocks["entry"].instrs
        if instruction.op == "Call"
    ]
    assert not entry_calls
    body_calls = [
        instruction
        for instruction in module.functions[
            "loop_constructor__run"
        ].blocks["loop_body"].instrs
        if instruction.op == "Call"
        and instruction.attributes.get("callee")
        == "loop_constructor____init__"
    ]
    assert len(body_calls) == 1
    assert not any(
        instruction.op == "Call"
        and instruction.attributes.get("callee")
        == "loop_constructor____init__"
        for name, block in module.functions[
            "loop_constructor__run"
        ].blocks.items()
        if name != "loop_body"
        for instruction in block.instrs
    )


def test_escaping_constructor_inside_loop_uses_child_table_instance_pool():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program

    source = """
class Bucket:
    def __init__(self):
        self.items = []

def run(count):
    buckets = []
    for index in range(count):
        buckets.append(Bucket())
    return buckets
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"count": 2},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, outputs, exports = _class_surface_ssa_program(
        compilation, "escaping_loop_constructor"
    )
    constructors = [
        record
        for record in module.call_table["escaping_loop_constructor__run"]
        if record.callee_name == "__init__"
    ]
    assert len(constructors) == 1
    assert constructors[0].resolution == "native_call"
    assert constructors[0].decomposition is None
    destination = module.sequence_tables[
        "escaping_loop_constructor__run"
    ].by_id(3)
    assert destination.child_table_pool is not None
    assert destination.child_table_pool.handle_column == 0
    body = module.functions[
        "escaping_loop_constructor__run"
    ].blocks["loop_body"]
    constructor_index = next(
        index for index, instruction in enumerate(body.instrs)
        if instruction.op == "Call"
        and instruction.attributes.get("plan_callsite_id")
        == constructors[0].callsite_id
        and instruction.attributes.get("callee_reference")
        == constructors[0].callee_reference
    )
    append_index = next(
        index for index, instruction in enumerate(body.instrs)
        if instruction.attributes.get("ssa_sequence_operation") == "append"
        and instruction.attributes.get("sequence_id") == 3
    )
    assert constructor_index < append_index
    append = next(
        instruction for instruction in body.instrs
        if instruction.attributes.get("ssa_sequence_operation") == "append"
    )
    induction = next(
        instruction.res
        for instruction in module.functions[
            "escaping_loop_constructor__run"
        ].blocks["loop_header"].instrs
        if instruction.op == "Phi"
    )
    assert append.args[-1] == induction
    from src.compiler.ssa_fortran_backend import emit_module

    emitted = emit_module(
        module,
        name="escaping_loop_constructor",
        outputs=outputs,
        extra_roots=exports,
    )
    assert emitted.complete, [item.format() for item in emitted.shortfalls]


def test_multi_field_loop_record_uses_grouped_distinct_sequence_pools():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program

    source = """
class Pair:
    def __init__(self):
        self.left = []
        self.right = []

def run(count):
    out = []
    for index in range(count):
        out.append(Pair())
    return out
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"count": 2},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, outputs, exports = _class_surface_ssa_program(
        compilation, "multi_field_loop_record"
    )
    record = next(iter(module.record_tables[
        "multi_field_loop_record__run"
    ].records.values()))
    fields = {field.name: field for field in record.fields}
    assert fields["left"].storage_identity == "Pair.left"
    assert fields["right"].storage_identity == "Pair.right"
    assert set(fields["left"].value_ids).isdisjoint(
        fields["right"].value_ids
    )
    assert record.instance_pool is not None
    pools = {
        field.storage_identity: field.sequence_pool
        for field in record.instance_pool.fields
    }
    assert set(pools) == {"Pair.left", "Pair.right"}
    assert set(pools["Pair.left"].column_value_ids).isdisjoint(
        pools["Pair.right"].column_value_ids
    )
    constructor = next(
        item
        for item in module.call_table["multi_field_loop_record__run"]
        if item.callee_name == "__init__"
    )
    assert constructor.resolution == "native_call"
    assert constructor.decomposition is None
    from src.compiler.ssa_fortran_backend import emit_module

    emitted = emit_module(
        module,
        name="multi_field_loop_record",
        outputs=outputs,
        extra_roots=exports,
    )
    assert emitted.complete, [item.format() for item in emitted.shortfalls]


def test_mixed_scalar_sequence_loop_record_uses_one_handle_without_id_alias():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program
    from src.compiler.ssa_fortran_backend import emit_module

    source = """
class Mixed:
    def __init__(self, value):
        self.value = value
        self.items = []

def run(count):
    out = []
    for index in range(count):
        out.append(Mixed(index))
    return out
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"count": 2},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, outputs, exports = _class_surface_ssa_program(
        compilation, "mixed_loop_record"
    )
    function = module.functions["mixed_loop_record__run"]
    assert len({value.id for value in function.args}) == len(function.args)
    record = next(iter(module.record_tables[
        "mixed_loop_record__run"
    ].records.values()))
    pool_fields = {
        field.storage_identity: field
        for field in record.instance_pool.fields
    }
    assert pool_fields["Mixed.items"].sequence_pool is not None
    assert pool_fields["Mixed.value"].scalar_value_id is not None
    body = function.blocks["loop_body"]
    assert any(
        instruction.attributes.get("binding")
        == "record_instance_pool_scalar"
        for instruction in body.instrs
    )
    emitted = emit_module(
        module,
        name="mixed_loop_record",
        outputs=outputs,
        extra_roots=exports,
    )
    assert emitted.complete, [item.format() for item in emitted.shortfalls]


def test_nested_loop_record_recursively_pools_leaf_storage():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_fortran_backend import emit_module
    from src.transmogrifier.ssa import SSARecordFieldStorage

    source = """
class Inner:
    def __init__(self):
        self.items = []

class Outer:
    def __init__(self):
        self.inner = Inner()

def run(count):
    out = []
    for index in range(count):
        out.append(Outer())
    return out
"""
    module, outputs, exports = lower_ast_source_to_ssa(
        source,
        "run",
        name="nested_loop_record",
        extraction_contract=CONTRACT,
    )
    records = module.record_tables["nested_loop_record__run"].records
    outer = next(record for record in records.values()
                 if record.identity == "Outer")
    inner = records[outer.fields[0].record_id]
    assert outer.fields[0].storage is SSARecordFieldStorage.RECORD
    assert outer.fields[0].value_ids == ()
    assert inner.identity == "Inner"
    assert inner.fields[0].storage is SSARecordFieldStorage.SEQUENCE
    assert outer.instance_pool is not None
    assert [field.storage_identity for field in outer.instance_pool.fields] == [
        "Inner.items"
    ]
    calls = {
        (caller, item.callee_symbol): item
        for caller, items in module.call_table.items()
        for item in items
    }
    assert calls[(
        "nested_loop_record__run",
        "nested_loop_record__Outer____init__",
    )].resolution == "native_call"
    assert calls[(
        "nested_loop_record__Outer____init__",
        "nested_loop_record__Inner____init__",
    )].resolution == "native_call"
    emitted = emit_module(
        module,
        name="nested_loop_record",
        outputs=outputs,
        extra_roots=exports,
    )
    assert emitted.complete, [item.format() for item in emitted.shortfalls]


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="no Fortran compiler installed",
)
def test_compiled_whole_object_dict_membership_scans_caller_record(tmp_path):
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program
    from src.compiler.ssa_fortran_backend import emit_module

    source = """
class Store:
    def __init__(self):
        self.table = {}

    def has(self, key):
        return key in self.table

def run(key):
    return Store().has(key)
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"key": 1.0},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, outputs, exports = _class_surface_ssa_program(
        compilation, "native_dict_membership"
    )
    emitted = emit_module(
        module,
        name="native_dict_membership",
        outputs=outputs,
        extra_roots=exports,
    )
    library_path = compile_module(
        emitted, directory=Path(tmp_path).resolve(), standalone=False
    )
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(Path(fortran_compiler()).resolve().parent))
    library = ctypes.CDLL(str(library_path))
    function = library.native_dict_membership__has
    double_pointer = ctypes.POINTER(ctypes.c_double)
    int_pointer = ctypes.POINTER(ctypes.c_int32)
    bool_pointer = ctypes.POINTER(ctypes.c_bool)
    function.argtypes = [
        ctypes.c_int32,
        double_pointer,
        double_pointer,
        int_pointer,
        ctypes.c_int32,
        int_pointer,
        ctypes.c_double,
        bool_pointer,
    ]
    keys = np.asarray([1.0, 3.0, 7.0, 0.0], dtype=np.float64)
    values = np.asarray([10.0, 30.0, 70.0, 0.0], dtype=np.float64)
    length = np.asarray([3], dtype=np.int32)
    status = np.asarray([0], dtype=np.int32)
    result = np.asarray([False], dtype=np.bool_)

    def contains(query):
        result[0] = False
        function(
            4,
            keys.ctypes.data_as(double_pointer),
            values.ctypes.data_as(double_pointer),
            length.ctypes.data_as(int_pointer),
            4,
            status.ctypes.data_as(int_pointer),
            query,
            result.ctypes.data_as(bool_pointer),
        )
        return bool(result[0])

    assert contains(1.0)
    assert contains(3.0)
    assert not contains(2.0)
    assert contains(7.0)


def test_whole_object_table_lookup_and_store_are_key_search_helpers():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program

    source = """
class Store:
    def __init__(self):
        self.table = {}

    def lookup(self, key):
        return self.table[key]

    def store(self, key, value):
        self.table[key] = value
        return value

def run(key, value):
    store = Store()
    store.store(key, value)
    return store.lookup(key)
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"key": 1.0, "value": 2.0},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, _outputs, _exports = _class_surface_ssa_program(
        compilation, "table_key_search"
    )
    lookup = module.functions["table_key_search__lookup"]
    store = module.functions["table_key_search__store"]
    assert any(
        instruction.attributes.get("ssa_sequence_operation") == "lookup"
        for block in lookup.blocks.values()
        for instruction in block.instrs
    )
    assert any(
        instruction.attributes.get("ssa_sequence_operation") == "table_store"
        for block in store.blocks.values()
        for instruction in block.instrs
    )
    assert not any(
        instruction.op in {"Indexed", "IndexedStore"}
        for function in (lookup, store)
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_whole_object_table_get_consumed_by_control_has_a_lookup_producer():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program

    source = """
class Store:
    def __init__(self):
        self.table = {}

    def choose(self, key, alternate):
        primary = self.table.get(key)
        secondary = self.table.get(alternate)
        value = primary or secondary
        if value is not None:
            return value
        return 0.0

def run(key, alternate):
    return Store().choose(key, alternate)
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"key": 1.0, "alternate": 2.0},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, _outputs, _exports = _class_surface_ssa_program(
        compilation, "table_get_control"
    )
    choose = next(
        function for name, function in module.functions.items()
        if name.startswith("table_get_control__choose")
    )
    lookups = [
        instruction
        for block in choose.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("ssa_sequence_operation") == "lookup"
    ]
    assert len(lookups) == 2
    argument_ids = {int(argument.id) for argument in choose.args}
    assert not {
        int(instruction.res.id) for instruction in lookups
    }.intersection(argument_ids)


def test_whole_object_if_assignment_lowers_to_conditional_phi_merge():
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    source = """
def choose(flags, mask, add):
    if add & mask:
        flags &= ~mask
    return flags | add
"""
    policy = ExtractionContract(CONTRACT).with_program_abi({
        'bindings': [], 'values': [{'function': 'choose', 'parameter': parameter,
            'storage': 'scalar', 'dtype': 'int64', 'rank': 0, 'python_type': 'builtins.int'}
            for parameter in ('flags', 'mask', 'add')]})
    # The deprecated numerical precompile entry no longer owns complete
    # source/control lowering. Exercise the sanctioned complete-program API.
    module, _outputs, exports = lower_ast_source_to_ssa(source, 'choose',
        name='conditional_merge', extraction_contract=policy, progress=lambda _: None)
    function = module.functions[exports[0]]
    instructions = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
    ]
    conditional = next(
        instruction for instruction in instructions
        if instruction.op == "CondBr"
    )
    merged = next(
        instruction for instruction in instructions
        if instruction.op == "Phi"
        and instruction.attributes.get("binding") == "conditional_carried"
    )
    assert len(conditional.args) == 1
    # The authored bitwise expression stays int64; the backend tests nonzero.
    assert conditional.args[0].dtype == 'int64'
    parameters = dict(function.metadata['parameter_names'])
    assert merged.args[1].id == parameters['flags']
    assert merged.args[0].id != merged.args[1].id
    assert any(
        instruction.op == "Call" and merged.res.id in [value.id for value in instruction.args]
        for instruction in instructions
    )


def test_nested_if_threads_inner_phi_into_outer_phi():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    module, outputs, _exports = lower_ast_source_to_ssa(
        "def nested(x, outer, inner):\n"
        "    value = x\n"
        "    if outer:\n"
        "        value = x + 1.0\n"
        "        if inner:\n"
        "            value = value * 2.0\n"
        "    return value\n",
        "nested",
        name="nested_conditional",
        extraction_contract=CONTRACT,
    )
    function = module.functions["nested_conditional__nested"]
    phis = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Phi"
        and instruction.attributes.get("binding") == "conditional_carried"
    ]

    assert len(phis) == 2
    inner, outer = sorted(phis, key=lambda instruction: instruction.res.id)
    assert outer.args[0].id == inner.res.id
    assert outputs[function.name] == (outer.res,)
    assert not function.metadata.get("structural_output_shortfalls")


def test_outer_if_threads_inner_only_assignment_phi():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    module, outputs, _exports = lower_ast_source_to_ssa(
        "def nested(x, outer, inner):\n"
        "    value = x\n"
        "    if outer:\n"
        "        if inner:\n"
        "            value = x + 1.0\n"
        "    return value\n",
        "nested",
        name="inner_only_conditional",
        extraction_contract=CONTRACT,
    )
    function = module.functions["inner_only_conditional__nested"]
    phis = [
        (block.name, instruction)
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Phi"
        and instruction.attributes.get("binding") == "conditional_carried"
    ]

    assert len(phis) == 2
    inner = next(
        instruction for block_name, instruction in phis
        if block_name.startswith("if_merge.1")
    )
    outer = next(
        instruction for block_name, instruction in phis
        if block_name == "if_merge"
    )
    assert outer.args[0] is inner.res
    assert outputs[function.name] == (outer.res,)


def test_iterable_loop_target_is_accounted_as_coordinator_lowered():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    module, _outputs, _exports = lower_ast_source_to_ssa(
        "def total(values):\n"
        "    result = 0\n"
        "    for value in values:\n"
        "        result += value\n"
        "    return result\n",
        "total",
        name="iterable_target_accounting",
        extraction_contract=CONTRACT,
    )
    function = module.functions["iterable_target_accounting__total"]
    iterable_targets = {
        int(instruction.res.id)
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.res is not None
        and instruction.op == "Load"
        and instruction.attributes.get("binding") in {
            "iterable", "projected_iterable", "static_iterable",
            "closure_iterable",
        }
    }

    assert iterable_targets
    assert iterable_targets.issubset(set(
        map(int, function.metadata["lowered_source_value_ids"])
    ))


def test_annotated_string_sequence_is_a_typed_token_arena():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_fortran_backend import emit_module

    module, outputs, exports = lower_ast_source_to_ssa(
        "from typing import Sequence\n"
        "def count_x(values: Sequence[str]) -> int:\n"
        "    total = 0\n"
        "    for value in values:\n"
        "        if value == 'x':\n"
        "            total += 1\n"
        "    return total\n",
        "count_x",
        name="annotated_string_sequence",
        extraction_contract=CONTRACT,
    )
    function = module.functions["annotated_string_sequence__count_x"]
    parameter_ids = dict(function.metadata["parameter_names"])
    sequence_id = int(parameter_ids["values"])
    descriptor = module.sequence_tables[function.name].sequences[sequence_id]

    assert descriptor.column_dtypes == ("int64",)
    assert descriptor.writable is False
    emitted = emit_module(
        module,
        name="annotated_string_sequence",
        outputs=outputs,
        extra_roots=exports,
    )
    assert emitted.complete, [item.format() for item in emitted.shortfalls]


def test_sequence_of_authored_records_projects_fields_inside_loop():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.project_compilation_product import (
        _unexplained_root_argument_ids,
    )

    module, _outputs, _exports = lower_ast_source_to_ssa(
        "from dataclasses import dataclass\n"
        "from typing import Sequence\n"
        "@dataclass\n"
        "class Row:\n"
        "    kind: str\n"
        "    value: int\n"
        "def total(rows: Sequence[Row]) -> int:\n"
        "    result = 0\n"
        "    for row in rows:\n"
        "        if row.kind == 'keep':\n"
        "            result += row.value\n"
        "    return result\n",
        "total",
        name="record_row_projection",
        extraction_contract=CONTRACT,
    )
    function = module.functions["record_row_projection__total"]

    assert _unexplained_root_argument_ids(function) == ()
    projected_fields = {
        field_name
        for _value_id, field_name, _dtype
        in function.metadata["record_sequence_projection_fields"]
    }
    assert projected_fields == {"kind", "value"}


def test_qualified_sequence_of_authored_records_projects_fields_inside_loop():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.project_compilation_product import (
        _unexplained_root_argument_ids,
    )

    # Issue c2a20f27 (b): ``typing.Sequence[Row]`` carries the same element
    # contract as ``from typing import Sequence``.
    module, _outputs, _exports = lower_ast_source_to_ssa(
        "from dataclasses import dataclass\n"
        "import typing\n"
        "@dataclass\n"
        "class Row:\n"
        "    kind: str\n"
        "    value: int\n"
        "def total(rows: typing.Sequence[Row]) -> int:\n"
        "    result = 0\n"
        "    for row in rows:\n"
        "        if row.kind == 'keep':\n"
        "            result += row.value\n"
        "    return result\n",
        "total",
        name="qualified_record_row_projection",
        extraction_contract=CONTRACT,
    )
    function = module.functions["qualified_record_row_projection__total"]

    assert _unexplained_root_argument_ids(function) == ()
    projected_fields = {
        field_name
        for _value_id, field_name, _dtype
        in function.metadata["record_sequence_projection_fields"]
    }
    assert projected_fields == {"kind", "value"}


def test_dotted_import_sequence_of_authored_records_projects_fields():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.project_compilation_product import (
        _unexplained_root_argument_ids,
    )

    # Issue fe9ac0db: ``import collections.abc`` binds ``collections`` (the
    # top package), so ``collections.abc.Sequence[Row]`` resolves the same
    # element contract as ``typing.Sequence[Row]``.
    module, _outputs, _exports = lower_ast_source_to_ssa(
        "from dataclasses import dataclass\n"
        "import collections.abc\n"
        "@dataclass\n"
        "class Row:\n"
        "    kind: str\n"
        "    value: int\n"
        "def total(rows: collections.abc.Sequence[Row]) -> int:\n"
        "    result = 0\n"
        "    for row in rows:\n"
        "        if row.kind == 'keep':\n"
        "            result += row.value\n"
        "    return result\n",
        "total",
        name="dotted_import_record_row_projection",
        extraction_contract=CONTRACT,
    )
    function = module.functions["dotted_import_record_row_projection__total"]

    assert _unexplained_root_argument_ids(function) == ()
    projected_fields = {
        field_name
        for _value_id, field_name, _dtype
        in function.metadata["record_sequence_projection_fields"]
    }
    assert projected_fields == {"kind", "value"}


def test_aliased_dotted_import_sequence_of_authored_records_projects_fields():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.project_compilation_product import (
        _unexplained_root_argument_ids,
    )

    # Control for issue fe9ac0db: ``import collections.abc as collections``
    # binds the submodule even though its local name equals the package
    # name, so ``collections.Sequence[Row]`` must still resolve.
    module, _outputs, _exports = lower_ast_source_to_ssa(
        "from dataclasses import dataclass\n"
        "import collections.abc as collections\n"
        "@dataclass\n"
        "class Row:\n"
        "    kind: str\n"
        "    value: int\n"
        "def total(rows: collections.Sequence[Row]) -> int:\n"
        "    result = 0\n"
        "    for row in rows:\n"
        "        if row.kind == 'keep':\n"
        "            result += row.value\n"
        "    return result\n",
        "total",
        name="aliased_dotted_import_record_row_projection",
        extraction_contract=CONTRACT,
    )
    function = module.functions[
        "aliased_dotted_import_record_row_projection__total"
    ]

    assert _unexplained_root_argument_ids(function) == ()
    projected_fields = {
        field_name
        for _value_id, field_name, _dtype
        in function.metadata["record_sequence_projection_fields"]
    }
    assert projected_fields == {"kind", "value"}


def test_qualified_iterator_of_authored_records_is_refused():
    import pytest

    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    # Issue c2a20f27 (b) control: the qualified lookup resolves
    # ``typing.Iterator`` too, but only ``Sequence`` publishes the row
    # element class, so the loop's accumulation stays unsettled and is
    # refused.  The match pins that refusal to the Add in ``total``
    # (measured: "region value 7 (Add in function 'total') has no settled
    # dtype"), leaving the SSA value id free.
    with pytest.raises(
        ValueError,
        match=r"\(Add in function 'total'\) has no settled dtype",
    ):
        lower_ast_source_to_ssa(
            "from dataclasses import dataclass\n"
            "import typing\n"
            "@dataclass\n"
            "class Row:\n"
            "    kind: str\n"
            "    value: int\n"
            "def total(rows: typing.Iterator[Row]) -> int:\n"
            "    result = 0\n"
            "    for row in rows:\n"
            "        if row.kind == 'keep':\n"
            "            result += row.value\n"
            "    return result\n",
            "total",
            name="qualified_record_iterator_refusal",
            extraction_contract=CONTRACT,
        )


def test_filtered_authored_record_sequence_keeps_row_provenance():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.identity_concordance import CorrelationTable
    from src.compiler.project_compilation_product import (
        _unexplained_root_argument_ids,
    )

    module, _outputs, _exports = lower_ast_source_to_ssa(
        "from dataclasses import dataclass\n"
        "from typing import Sequence\n"
        "@dataclass\n"
        "class Row:\n"
        "    kind: str\n"
        "    value: int\n"
        "def total(rows: Sequence[Row]) -> int:\n"
        "    selected = [row for row in rows if row.kind == 'keep']\n"
        "    result = 0\n"
        "    for row in selected:\n"
        "        result += row.value\n"
        "    return result\n",
        "total",
        name="filtered_record_row_projection",
        extraction_contract=CONTRACT,
    )
    function = module.functions["filtered_record_row_projection__total"]
    unexplained = _unexplained_root_argument_ids(function)
    definitions = {
        int(instruction.res.id)
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.res is not None
    }
    projected_fields = {
        int(value_id): field_name
        for value_id, field_name, _dtype
        in function.metadata["record_sequence_projection_fields"]
    }

    # A ``str`` field is a borrowed span (dc1096f8): its value is a selected
    # row view whose producers name the projected id, not a scalar result.
    span_fields = {
        int(binding[1])
        for binding in function.metadata["record_sequence_projection_bindings"]
        if isinstance(binding[3], tuple) and binding[3][0] == "record_span"
    }
    span_views = {
        int(instruction.attributes["source_value_id"])
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("binding") == "selected_child_row_view"
    }
    # The filter predicate is the fixture's only sequence equality; it must
    # consume the projected ``kind`` span, not some other valid span.
    sequence_equals = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("ssa_sequence_operation") == "equal"
    ]

    assert set(projected_fields.values()) == {"kind", "value"}
    assert {projected_fields[value_id] for value_id in span_fields} == {"kind"}
    (kind_id,) = span_fields
    assert span_fields.issubset(span_views)
    assert len(sequence_equals) == 1
    assert int(sequence_equals[0].attributes["left_sequence_id"]) == kind_id
    assert (set(projected_fields) - span_fields).issubset(definitions)
    assert not set(projected_fields).intersection(unexplained)
    assert unexplained == ()
    assert CorrelationTable.build(module).findings(module) == []


def test_local_record_sequence_expands_linked_record_return_into_typed_row():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    module, _outputs, _exports = lower_ast_source_to_ssa(
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Row:\n"
        "    count: int\n"
        "    weight: float\n"
        "def make(value: int) -> Row:\n"
        "    return Row(value, float(value))\n"
        "def total(value: int) -> int:\n"
        "    rows: list[Row] = []\n"
        "    row = make(value)\n"
        "    rows.append(row)\n"
        "    first = rows[0]\n"
        "    return first.count\n",
        "total",
        name="local_record_sequence",
        extraction_contract=CONTRACT,
    )
    function = module.functions["local_record_sequence__total"]
    descriptor = next(iter(
        module.sequence_tables[function.name].sequences.values()
    ))
    append = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("ssa_sequence_operation") == "append"
    )
    row_id = int(append.attributes["ssa_record_row_expanded_from"])
    record = module.record_tables[function.name].records[row_id]
    physical_ids = tuple(
        int(value_id)
        for field in record.fields
        for value_id in field.value_ids
    )

    assert descriptor.column_dtypes == ("int64", "float64")
    assert append.attributes["ssa_record_row_identity"] == "Row"
    assert tuple(value.id for value in append.args[-2:]) == physical_ids
    assert tuple(value.dtype for value in append.args[-2:]) == (
        "int64", "float64",
    )
    assert function.metadata.get("unresolved_record_sequence_rows") is None


@pytest.mark.skip(reason="pointless: pursues the stdlib regex compiler (re._compile) through the source compiler; nothing outside the compiler bootstrap uses re")
def test_pursued_re_compile_uses_one_external_multikey_table_contract():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    contract = (
        Path(__file__).resolve().parents[1]
        / "extraction_contracts"
        / "program_extraction.yaml"
    )
    source = (
        "def entry(pattern, flags):\n"
        "    return compile_re(pattern, flags)\n"
    )
    module, outputs, exports = lower_ast_source_to_ssa(
        source,
        "entry",
        python_bindings={"compile_re": re._compile},
        name="re_compile_probe",
        extraction_contract=contract,
    )
    compile_function = module.functions["re_compile_probe___compile"]
    operations = [
        instruction.attributes.get("ssa_sequence_operation")
        for block in compile_function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("ssa_sequence_operation")
    ]
    assert "lookup" in operations
    assert "table_store" in operations
    assert "table_delete_first" in operations


def test_pursued_networkx_remove_node_emits_complete_nested_table_ssa():
    import networkx as nx

    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_fortran_backend import emit_module

    contract = (
        Path(__file__).resolve().parents[1]
        / "extraction_contracts"
        / "program_extraction.yaml"
    )
    source = (
        "def entry(graph, node):\n"
        "    return remove(graph, node)\n"
    )
    module, outputs, exports = lower_ast_source_to_ssa(
        source,
        "entry",
        python_bindings={"remove": nx.DiGraph.remove_node},
        name="networkx_remove_probe",
        extraction_contract=contract,
    )
    emitted = emit_module(
        module,
        name="networkx_remove_probe",
        outputs=outputs,
        extra_roots=exports,
    )

    assert emitted.complete, [item.format() for item in emitted.shortfalls]
    remove = module.functions["networkx_remove_probe__remove_node"]
    operations = [
        instruction.attributes.get("ssa_sequence_operation")
        for block in remove.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("ssa_sequence_operation")
    ]
    assert operations.count("child_table_delete") == 2
    assert operations.count("table_delete") == 3
    argument_ids = {int(argument.id) for argument in remove.args}
    record_value_ids = {
        int(value_id)
        for record in module.record_tables[remove.name].records.values()
        for field in record.fields
        for value_id in field.value_ids
    }
    nested_descriptors = [
        descriptor
        for descriptor in module.sequence_tables[remove.name].sequences.values()
        if descriptor.child_table_pool is not None
    ]
    assert nested_descriptors
    for descriptor in nested_descriptors:
        pool = descriptor.child_table_pool
        assert pool is not None
        pool_ids = {
            *map(int, pool.column_value_ids),
            int(pool.length_value_id),
            int(pool.capacity_value_id),
            int(pool.row_stride_value_id),
            *(
                (int(pool.status_value_id),)
                if pool.status_value_id is not None else ()
            ),
            *(
                (int(pool.live_flags_value_id),)
                if pool.live_flags_value_id is not None else ()
            ),
        }
        assert pool_ids <= argument_ids
        assert pool_ids <= record_value_ids


def test_pursued_re_compile_closure_emits_complete_fortran_ssa():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_fortran_backend import emit_module

    contract = (
        Path(__file__).resolve().parents[1]
        / "extraction_contracts"
        / "program_extraction.yaml"
    )
    source = (
        "def entry(pattern, flags):\n"
        "    return compile_re(pattern, flags)\n"
    )
    module, outputs, exports = lower_ast_source_to_ssa(
        source,
        "entry",
        python_bindings={"compile_re": re._compile},
        name="re_compile_probe",
        extraction_contract=contract,
    )
    emitted = emit_module(
        module,
        name="re_compile_probe",
        outputs=outputs,
        extra_roots=exports,
    )

    assert emitted.complete, [item.format() for item in emitted.shortfalls]
    assert len(module.functions) >= 100
    compile_function = module.functions["re_compile_probe___compile"]
    operations = [
        instruction.attributes.get("ssa_sequence_operation")
        for block in compile_function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("ssa_sequence_operation")
    ]
    assert "lookup" in operations
    assert "table_store" in operations
    assert "table_delete_first" in operations
    assert any(
        instruction.attributes.get("ssa_sequence_operation") == "fill"
        for function in module.functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
    )
    assert any(
        instruction.attributes.get("ssa_sequence_operation") == "append_slice"
        for function in module.functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_whole_object_table_delete_is_source_linked_tombstone_helper():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program

    source = """
class Store:
    def __init__(self):
        self.table = {}

    def delete(self, key):
        del self.table[key]

def run(key):
    Store().delete(key)
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"key": 1.0},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, _outputs, _exports = _class_surface_ssa_program(
        compilation, "table_delete"
    )
    function = module.functions["table_delete__delete"]
    calls = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.attributes.get("ssa_sequence_operation") == "table_delete"
    ]
    assert len(calls) == 1
    descriptor = module.sequence_tables[function.name].by_id(
        calls[0].attributes["sequence_id"]
    )
    assert descriptor.live_flags_value_id is not None
    assert calls[0].attributes["source_linked"] is True
    assert not any(
        instruction.op in {"delitem", "IndexedStore"}
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_loop_indexed_table_lookup_stays_inside_retained_loop_body():
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program

    source = """
class Store:
    def __init__(self):
        self.table = {}

    def values_for(self, keys):
        for key in keys:
            value = self.table[key]

def run(keys):
    Store().values_for(keys)
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"keys": [1.0, 2.0]},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, _outputs, _exports = _class_surface_ssa_program(
        compilation, "loop_table_lookup"
    )
    function = module.functions["loop_table_lookup__values_for"]
    lookup_blocks = [
        block.name
        for block in function.blocks.values()
        if any(
            instruction.attributes.get("ssa_sequence_operation") == "lookup"
            for instruction in block.instrs
        )
    ]
    assert lookup_blocks == ["loop_body"]


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="no Fortran compiler installed",
)
def test_compiled_table_lookup_store_and_delete_share_caller_record(tmp_path):
    from src.common.tensors.accelerator_backends.aot_compile import (
        compile_ast_aot,
    )
    from src.compiler.fortran_c_shell import _class_surface_ssa_program
    from src.compiler.ssa_fortran_backend import emit_module

    source = """
class Store:
    def __init__(self):
        self.table = {}

    def lookup(self, key):
        return self.table[key]

    def store(self, key, value):
        self.table[key] = value
        return value

    def delete(self, key):
        del self.table[key]

def run(key, value):
    return value
"""
    compilation = compile_ast_aot(
        source,
        "run",
        {"key": 1.0, "value": 2.0},
        precompile_only=True,
        bake_mode="whole_program",
        require_planned_shells=True,
        project_captured_hierarchy=False,
    )
    module, outputs, exports = _class_surface_ssa_program(
        compilation, "native_table_record"
    )
    emitted = emit_module(
        module,
        name="native_table_record",
        outputs=outputs,
        extra_roots=exports,
    )
    library_path = compile_module(
        emitted, directory=Path(tmp_path).resolve(), standalone=False
    )
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(Path(fortran_compiler()).resolve().parent))
    library = ctypes.CDLL(str(library_path))
    lookup = library.native_table_record__lookup
    store = library.native_table_record__store
    delete = library.native_table_record__delete
    double_pointer = ctypes.POINTER(ctypes.c_double)
    int_pointer = ctypes.POINTER(ctypes.c_int32)
    bool_pointer = ctypes.POINTER(ctypes.c_bool)
    lookup.argtypes = [
        ctypes.c_int32, double_pointer, double_pointer, int_pointer,
        ctypes.c_int32, int_pointer, bool_pointer, ctypes.c_double, double_pointer,
    ]
    store.argtypes = [
        ctypes.c_int32, double_pointer, double_pointer, int_pointer,
        ctypes.c_int32, int_pointer, bool_pointer, ctypes.c_double, double_pointer,
    ]
    delete.argtypes = [
        ctypes.c_int32, double_pointer, double_pointer, int_pointer,
        ctypes.c_int32, int_pointer, bool_pointer, ctypes.c_double,
    ]
    keys = np.asarray([1.0, 3.0, 0.0, 0.0], dtype=np.float64)
    values = np.asarray([10.0, 30.0, 0.0, 0.0], dtype=np.float64)
    length = np.asarray([2], dtype=np.int32)
    status = np.asarray([0], dtype=np.int32)
    live = np.asarray([True, True, False, False], dtype=np.bool_)
    scalar = np.asarray([0.0], dtype=np.float64)

    def invoke_store(key, value):
        scalar[0] = value
        store(
            4, keys.ctypes.data_as(double_pointer),
            values.ctypes.data_as(double_pointer),
            length.ctypes.data_as(int_pointer), 4,
            status.ctypes.data_as(int_pointer),
            live.ctypes.data_as(bool_pointer), key,
            scalar.ctypes.data_as(double_pointer),
        )

    def invoke_lookup(key):
        scalar[0] = -1.0
        lookup(
            4, keys.ctypes.data_as(double_pointer),
            values.ctypes.data_as(double_pointer),
            length.ctypes.data_as(int_pointer), 4,
            status.ctypes.data_as(int_pointer),
            live.ctypes.data_as(bool_pointer), key,
            scalar.ctypes.data_as(double_pointer),
        )
        return float(scalar[0]), int(status[0])

    def invoke_delete(key):
        delete(
            4, keys.ctypes.data_as(double_pointer),
            values.ctypes.data_as(double_pointer),
            length.ctypes.data_as(int_pointer), 4,
            status.ctypes.data_as(int_pointer),
            live.ctypes.data_as(bool_pointer), key,
        )

    invoke_store(3.0, 33.0)
    assert (values[1], length[0], status[0]) == (33.0, 2, 3)
    invoke_store(7.0, 70.0)
    assert (keys[2], values[2], length[0], status[0]) == (7.0, 70.0, 3, 1)
    assert invoke_lookup(7.0) == (70.0, 1)
    assert invoke_lookup(2.0) == (0.0, 0)
    invoke_delete(3.0)
    assert status[0] == 4
    assert not live[1]
    assert invoke_lookup(3.0) == (0.0, 0)
    length[0] = 4
    invoke_store(9.0, 90.0)
    assert status[0] == 2
    assert 9.0 not in keys


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="no Fortran compiler installed",
)
def test_ast_c_shell_resolves_and_rotates_dotted_object_arenas(tmp_path):
    artifact = compile_ast_fortran_c_shell(
        "def frame(state):\n"
        "    state.values += 1.0\n"
        "    return state.values\n",
        "frame",
        {"state": _ArenaState()},
        tmp_path,
        output_names=("values_out",),
        state_feedback={"state.values": "values_out"},
    )

    payload = json.loads(artifact.run(frames=2).stdout)

    assert payload["outputs"]["values_out"] == {
        "first": 2.0,
        "sum": 14.0,
    }


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="no Fortran compiler installed",
)
def test_ast_c_shell_uses_captured_early_return_identity(tmp_path):
    artifact = compile_ast_fortran_c_shell(
        "def restore(value, ref):\n"
        "    if isinstance(ref, AbstractTensor):\n"
        "        return value\n"
        "    return float(value.item())\n"
        "\n"
        "def frame(dt):\n"
        "    return restore(dt * 2.0, dt)\n",
        "frame",
        {"dt": np.asarray([0.05], dtype=np.float64)},
        tmp_path,
        python_bindings={"AbstractTensor": AbstractTensor},
        output_names=("value_out",),
    )

    payload = json.loads(artifact.run().stdout)

    assert payload["outputs"]["value_out"] == {
        "first": pytest.approx(0.1),
        "sum": pytest.approx(0.1),
    }
    assert "source_name: dt" in artifact.api_path.read_text(encoding="utf-8")


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="no Fortran compiler installed",
)
def test_generated_c_shell_launches_fortran_and_applies_feedback(tmp_path):
    source = """
module affine_fortran
  use, intrinsic :: iso_c_binding
  implicit none
contains
  subroutine affine(extent_4, x, y) bind(C, name="affine")
    integer(c_int), value :: extent_4
    real(c_double), intent(in) :: x(extent_4)
    real(c_double), intent(out) :: y(extent_4)
    y = x * 2.0_c_double + 1.0_c_double
  end subroutine affine
end module affine_fortran
"""
    api = CompiledProgramAPI(
        module="affine_fortran",
        language="fortran",
        entry="affine",
        entry_points=(EntryPoint(
            name="affine",
            symbol="affine",
            kind="numerical",
            parameters=(
                Parameter(
                    "extent_4", "extent", "int32", "int32_t",
                    "c_int32", "value",
                ),
                Parameter(
                    "x", "input", "float64", "double", "c_double",
                    "reference", (4,), "extent_4", "x",
                ),
                Parameter(
                    "y", "output", "float64", "double", "c_double",
                    "reference", (4,), "extent_4", "y",
                ),
            ),
        ),),
    )
    module = FortranModule("affine_fortran", source, api=api)

    artifact = compile_fortran_module_c_shell(
        module,
        {"x": np.arange(1.0, 9.0)},
        tmp_path,
        state_feedback={"x": "y"},
        extent_overrides={"extent_4": 8},
        name="affine_native",
    )
    payload = json.loads(artifact.run(frames=2).stdout)

    assert artifact.executable_path.is_file()
    assert artifact.final_outputs_path.is_file()
    assert payload["status"] == 1
    assert payload["frames"] == 2
    assert payload["outputs"]["y"] == {"first": 7.0, "sum": 168.0}
    assert payload["shell_ns_total"] > 0
    c_source = artifact.c_source_path.read_text(encoding="utf-8")
    assert "slots[0] = slots[1]" in c_source
    assert "memcpy(slots[0], slots[1]" not in c_source


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="no Fortran compiler installed",
)
def test_compiled_library_contract_records_selected_root_not_link_order(tmp_path):
    source = """
module linked_fortran
  use, intrinsic :: iso_c_binding
  implicit none
contains
  subroutine linked_helper() bind(C, name="linked_helper")
  end subroutine linked_helper
  subroutine authored_root() bind(C, name="authored_root")
  end subroutine authored_root
end module linked_fortran
"""
    entries = tuple(
        EntryPoint(name=name, symbol=name, kind="control", parameters=())
        for name in ("linked_helper", "authored_root")
    )
    module = FortranModule(
        "linked_fortran",
        source,
        api=CompiledProgramAPI(
            module="linked_fortran",
            language="fortran",
            entry="linked_helper",
            entry_points=entries,
        ),
    )

    artifact = compile_fortran_module_c_shell(
        module,
        {},
        tmp_path,
        entrypoint="authored_root",
        name="linked_native",
        library=True,
    )
    import yaml

    published = yaml.safe_load(artifact.api_path.read_text(encoding="utf-8"))

    assert artifact.entrypoint == "authored_root"
    assert published["entry"] == "authored_root"
    assert tuple(item["name"] for item in published["entry_points"]) == (
        "linked_helper",
        "authored_root",
    )
    assert published["metadata"]["packed_entrypoints"]["authored_root"] == {
        "schema": "turing.packed-pointer-array.v1",
        "symbol": "authored_root__packed",
        "parameter_count": 0,
    }
    assert "authored_root__packed" in artifact.c_source_path.read_text(
        encoding="utf-8"
    )
    # The ordinary typed ABI remains directly callable as advertised; the
    # packed pointer-array entry is an additional generic transport surface.
    import ctypes

    runtime_handles = []
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        for dependency in published.get("metadata", {}).get(
            "runtime_dependencies", ()
        ):
            parent = Path(str(dependency["path"])).resolve().parent
            runtime_handles.append(os.add_dll_directory(str(parent)))
    library = ctypes.CDLL(str(artifact.executable_path.resolve()))
    assert getattr(library, "authored_root") is not None
    assert getattr(library, "authored_root__packed") is not None
    # Keep Windows DLL search handles resident until after both lookups.
    assert runtime_handles or os.name != "nt"


@pytest.mark.skipif(
    os.name != "nt" or fortran_compiler() is None,
    reason="Windows long-path native build requires a Fortran compiler",
)
def test_compiled_library_uses_a_short_transient_working_directory(tmp_path):
    output = (
        tmp_path
        / ("version-" + "a" * 64)
        / ("unit-" + "b" * 80)
        / ("region-" + "c" * 80)
    )
    assert len(str(output.resolve())) > 260
    source = """
module long_path_fortran
  use, intrinsic :: iso_c_binding
  implicit none
contains
  subroutine authored_root() bind(C, name="authored_root")
  end subroutine authored_root
end module long_path_fortran
"""
    module = FortranModule(
        "long_path_fortran",
        source,
        api=CompiledProgramAPI(
            module="long_path_fortran",
            language="fortran",
            entry="authored_root",
            entry_points=(EntryPoint(
                name="authored_root",
                symbol="authored_root",
                kind="control",
                parameters=(),
            ),),
        ),
    )

    artifact = compile_fortran_module_c_shell(
        module,
        {},
        output,
        entrypoint="authored_root",
        name="long_path_native",
        library=True,
    )

    assert artifact.executable_path.is_file()


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="no Fortran compiler installed",
)
def test_generated_c_shell_preserves_all_extent_arguments_in_abi_order(tmp_path):
    source = """
module two_extent_fortran
  use, intrinsic :: iso_c_binding
  implicit none
contains
  subroutine copy_with_scalar_extent(extent_1, extent_4, x, y) &
      bind(C, name="copy_with_scalar_extent")
    integer(c_int), value :: extent_1
    integer(c_int), value :: extent_4
    real(c_double), intent(in) :: x(extent_4)
    real(c_double), intent(out) :: y(extent_4)
    y = x + real(extent_1, c_double)
  end subroutine copy_with_scalar_extent
end module two_extent_fortran
"""
    api = CompiledProgramAPI(
        module="two_extent_fortran",
        language="fortran",
        entry="copy_with_scalar_extent",
        entry_points=(EntryPoint(
            name="copy_with_scalar_extent",
            symbol="copy_with_scalar_extent",
            kind="control",
            parameters=(
                Parameter(
                    "extent_1", "extent", "int32", "int32_t",
                    "c_int32", "value",
                ),
                Parameter(
                    "extent_4", "extent", "int32", "int32_t",
                    "c_int32", "value",
                ),
                Parameter(
                    "x", "input", "float64", "double", "c_double",
                    "reference", (4,), "extent_4", "x",
                ),
                Parameter(
                    "y", "output", "float64", "double", "c_double",
                    "reference", (4,), "extent_4", "y",
                ),
            ),
        ),),
    )
    module = FortranModule("two_extent_fortran", source, api=api)

    artifact = compile_fortran_module_c_shell(
        module,
        {"x": np.arange(8.0)},
        tmp_path,
        extent_overrides={"extent_4": 8},
        name="two_extent_native",
    )
    payload = json.loads(artifact.run().stdout)

    assert "int32_t, int32_t, double *" in artifact.c_source_path.read_text()
    assert payload["outputs"]["y"] == {"first": 1.0, "sum": 36.0}


def test_c_shell_allocates_dynamic_rank_two_workspace_from_explicit_extents():
    parameters = (
        Parameter(
            "extent_dynamic_0_1", "extent", "int32", "int32_t",
            "c_int32", "value",
        ),
        Parameter(
            "extent_dynamic_0_2", "extent", "int32", "int32_t",
            "c_int32", "value",
        ),
        Parameter(
            "scratch", "workspace", "float64", "double", "c_double",
            "reference", source_name="callee.scratch",
            extents=("extent_dynamic_0_1", "extent_dynamic_0_2"),
        ),
    )
    module = FortranModule(
        "workspace_fortran",
        "",
        api=CompiledProgramAPI(
            "workspace_fortran", "fortran", "workspace",
            (EntryPoint("workspace", "workspace", "control", parameters),),
        ),
    )

    with pytest.raises(ValueError, match="require explicit positive"):
        emit_fortran_c_shell_source(module)

    source = emit_fortran_c_shell_source(
        module,
        extent_overrides={
            "extent_dynamic_0_1": 3,
            "extent_dynamic_0_2": 4,
        },
    )

    assert "slots[0] = calloc(12, sizeof(double));" in source
    assert "short initial state at callee.scratch" not in source


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="no Fortran compiler installed",
)
def test_c_shell_converts_multidimensional_row_major_arenas_at_boundary(tmp_path):
    source = """
module layout_fortran
  use, intrinsic :: iso_c_binding
  implicit none
contains
  subroutine alter_cell(extent_2, extent_3, x, y) bind(C, name="alter_cell")
    integer(c_int), value :: extent_2
    integer(c_int), value :: extent_3
    real(c_double), intent(in) :: x(extent_2, extent_3)
    real(c_double), intent(out) :: y(extent_2, extent_3)
    y = x
    y(1, 2) = y(1, 2) + 100.0_c_double
  end subroutine alter_cell
end module layout_fortran
"""
    parameters = (
        Parameter(
            "extent_2", "extent", "int32", "int32_t",
            "c_int32", "value",
        ),
        Parameter(
            "extent_3", "extent", "int32", "int32_t",
            "c_int32", "value",
        ),
        Parameter(
            "x", "input", "float64", "double", "c_double",
            "reference", (2, 3), "extent_2", "x",
        ),
        Parameter(
            "y", "output", "float64", "double", "c_double",
            "reference", (2, 3), "extent_2", "y",
        ),
    )
    module = FortranModule(
        "layout_fortran",
        source,
        api=CompiledProgramAPI(
            "layout_fortran", "fortran", "alter_cell",
            (EntryPoint(
                "alter_cell", "alter_cell", "control", parameters,
            ),),
        ),
    )
    values = np.arange(6.0).reshape(2, 3)

    artifact = compile_fortran_module_c_shell(
        module, {"x": values}, tmp_path, name="layout_native",
    )
    artifact.run()
    result = np.fromfile(artifact.final_outputs_path, dtype=np.float64)

    expected = values.copy()
    expected[0, 1] += 100.0
    np.testing.assert_array_equal(result.reshape(2, 3), expected)
    c_source = artifact.c_source_path.read_text(encoding="utf-8")
    assert "logical_index" in c_source


def test_generated_c_shell_uses_win32_rgb_blit_from_shared_io_contract():
    parameters = (
        Parameter(
            "extent_4", "extent", "int32", "int32_t", "c_int32", "value",
        ),
        *(
            Parameter(
                channel, "output", "float64", "double", "c_double",
                "reference", (4,), "extent_4", channel,
            )
            for channel in ("red", "green", "blue")
        ),
    )
    shell_io = {
        "requirements": {
            "requests": [{
                "capability": "display_double_buffer",
                "optional": False,
                "attributes": {
                    "pixel_format": "rgb_f64_planar",
                    "width": 2,
                    "height": 2,
                    "title": "Generated RGB",
                },
            }],
            "bindings": [
                {
                    "resource": f"display.{channel}",
                    "entry_point": "rgb",
                    "parameter": channel,
                }
                for channel in ("red", "green", "blue")
            ],
            "options": [],
        },
        "abi": {},
    }
    api = CompiledProgramAPI(
        module="rgb_fortran",
        language="fortran",
        entry="rgb",
        entry_points=(EntryPoint(
            name="rgb", symbol="rgb", kind="numerical",
            parameters=parameters,
        ),),
        metadata={"shell_io": shell_io},
    )
    module = FortranModule("rgb_fortran", "", api=api)

    source = emit_fortran_c_shell_source(
        module, extent_overrides={"extent_4": 4}
    )

    assert "StretchDIBits(" in source
    assert "CreateWindowExA(" in source
    assert "PeekMessageA(" in source
    assert "SDL" not in source
    assert "pygame" not in source
    assert "turing_display_present_layered(" in source
    assert "#include <stdbool.h>" in source


def test_generated_c_shell_uses_win32_rgba_blit_from_shared_io_contract():
    """A single alpha-blended layer: one NULL-free entry in every array."""

    parameters = (
        Parameter(
            "extent_4", "extent", "int32", "int32_t", "c_int32", "value",
        ),
        *(
            Parameter(
                channel, "output", "float64", "double", "c_double",
                "reference", (4,), "extent_4", channel,
            )
            for channel in ("red", "green", "blue", "alpha")
        ),
    )
    shell_io = {
        "requirements": {
            "requests": [{
                "capability": "display_double_buffer",
                "optional": False,
                "attributes": {
                    "pixel_format": "rgba_f64_planar",
                    "width": 2,
                    "height": 2,
                    "title": "Generated RGBA",
                },
            }],
            "bindings": [
                {
                    "resource": f"display.{channel}",
                    "entry_point": "rgba",
                    "parameter": channel,
                }
                for channel in ("red", "green", "blue", "alpha")
            ],
            "options": [],
        },
        "abi": {},
    }
    api = CompiledProgramAPI(
        module="rgba_fortran",
        language="fortran",
        entry="rgba",
        entry_points=(EntryPoint(
            name="rgba", symbol="rgba", kind="numerical",
            parameters=parameters,
        ),),
        metadata={"shell_io": shell_io},
    )
    module = FortranModule("rgba_fortran", "", api=api)

    source = emit_fortran_c_shell_source(
        module, extent_overrides={"extent_4": 4}
    )

    assert "turing_display_present_layered(" in source
    assert "turing_display_alpha_layers[1] = {" in source
    assert "NULL" not in re.search(
        r"turing_display_alpha_layers\[1\] = \{ (.*?) \};", source
    ).group(1)


def test_generated_c_shell_uses_win32_layered_blit_from_shared_io_contract():
    """Two layers: an opaque base (no alpha binding) under an alpha overlay."""

    def _channel_parameter(name):
        return Parameter(
            name, "output", "float64", "double", "c_double",
            "reference", (4,), "extent_4", name,
        )

    parameters = (
        Parameter(
            "extent_4", "extent", "int32", "int32_t", "c_int32", "value",
        ),
        _channel_parameter("base_r"), _channel_parameter("base_g"),
        _channel_parameter("base_b"),
        _channel_parameter("overlay_r"), _channel_parameter("overlay_g"),
        _channel_parameter("overlay_b"), _channel_parameter("overlay_a"),
    )
    layer_bindings = {
        0: {"red": "base_r", "green": "base_g", "blue": "base_b"},
        1: {
            "red": "overlay_r", "green": "overlay_g", "blue": "overlay_b",
            "alpha": "overlay_a",
        },
    }
    shell_io = {
        "requirements": {
            "requests": [{
                "capability": "display_double_buffer",
                "optional": False,
                "attributes": {
                    "pixel_format": "rgba_f64_planar_layered",
                    "layer_count": 2,
                    "width": 2,
                    "height": 2,
                    "title": "Generated layered",
                },
            }],
            "bindings": [
                {
                    "resource": f"display.layer{layer}.{channel}",
                    "entry_point": "layered",
                    "parameter": parameter,
                }
                for layer, channels in layer_bindings.items()
                for channel, parameter in channels.items()
            ],
            "options": [],
        },
        "abi": {},
    }
    api = CompiledProgramAPI(
        module="layered_fortran",
        language="fortran",
        entry="layered",
        entry_points=(EntryPoint(
            name="layered", symbol="layered", kind="numerical",
            parameters=parameters,
        ),),
        metadata={"shell_io": shell_io},
    )
    module = FortranModule("layered_fortran", "", api=api)

    source = emit_fortran_c_shell_source(
        module, extent_overrides={"extent_4": 4}
    )

    assert "turing_display_present_layered(" in source
    assert "            2," in source
    alpha_array = re.search(
        r"turing_display_alpha_layers\[2\] = \{ (.*?) \};", source
    ).group(1)
    entries = [entry.strip() for entry in alpha_array.split(",")]
    assert entries[0] == "NULL"
    assert entries[1] != "NULL"


def test_generated_c_shell_reads_declared_file_port_into_bound_abi_parameters():
    parameters = (
        Parameter(
            "subject_bytes", "input", "u8", "uint8_t", "c_uint8",
            "reference", (16,), None, "binary_bytes",
        ),
        Parameter(
            "subject_length", "input", "i64", "int64_t", "c_int64",
            "value", source_name="binary_length",
        ),
    )
    api = attach_shell_io(CompiledProgramAPI(
        "machine", "fortran", "load_subject",
        (EntryPoint("load_subject", "load_subject", "control", parameters),),
    ), ShellIOManifest(
        (ShellIORequest.create("files"),),
        system_ports=(SystemPort.create(
            "subject-binary", "file", "input", entry_point="load_subject",
            fields={"data": "binary_bytes", "length": "binary_length"},
            attributes={"maximum_bytes": 16},
        ),),
    ))
    module = FortranModule("machine", "", api=api)

    source = emit_fortran_c_shell_source(module)

    assert 'turing_argument_value(argc, argv, "--file-subject-binary")' in source
    assert "turing_read_file(" in source
    assert "(uint8_t *)slots[0], 16" in source
    assert "*((int64_t *)slots[1]) = (int64_t)loaded_bytes" in source
    assert "short initial state at binary_bytes" not in source


def test_generated_c_shell_exports_native_file_broker_without_python():
    parameter = Parameter(
        "status", "output", "i64", "int64_t", "c_int64",
        "reference", (1,), None, "status",
    )
    api = attach_shell_io(CompiledProgramAPI(
        "file_broker", "fortran", "run",
        (EntryPoint("run", "run", "control", (parameter,)),),
    ), ShellIOManifest((ShellIORequest.create("files"),)))
    module = FortranModule("file_broker", "", api=api)

    source = emit_fortran_c_shell_source(module)

    for operation in (
        "open", "read", "write", "seek", "tell", "flush", "close",
        "stat_size",
    ):
        assert f"turing_shell_file_{operation}(" in source
    assert "TURING_FILE_HANDLE_CAPACITY" in source
    assert "turing_shell_file_close_all();" in source
    assert "static int turing_shell_file_fail(int status)" in source
    assert "Python.h" not in source
    assert "PyObject" not in source


def _native_shell_write_plan():
    return {
        "schema": "turing.python-shell-file-context.v1",
        "function": "write_payload",
        "scope": "file-scope:1:1:1",
        "operations": (
            {
                "operation": "open", "sequence": 0,
                "arguments": (
                    {"kind": "name", "name": "path"},
                    {"kind": "literal", "value": "wb"},
                ),
                "result": "file_handle",
            },
            {
                "operation": "write", "sequence": 1,
                "arguments": (
                    {"kind": "name", "name": "file_handle"},
                    {"kind": "name", "name": "payload"},
                ),
                "result": "count",
            },
            {
                "operation": "flush", "sequence": 2,
                "arguments": ({"kind": "name", "name": "file_handle"},),
                "result": None,
            },
            {
                "operation": "close", "sequence": 3,
                "arguments": ({"kind": "name", "name": "file_handle"},),
                "result": None,
            },
        ),
    }


def _native_shell_write_module(phase=None, count_role="output"):
    source = """
module native_shell_write_fortran
  use, intrinsic :: iso_c_binding
  implicit none
contains
  subroutine write_payload(path_data, path_length, payload_data, &
      payload_length, count) bind(C, name="write_payload")
    integer(c_int8_t), intent(in) :: path_data(512)
    integer(c_int64_t), value :: path_length
    integer(c_int8_t), intent(in) :: payload_data(8)
    integer(c_int64_t), value :: payload_length
    integer(c_int64_t), intent(out) :: count
    count = 0_c_int64_t
  end subroutine write_payload
end module native_shell_write_fortran
"""
    parameters = (
        Parameter(
            "path_data", "input", "u8", "uint8_t", "c_uint8",
            "reference", (512,), None, "path",
        ),
        Parameter(
            "path_length", "input", "i64", "int64_t", "c_int64",
            "value", source_name="path_length", source_transform="sequence_length",
        ),
        Parameter(
            "payload_data", "input", "u8", "uint8_t", "c_uint8",
            "reference", (8,), None, "payload",
        ),
        Parameter(
            "payload_length", "input", "i64", "int64_t", "c_int64",
            "value", source_name="payload_length", source_transform="sequence_length",
        ),
        Parameter(
            "count", count_role, "i64", "int64_t", "c_int64",
            "reference", source_name="count",
        ),
    )
    api = CompiledProgramAPI(
        "native_shell_write_fortran", "fortran", "write_payload",
        (EntryPoint(
            "write_payload", "write_payload", "control", parameters,
        ),),
        metadata={
            "shell_io": {
                "boundary_plan_schema": "turing.shell-boundary-plan.v1",
                "boundary_plans": (
                    _native_shell_write_plan() if phase is None
                    else {**_native_shell_write_plan(), "phase": phase},
                ),
            },
        },
    )
    api = attach_shell_io(
        api, ShellIOManifest((ShellIORequest.create("files"),)),
    )
    return FortranModule("native_shell_write_fortran", source, api=api)


def test_native_shell_refuses_pre_entry_result_promoted_to_entry_input():
    # Ticket b043a7c9, case 6b7d429f, piece P2: a consumed pre-entry broker
    # result becomes an entry input named by the plan result.  The shell
    # still runs the plan after the entry, so the entry would read caller
    # storage for it: a silent wrong value.  Until the shell runs pre-entry
    # plans before the entry (piece P3), it must refuse by name.
    module = _native_shell_write_module(phase="pre_entry", count_role="input")

    with pytest.raises(ValueError, match=r"pre-entry boundary plan.*'count'"):
        emit_fortran_c_shell_source(module)


def test_native_shell_keeps_pre_entry_plan_whose_result_is_an_output():
    # Control for the refusal above: a pre-entry plan whose result publishes
    # to an output slot promotes no input, so the post-entry plan still
    # renders as before.
    source = emit_fortran_c_shell_source(
        _native_shell_write_module(phase="pre_entry"),
    )

    assert "turing_shell_file_write(" in source
    assert "return turing_shell_file_fail(11);" in source


def test_native_shell_consumes_file_boundary_plan_outside_backend_entry():
    module = _native_shell_write_module()

    source = emit_fortran_c_shell_source(module)

    assert "turing_shell_file_open(" in source
    assert "turing_shell_file_write(" in source
    assert "turing_shell_file_flush(" in source
    assert "turing_shell_file_close(" in source
    assert source.index("write_payload(") < source.index(
        "turing_shell_file_open(", source.index("int main(")
    )
    assert "return turing_shell_file_fail(10);" in source
    assert "return turing_shell_file_fail(11);" in source
    assert "turing_shell_file_" not in module.source


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="no Fortran compiler installed",
)
def test_native_shell_executes_file_plan_around_plain_backend_entry(tmp_path):
    module = _native_shell_write_module()
    destination = (tmp_path / "written-by-shell-plan.bin").resolve()
    encoded_path = os.fsencode(destination)
    path_data = np.zeros(512, dtype=np.uint8)
    path_data[:len(encoded_path)] = np.frombuffer(encoded_path, dtype=np.uint8)
    payload_data = np.frombuffer(b"shell-ok", dtype=np.uint8).copy()

    artifact = compile_fortran_module_c_shell(
        module,
        {
            "path": path_data,
            "path_length": np.asarray([len(encoded_path)], dtype=np.int64),
            "payload": payload_data,
            "payload_length": np.asarray([len(payload_data)], dtype=np.int64),
        },
        tmp_path / "build",
        name="native_shell_boundary_plan",
    )
    payload = json.loads(artifact.run().stdout)

    assert payload["outputs"]["count"] == {"first": 8.0, "sum": 8.0}
    assert destination.read_bytes() == b"shell-ok"
    assert "turing_shell_file_" not in module.source


def test_native_shell_narrows_a_lowered_str_path_into_its_open_span():
    # Issue aea3cc6c: an authored ``str`` path reaches the ABI as a read-only
    # utf8 sequence table (an int64 column of UTF-8 bytes plus its length
    # address), never as a uint8 span.  The shell narrows that column into a
    # uint8 buffer for turing_shell_file_open instead of refusing "shell
    # boundary name 'p' has no uint8 span parameter".
    from src.compiler.fortran_c_shell import (
        emit_native_c_shell_source,
        lower_ast_source_to_ssa,
    )
    from src.compiler import ssa_fortran_backend

    source = (
        "def entry(p: str, k: int):\n"
        "    with open(p, 'wb') as f:\n"
        "        f.write(b'ab')\n"
        "    return k + 1\n"
    )
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "entry", name="fre", extraction_contract=str(CONTRACT),
        progress=lambda _: None,
    )
    artifact = ssa_fortran_backend.emit_module(module, name="fre")
    entry = artifact.api.entry_point(exports[0])
    (column,) = [
        parameter for parameter in entry.parameters
        if parameter.source_name == "p" and parameter.extent is not None
        and parameter.extent.startswith("extent_dynamic")
    ]
    shell = emit_native_c_shell_source(
        artifact, entrypoint=exports[0],
        extent_overrides={column.extent: 64},
    )

    assert "static uint8_t turing_shell_utf8_1[64];" in shell
    assert (
        "turing_shell_file_open((const uint8_t *)turing_shell_utf8_1, "
        "turing_shell_utf8_length_1, "
    ) in shell
    assert "turing_shell_byte < 0 || turing_shell_byte > 255" in shell
    assert "turing_shell_utf8_length_1 > 64) return turing_shell_file_fail(17);" in shell
    assert shell.index("turing_shell_utf8_1[turing_shell_index] =") < shell.index(
        "turing_shell_file_open((const uint8_t *)turing_shell_utf8_1"
    )


def test_generated_c_shell_loads_and_publishes_inout_state():
    parameters = (
        Parameter(
            "state", "inout", "float64", "double", "c_double",
            "reference", (4,), "extent_4", "state.values",
        ),
        Parameter(
            "state_snapshot", "input", "float64", "double", "c_double",
            "reference", (4,), "extent_4", "state.values",
        ),
    )
    api = CompiledProgramAPI(
        "resident_state", "fortran", "advance",
        (EntryPoint("advance", "advance", "control", parameters),),
    )
    module = FortranModule("resident_state", "", api=api)

    source = emit_fortran_c_shell_source(module)

    assert "fread(slots[0], sizeof(double), 4, state)" in source
    assert '\\"state.values\\":{\\"first\\":%.17g,\\"sum\\":%.17g}' in source
    assert "((double *)slots[0])[0], sum" in source
    assert "((double *)slots[1])[0], sum" not in source
    assert 'strcmp(argv[argument_index], "--stream-frames") == 0' in source
    assert '\\"event\\":\\"frame\\"' in source
    assert "fflush(stdout);" in source


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="no Fortran compiler installed",
)
def test_native_c_file_handler_runs_fortran_with_exact_bytes_and_length(tmp_path):
    source = """
module file_subject_fortran
  use, intrinsic :: iso_c_binding
  implicit none
contains
  subroutine inspect_subject(subject_bytes, subject_length, result) &
      bind(C, name="inspect_subject")
    integer(c_int8_t), intent(in) :: subject_bytes(16)
    integer(c_int64_t), value :: subject_length
    integer(c_int64_t), intent(out) :: result
    result = int(subject_bytes(1), c_int64_t) + subject_length
  end subroutine inspect_subject
end module file_subject_fortran
"""
    parameters = (
        Parameter(
            "subject_bytes", "input", "u8", "uint8_t", "c_uint8",
            "reference", (16,), None, "binary_bytes",
        ),
        Parameter(
            "subject_length", "input", "i64", "int64_t", "c_int64",
            "value", source_name="binary_length",
        ),
        Parameter(
            "result", "output", "i64", "int64_t", "c_int64",
            "reference", source_name="result",
        ),
    )
    api = attach_shell_io(CompiledProgramAPI(
        "file_subject_fortran", "fortran", "inspect_subject",
        (EntryPoint("inspect_subject", "inspect_subject", "control", parameters),),
    ), ShellIOManifest(
        (ShellIORequest.create("files"),),
        system_ports=(SystemPort.create(
            "subject-binary", "file", "input", entry_point="inspect_subject",
            fields={"data": "binary_bytes", "length": "binary_length"},
            attributes={"maximum_bytes": 16},
        ),),
    ))
    module = FortranModule("file_subject_fortran", source, api=api)
    subject = tmp_path / "subject.exe"
    subject.write_bytes(b"MZ\x00\xff")

    artifact = compile_fortran_module_c_shell(
        module, {}, tmp_path / "build", name="file_subject_native",
    )
    payload = json.loads(artifact.run(files={"subject-binary": subject}).stdout)

    assert payload["outputs"]["result"] == {"first": 81.0, "sum": 81.0}


def test_c_shell_harness_feeds_a_str_entry_formal_as_its_utf8_sequence(tmp_path):
    # Issue e3b95817: a ``str`` entry formal reaches the ABI as a utf8
    # sequence table whose column, length address and capacity all carry
    # source_name 'p'.  The harness resolves them through
    # sequence_runtime_bindings from one Python ``str`` encoded to UTF-8
    # once, instead of looking each parameter up as inputs['p'].
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler import ssa_fortran_backend

    if fortran_compiler() is None:
        pytest.skip("no Fortran compiler")
    source = (
        "def entry(p: str, k: int):\n"
        "    with open(p, 'wb') as f:\n"
        "        f.write(b'ab')\n"
        "    return k + 1\n"
    )
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "entry", name="fre", extraction_contract=str(CONTRACT),
        progress=lambda _: None,
    )
    artifact = ssa_fortran_backend.emit_module(module, name="fre")
    entry = artifact.api.entry_point(exports[0])
    (column,) = [
        parameter for parameter in entry.parameters
        if parameter.source_name == "p" and parameter.extent is not None
        and parameter.extent.startswith("extent_dynamic")
    ]
    destination = (tmp_path / "written-from-str.bin").resolve()

    with pytest.raises(ValueError, match="'p' must be a str"):
        compile_fortran_module_c_shell(
            artifact, {"p": b"not-a-str", "k": 2}, tmp_path / "refused",
            entrypoint=exports[0], extent_overrides={column.extent: 512},
        )
    with pytest.raises(ValueError, match="exceeds its capacity 4"):
        compile_fortran_module_c_shell(
            artifact, {"p": str(destination), "k": 2}, tmp_path / "small",
            entrypoint=exports[0], extent_overrides={column.extent: 4},
        )

    program = compile_fortran_module_c_shell(
        artifact, {"p": str(destination), "k": 2}, tmp_path / "build",
        entrypoint=exports[0], extent_overrides={column.extent: 512},
    )
    payload = json.loads(program.run().stdout)

    assert payload["outputs"]["result_0"]["first"] == 3.0
    assert destination.read_bytes() == b"ab"

    # A multibyte str is fed as its UTF-8 bytes, one int64 cell each, with
    # the byte count as its length and the column extent as its capacity.
    text = "caf\u00e9-\u00df.bin"
    encoded = text.encode("utf-8")
    assert len(encoded) == len(text) + 2
    multibyte = compile_fortran_module_c_shell(
        artifact, {"p": text, "k": 2}, tmp_path / "multibyte",
        entrypoint=exports[0], extent_overrides={column.extent: 16},
    )
    state = multibyte.initial_state_path.read_bytes()
    cells = np.zeros(16, dtype=np.int64)
    cells[:len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)

    # Codex 1472: decode the column, its length and its capacity at their own
    # offsets in the state blob, walked in the harness's parameter order, so
    # an absent or misrouted scalar fails here.
    from src.compiler import fortran_c_shell as shell

    (binding,) = [
        item for item in artifact.api.metadata["sequence_runtime_bindings"][entry.name]
        if column.name in (item.get("column_parameters") or ())
    ]
    length_name = str(binding["length_parameter"])
    capacity_name = str(binding["capacity_parameter"])
    extents = shell._extent_values(entry, {column.extent: 16})
    system = {
        parameter.name
        for port in shell._system_file_configurations(artifact, entry)
        for parameter in (port["data"], port["length"])
    }
    offsets = {}
    cursor = 0
    for parameter in entry.parameters:
        if parameter.role not in {"input", "inout"} or parameter.name in system:
            continue
        assert str(parameter.dtype).casefold() != "opaque_ref"
        itemsize = shell._NUMPY_DTYPES[str(parameter.dtype).casefold()].itemsize
        size = shell._element_count(parameter, extents) * itemsize
        offsets[parameter.name] = (cursor, size, parameter)
        cursor += size
    assert cursor == len(state)

    def cells_of(name):
        start, size, parameter = offsets[name]
        dtype = shell._NUMPY_DTYPES[str(parameter.dtype).casefold()]
        return np.frombuffer(state[start:start + size], dtype=dtype)

    column_cells = cells_of(column.name)
    np.testing.assert_array_equal(column_cells, cells)
    assert bytes(column_cells[:len(encoded)].astype(np.uint8)).decode("utf-8") == text
    assert cells_of(length_name).tolist() == [len(encoded)]
    assert cells_of(capacity_name).tolist() == [16]
    (k_parameter,) = [
        parameter for parameter in entry.parameters
        if parameter.source_name == "k" and parameter.name in offsets
    ]
    assert cells_of(k_parameter.name).tolist() == [2]


def test_c_shell_file_broker_opens_a_multibyte_str_path_by_its_utf8_name(tmp_path):
    # Issue 285a8791: the file broker receives a path span as UTF-8 bytes.
    # On Windows the narrow fopen read them in the ANSI code page and created
    # "out-Ã©ÃŸ.bin"; the broker now opens the exact name, as Python's open()
    # would.
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler import ssa_fortran_backend

    if fortran_compiler() is None:
        pytest.skip("no Fortran compiler")
    source = (
        "def entry(p: str, k: int):\n"
        "    with open(p, 'wb') as f:\n"
        "        f.write(b'ab')\n"
        "    return k + 1\n"
    )
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "entry", name="fmb", extraction_contract=str(CONTRACT),
        progress=lambda _: None,
    )
    artifact = ssa_fortran_backend.emit_module(module, name="fmb")
    entry = artifact.api.entry_point(exports[0])
    (column,) = [
        parameter for parameter in entry.parameters
        if parameter.source_name == "p" and parameter.extent is not None
        and parameter.extent.startswith("extent_dynamic")
    ]
    written = tmp_path / "written"
    written.mkdir()
    destination = (written / "out-\u00e9\u00df-\u4e2d.bin").resolve()

    program = compile_fortran_module_c_shell(
        artifact, {"p": str(destination), "k": 2}, tmp_path / "build",
        entrypoint=exports[0], extent_overrides={column.extent: 512},
    )
    payload = json.loads(program.run().stdout)

    assert payload["outputs"]["result_0"]["first"] == 3.0
    assert sorted(path.name for path in written.iterdir()) == [destination.name]
    assert destination.read_bytes() == b"ab"


def test_c_shell_file_broker_stats_renames_and_removes_a_multibyte_name(tmp_path):
    # Issue 285a8791, review 5eab3a06: stat_size, rename and remove take the
    # same UTF-8 path span as open.  Build the broker source alone and call
    # each entry on one multibyte name, so the branches are checked without a
    # source form that lowers to them.
    import contextlib
    import subprocess

    from src.compiler.fortran_c_shell import _C_FILE_BROKER_SOURCE

    compiler = fortran_compiler()
    if compiler is None:
        pytest.skip("no Fortran compiler")
    prelude = (
        "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n"
        "#include <string.h>\n#if defined(_WIN32)\n#include <windows.h>\n"
        "#endif\n"
    )
    build = tmp_path / "build"
    build.mkdir()
    source_path = build / "broker.c"
    source_path.write_text(prelude + _C_FILE_BROKER_SOURCE, encoding="utf-8")
    library_path = build / ("broker.dll" if os.name == "nt" else "broker.so")
    subprocess.run(
        [str(compiler), "-shared", "-fPIC", "-O0", "-o", str(library_path),
         str(source_path)],
        check=True, capture_output=True,
    )
    # Keep the compiler's runtime folder on the DLL search path only while
    # the library loads, so it does not leak into later tests.
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        dll_directory = os.add_dll_directory(str(Path(compiler).resolve().parent))
    else:
        dll_directory = contextlib.nullcontext()
    with dll_directory:
        library = ctypes.CDLL(str(library_path))
    span = (ctypes.c_char_p, ctypes.c_int64)
    stat_size = library.turing_shell_file_stat_size
    stat_size.argtypes, stat_size.restype = span, ctypes.c_int64
    rename = library.turing_shell_file_rename
    rename.argtypes, rename.restype = span + span, ctypes.c_int32
    remove = library.turing_shell_file_remove
    remove.argtypes, remove.restype = span, ctypes.c_int32

    def utf8(path):
        data = str(path).encode("utf-8")
        return data, len(data)

    folder = tmp_path / "names"
    folder.mkdir()
    original = (folder / "in-éß-中.bin").resolve()
    renamed = (folder / "out-ü-中.bin").resolve()
    original.write_bytes(b"abc")

    assert stat_size(*utf8(original)) == 3
    # An embedded NUL fails instead of naming the prefix.
    nul = str(original).encode("utf-8") + b"\x00x"
    assert stat_size(nul, len(nul)) == -1
    assert remove(nul, len(nul)) == 0
    assert original.exists()

    assert rename(*utf8(original), *utf8(renamed)) == 1
    assert sorted(path.name for path in folder.iterdir()) == [renamed.name]
    assert renamed.read_bytes() == b"abc"
    assert stat_size(*utf8(renamed)) == 3

    assert remove(*utf8(renamed)) == 1
    assert list(folder.iterdir()) == []
    assert stat_size(*utf8(renamed)) == -1
    assert remove(*utf8(renamed)) == 0
