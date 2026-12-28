"""Exact identity of authored aggregates across call, loop, and return boundaries.

These tests pin the rules that let one authored Python program cross a
function call with a tuple of tensors (``tire_history``), unpack a
multi-result call inside a retained loop, and return a nested tuple, without
the compiler manufacturing, dropping, or recycling identities:

* a tuple of ProgramABI span parameters is dataflow, never a folded Constant;
* every aggregate member has a scoped callee formal bound by exact index;
* a multi-result call inside a loop publishes every carried result at its
  scheduled position;
* call results and returned aggregates correlate by structural path;
* value ids are never recycled after a removal.
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import ast
import contextlib
import io

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler import glsl_deployment_strategy as planner
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.hierarchical_plan import PlanCall, PlanClosure
from src.compiler.process_graph_value_ids import next_process_value_id
from src.compiler.concordance_declarations import (
    SOURCE_AGGREGATE_LAYOUT,
    SourceAggregateLayout,
)
from src.compiler.identity_concordance import (
    begin_identity_book,
    end_identity_book,
)
from src.compiler.project_compilation_product import (
    project_process_graph_acceptance,
)
from src.transmogrifier.graph.graph_express2 import ProcessGraph
from src.common.tensors.topological_reducer import (
    reduce_abstract_tensor_topology,
)

CONTRACTS = Path(__file__).resolve().parents[1] / "extraction_contracts"

HISTORY_SOURCE = """
def inner_recurrence(inputs, history, valid, count):
    previous_hub, previous_angle = history
    current_hub = inputs[:, :, 0:3]
    current_angle = inputs[:, :, 3]
    previous_hub = AbstractTensor.where(valid.reshape((-1, 1, 1)), previous_hub, current_hub)
    previous_angle = AbstractTensor.where(valid.reshape((-1, 1)), previous_angle, current_angle)
    total = inputs[:, :, 0:3] * 0.0
    for step in range(count):
        alpha = (step + 1.0) / count
        total = total + previous_hub + alpha * (current_hub - previous_hub)
        total = total + previous_angle.reshape((-1, 4, 1))
    return total, (current_hub, current_angle), valid * 0.0 + 1.0


def tick(inputs, previous_hub, previous_angle, valid, enabled, count):
    history = (previous_hub, previous_angle)
    total, next_history, next_valid = inner_recurrence(inputs, history, valid, count)
    history = (
        AbstractTensor.where(enabled.reshape((-1, 1, 1)), next_history[0], history[0]),
        AbstractTensor.where(enabled.reshape((-1, 1)), next_history[1], history[1]),
    )
    valid = AbstractTensor.where(enabled, next_valid, valid * 0.0)
    return total, history, valid
"""

LOOP_CALL_SOURCE = """
def leaf_step(inputs, state, output, rest):
    state = state + inputs[:, :, 0:3] * rest.reshape((1, 1, 3))
    output = output * 0.0 + state.sum(dim=2).reshape((-1, 4, 1))
    return state, output


def recurrence(inputs, state, output, history, valid, constants, count):
    rest = constants[0]
    previous_hub, previous_angle = history
    current_hub = inputs[:, :, 0:3]
    current_angle = inputs[:, :, 3]
    previous_hub = AbstractTensor.where(valid.reshape((-1, 1, 1)), previous_hub, current_hub)
    previous_angle = AbstractTensor.where(valid.reshape((-1, 1)), previous_angle, current_angle)
    wrench = output * 0.0
    for step in range(count):
        alpha = (step + 1.0) / count
        inputs[:, :, 0:3] = previous_hub + alpha * (current_hub - previous_hub)
        inputs[:, :, 3] = previous_angle + alpha * (current_angle - previous_angle)
        state, output = leaf_step(inputs, state, output, *constants)
        wrench = wrench + output
    output = wrench / count
    return state, output, (current_hub, current_angle), valid * 0.0 + 1.0


def tick(inputs, state, output, previous_hub, previous_angle, valid, enabled, rest, count):
    history = (previous_hub, previous_angle)
    constants = (rest,)
    next_state, next_output, next_history, next_valid = recurrence(
        inputs, state, output, history, valid, constants, count)
    state = AbstractTensor.where(enabled.reshape((-1, 1, 1)), next_state, state)
    output = AbstractTensor.where(enabled.reshape((-1, 1, 1)), next_output, output)
    history = (
        AbstractTensor.where(enabled.reshape((-1, 1, 1)), next_history[0], history[0]),
        AbstractTensor.where(enabled.reshape((-1, 1)), next_history[1], history[1]),
    )
    valid = AbstractTensor.where(enabled, next_valid, valid * 0.0)
    return state, output, history, valid
"""


def _contract(entry: str, feeds: dict):
    values = []
    for name, value in feeds.items():
        if isinstance(value, np.ndarray):
            values.append({
                "function": entry, "parameter": name, "storage": "span",
                "dtype": "float64", "rank": value.ndim,
                "shape": list(value.shape),
                "python_type": "src.common.tensors.abstraction.AbstractTensor",
            })
        else:
            values.append({
                "function": entry, "parameter": name, "storage": "scalar",
                "dtype": "int64", "rank": 0, "python_type": "builtins.int",
            })
    return ExtractionContract(
        CONTRACTS / "program_extraction.yaml"
    ).with_program_abi(
        {"records": {}, "bindings": [], "values": values}
    ).with_execution_file(CONTRACTS / "vehicle_full_native_execution.yaml")


def _lower(source: str, name: str, feeds: dict, **kwargs):
    return lower_ast_source_to_ssa(
        source, "tick",
        python_bindings={"AbstractTensor": AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        name=name, runtime_closure_only=True,
        extraction_contract=_contract("tick", feeds),
        **kwargs,
    )


def _flat_calls(items):
    for item in items:
        if isinstance(item, PlanCall):
            yield item
        elif isinstance(item, PlanClosure):
            yield from _flat_calls(item.items)


def test_singleton_call_result_preserves_tensor_member_natively(tmp_path):
    import pickle
    import subprocess
    import sys

    from src.compiler.ssa_c_backend import emit_ssa_module_to_c

    module, outputs, _ = _lower('''
def capture(array):
    return (array.copy(),)

def recover(saved):
    return saved[0]

def tick(array):
    saved = capture(array)
    return recover(saved)
''', 'singleton_snapshot', {'array': np.zeros((2, 3))})
    root = module.functions['singleton_snapshot__tick']
    result = outputs[root.name][0]
    assert len(root.args) == 1  # Only the authored array, no saved/result input.
    assert result.dtype == 'float64'
    assert tuple(result.shape) == (2, 3)
    recover = next(
        function for name, function in module.functions.items()
        if name.startswith('singleton_snapshot__recover')
        and 'planned_region' not in name
    )
    assert len(recover.args) == 1
    assert tuple(recover.args[0].shape) == (2, 3)
    assert _ret_args(recover)[0].id == recover.args[0].id

    artifact = emit_ssa_module_to_c(module, root.name)
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / 'singleton_snapshot')
    payload = tmp_path / 'artifact.pkl'
    payload.write_bytes(pickle.dumps((artifact, root.args[0].id, result.id)))
    probe = subprocess.run([sys.executable, '-c', '''
import pickle, sys
import numpy as np
with open(sys.argv[1], 'rb') as stream:
    artifact, input_id, result_id = pickle.load(stream)
expected = np.array([[2.0, -3.0, 4.0], [11.0, 17.0, -23.0]])
result = artifact.prepare_execution({input_id: expected.copy()}).run()
actual = np.asarray(result.buffers[result_id])
assert actual.shape == expected.shape, (actual.shape, expected.shape)
assert np.array_equal(actual, expected), (actual, expected)
''', str(payload)], capture_output=True, text=True, timeout=20)
    assert probe.returncode == 0, probe.stdout + probe.stderr


@pytest.mark.parametrize("member_count", [7, 8])
def test_tensor_span_inference_distinguishes_a_descriptor_from_nested_results(member_count):
    scalar = ((), "float64", 0, None, None, None, None)
    tensor = ((2, 3), "float64", 2, "static", None, None, None)
    readings = (scalar,) * member_count

    assert planner._descriptor_from_callsite_receipt(readings) is None
    assert planner._single_callsite_tensor_span_shape(((readings, scalar),)) is None
    assert planner._single_callsite_tensor_span_shape(((readings,),)) is None
    assert planner._single_callsite_tensor_span_shape(((tensor,), (None,))) == (2, 3)
    assert planner._single_callsite_tensor_span_shape(((tensor,), (readings, scalar))) is None


@pytest.mark.parametrize("unpack_readings", [False, True], ids=["scalar_sibling", "all_readings"])
def test_nested_call_result_keeps_its_native_outputs(tmp_path, unpack_readings):
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    source = '''
def readings(sample: float, running: bool):
    return ((sample * 1.5, sample + 1.0, int(running), sample + 3.0,
             sample + 4.0, sample + 5.0, sample + 6.0, sample + 7.0), sample * 2.0)

def root(sample: float, running: bool):
    readings_group, reactive = readings(sample, running)
'''
    if unpack_readings:
        source += '''
    speed, angle, active, phase, line, frequency, power, fuel = readings_group
    return speed, angle, active, phase, line, frequency, power, fuel, reactive
'''
    else:
        source += '    return reactive\n'
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="nested_return", runtime_closure_only=True,
        extraction_contract=ExtractionContract(CONTRACTS / "program_extraction.yaml"),
        progress=lambda _: None, progress_bars=False,
    )
    artifact = emit_ssa_function_to_llvm(module, symbol)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)
    parameters = dict(module.functions[symbol].metadata["parameter_names"])
    samples = np.array([2.5], dtype=np.float64)
    running = np.array([True], dtype=np.bool_)
    execution = prepare_artifact_execution(native, {
        parameters["sample"]: samples,
        parameters["running"]: running,
    })
    results = [slot for slot, role in zip(artifact.buffer_order, artifact.buffer_roles) if role == "output"]
    for sample, contact, expected in (
        (2.5, True, [3.75, 3.5, 1, 5.5, 6.5, 7.5, 8.5, 9.5, 5.0]),
        (-3.5, False, [-5.25, -2.5, 0, -0.5, 0.5, 1.5, 2.5, 3.5, -7.0]),
    ):
        samples[0], running[0] = sample, contact
        buffers = execution.run().buffers
        assert [buffers[slot].item() for slot in results] == (expected if unpack_readings else expected[-1:])


def _capture_plans(monkeypatch):
    captured = []
    original = planner._build_shell_hierarchy_plan

    def capture(shell, *args, **kwargs):
        plan = original(shell, *args, **kwargs)
        captured.append((shell, plan))
        return plan

    monkeypatch.setattr(planner, "_build_shell_hierarchy_plan", capture)
    return captured


def _ret_args(function):
    return [
        instruction.args
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Ret"
    ][-1]


def test_nested_conditional_aggregate_layout_is_exact_source_fact():
    book, token = begin_identity_book()
    try:
        process = ProcessGraph(materialize_memory=False)
        with contextlib.redirect_stdout(io.StringIO()):
            process.build_from_ast(ast.parse(
                "def choose(flag, first, second, third, fourth):\n"
                "    value = (first, (second, third))\n"
                "    if flag:\n"
                "        value = (fourth, (third, second))\n"
                "    return value\n"
            ))
        reduce_abstract_tensor_topology(process)
        graph = process.function_table.entry("choose").graph.G
        scope = graph.graph["source_aggregate_layout_scope"]
        output_id = int(graph.graph["identity_table"]["value"][-1])
        layout = book.page(SOURCE_AGGREGATE_LAYOUT).latest((scope, output_id))
        assert isinstance(layout, SourceAggregateLayout)
        assert layout.aggregate_kind == "tuple"
        assert layout.conditional_cell is not None
        assert len(layout.arm_layout_cells) == 2
        assert len(layout.members) == 2
        nested_id = int(layout.members[1].value_id)
        nested = book.page(SOURCE_AGGREGATE_LAYOUT).latest((scope, nested_id))
        assert isinstance(nested, SourceAggregateLayout)
        assert nested.aggregate_kind == "tuple"
        assert len(nested.members) == 2
        assert all(member.value_cell is not None for member in nested.members)
        assert all(member.source_cells for member in nested.members)
    finally:
        end_identity_book(token)


def test_ifexp_aggregate_layout_is_exact_source_fact():
    book, token = begin_identity_book()
    try:
        process = ProcessGraph(materialize_memory=False)
        with contextlib.redirect_stdout(io.StringIO()):
            process.build_from_ast(ast.parse(
                "def choose(flag, first, second, third):\n"
                "    return (first, second) if flag else (first, third)\n"
            ))
        reduce_abstract_tensor_topology(process)
        graph = process.function_table.entry("choose").graph.G
        scope = graph.graph["source_aggregate_layout_scope"]
        result_id = next(
            int(data.get("value_id", node_id))
            for node_id, data in graph.nodes(data=True)
            if isinstance(data.get("expr_obj"), ast.IfExp)
        )
        layout = book.page(SOURCE_AGGREGATE_LAYOUT).latest(
            (scope, result_id)
        )

        assert isinstance(layout, SourceAggregateLayout)
        assert layout.aggregate_kind == "tuple"
        assert layout.conditional_cell is not None
        assert len(layout.arm_layout_cells) == 2
        assert len(layout.members) == 2
    finally:
        end_identity_book(token)


def test_next_over_resident_tuple_rows_publishes_exact_result_layout():
    book, token = begin_identity_book()
    try:
        process = ProcessGraph(materialize_memory=False)
        with contextlib.redirect_stdout(io.StringIO()):
            process.build_from_ast(ast.parse(
                "def first_row(values):\n"
                "    rows = {(value, value + 1) for value in values}\n"
                "    return next(iter(rows))\n"
            ))
        reduce_abstract_tensor_topology(process)
        graph = process.function_table.entry("first_row").graph.G
        scope = graph.graph["source_aggregate_layout_scope"]
        result_id = next(
            int(data.get("value_id", node_id))
            for node_id, data in graph.nodes(data=True)
            if isinstance(data.get("expr_obj"), ast.Call)
            and isinstance(data["expr_obj"].func, ast.Name)
            and data["expr_obj"].func.id == "next"
        )
        layout = book.page(SOURCE_AGGREGATE_LAYOUT).latest(
            (scope, result_id)
        )

        assert isinstance(layout, SourceAggregateLayout)
        assert layout.aggregate_kind == "tuple"
        assert len(layout.members) == 2
        assert all(member.value_cell is not None for member in layout.members)
        assert all(member.source_cells for member in layout.members)
        assert tuple(
            graph.nodes[int(member.value_id)]["attributes"][
                "aggregate_index"
            ]
            for member in layout.members
        ) == (0, 1)
    finally:
        end_identity_book(token)


def test_projected_graph_carries_aggregate_layout_without_graph_attrs():
    book, token = begin_identity_book()
    try:
        process = ProcessGraph(materialize_memory=False)
        with contextlib.redirect_stdout(io.StringIO()):
            process.build_from_ast(ast.parse(
                "def nested(first, second, third):\n"
                "    return (first, (second, third))\n"
            ))
        reduce_abstract_tensor_topology(process)
        entry = process.function_table.entry("nested")
        graph = entry.graph.G
        scope = graph.graph["source_aggregate_layout_scope"]
        page = book.page(SOURCE_AGGREGATE_LAYOUT)
        output_id = next(
            int(row[1])
            for row in page.scope_rows(scope)
            for candidate in (page.latest(row),)
            if isinstance(candidate, SourceAggregateLayout)
            and len(candidate.members) == 2
            and page.latest((
                scope, int(candidate.members[1].value_id),
            )) is not None
        )
        expected = page.latest((scope, output_id))
        assert isinstance(expected, SourceAggregateLayout)
        for _node_id, data in graph.nodes(data=True):
            attributes = data.get("attributes") or {}
            for name in (
                "source_aggregate_layout_row", "producer_kind",
                "aggregate_kind", "aggregate_leaf_value_ids",
            ):
                attributes.pop(name, None)
        projected = project_process_graph_acceptance(
            process, (int(entry.reference.address),), book=book,
        )
        carried = projected.page(SOURCE_AGGREGATE_LAYOUT).latest(
            (scope, output_id)
        )
        assert carried == expected
        nested_id = int(carried.members[1].value_id)
        assert isinstance(
            projected.page(SOURCE_AGGREGATE_LAYOUT).latest(
                (scope, nested_id)
            ),
            SourceAggregateLayout,
        )
    finally:
        end_identity_book(token)


HISTORY_FEEDS = {
    "inputs": np.zeros((8, 4, 4)),
    "previous_hub": np.zeros((8, 4, 3)),
    "previous_angle": np.zeros((8, 4)),
    "valid": np.zeros((8,)),
    "enabled": np.zeros((8,)),
    "count": 1,
}


def test_history_tuple_members_bind_by_exact_identity(monkeypatch):
    captured = _capture_plans(monkeypatch)

    module, outputs, _exports = _lower(
        HISTORY_SOURCE, "history_identity", HISTORY_FEEDS,
    )

    root = module.functions["history_identity__tick"]
    declared = dict(root.metadata["parameter_names"])
    # The authored span parameters that only feed the tuple remain public
    # formals; the tuple was never folded into a Constant.
    assert {"previous_hub", "previous_angle"} <= set(declared)
    for shell, plan in captured:
        graph = shell.process_graph.G
        if graph.graph.get("function_name") != "tick":
            continue
        calls = list(_flat_calls(plan.items))
        if not calls:
            continue
        call = calls[0]
        identities = graph.graph["identity_table"]
        hub_id = int(identities["previous_hub"][0])
        angle_id = int(identities["previous_angle"][0])
        tuple_id = int(identities["history"][0])
        tuple_data = graph.nodes[tuple_id]
        assert tuple_data.get("type") == "Tuple"
        assert tuple(tuple_data["attributes"]["aggregate_leaf_value_ids"]) == (
            hub_id, angle_id,
        )
        child = shell.callsite_function_shells[call.callsite_id].process_graph.G
        bound = dict(call.argument_bindings)
        for caller_id, index, shape in (
            (hub_id, 0, (8, 4, 3)), (angle_id, 1, (8, 4)),
        ):
            member = child.nodes[bound[caller_id]]
            assert member["type"] == "Input"
            assert member["attributes"]["aggregate_parent_binding"] == "history"
            assert member["attributes"]["aggregate_index"] == index
            assert tuple(member["tensor"]["shape"]) == shape
        # The aggregate itself is not a physical argument.
        assert tuple_id not in bound
        # Results correlate by structural path: (0,), (1,0), (1,1), (2,).
        assert len(call.result_bindings) == 4
        break
    else:
        pytest.fail("tick plan with the inner_recurrence call was not built")

    callee = next(
        function for name, function in module.functions.items()
        if "inner_recurrence__specialized" in name
        and "planned_region" not in name
    )
    member_shapes = sorted(
        tuple(value.shape)
        for value in callee.args
        if tuple(value.shape or ()) in {(8, 4, 3), (8, 4)}
    )
    assert member_shapes == [(8, 4), (8, 4, 3)]
    # Nested tuple return: leaves are physical outputs in path order.
    assert [tuple(value.shape) for value in _ret_args(callee)] == [
        (8, 4, 3), (8, 4, 3), (8, 4), (8,),
    ]
    assert callee.metadata["aggregate_return_layout_sources"]
    assert all(
        source.page is SOURCE_AGGREGATE_LAYOUT
        for _aggregate_id, source
        in callee.metadata["aggregate_return_layout_sources"]
    )
    assert [tuple(value.shape) for value in _ret_args(root)] == [
        (8, 4, 3), (8, 4, 3), (8, 4), (8,),
    ]
    assert len(outputs["history_identity__tick"]) == 4


def test_nested_call_result_projections_are_typed_call_outputs():
    module, _outputs, _exports = _lower(
        HISTORY_SOURCE, "history_projection", HISTORY_FEEDS,
    )

    root = module.functions["history_projection__tick"]
    linked = next(
        instruction
        for block in root.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
        and "inner_recurrence__specialized" in str(
            instruction.attributes.get("callee")
        )
    )
    assert len(linked.attributes["output_ids"]) == 4
    callee = module.functions[linked.attributes["callee"]]
    declared = {value_id for _name, value_id in callee.metadata['parameter_names']}
    declared.update(entry['value_id'] for entry in callee.metadata['parameter_member_formals'])
    assert {value.id for value in callee.args} == declared
    assert {entry['parameter'] for entry in callee.metadata['parameter_member_formals']} == {'history'}
    loads = {
        int(instruction.res.id): tuple(instruction.res.shape or ())
        for block in root.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Load"
        and int(instruction.res.id) in set(linked.attributes["output_ids"])
    }
    assert sorted(loads.values()) == [(8,), (8, 4), (8, 4, 3), (8, 4, 3)]
    # No caller region receives an undeclared/untyped argument for the
    # projections ``next_history[0]``/``[1]``.
    for name, function in module.functions.items():
        if not name.startswith("history_projection__tick__planned_region"):
            continue
        for value in function.args:
            assert value.dtype is not None, (name, value.id)


LOOP_FEEDS = {
    "inputs": np.zeros((8, 4, 4)),
    "state": np.zeros((8, 4, 3)),
    "output": np.zeros((8, 4, 1)),
    "previous_hub": np.zeros((8, 4, 3)),
    "previous_angle": np.zeros((8, 4)),
    "valid": np.zeros((8,)),
    "enabled": np.zeros((8,)),
    "rest": np.zeros((3,)),
    "count": 1,
}


def test_unpacked_call_results_carry_a_retained_loop(monkeypatch):
    captured = _capture_plans(monkeypatch)

    module, _outputs, _exports = _lower(
        LOOP_CALL_SOURCE, "loop_call_carry", LOOP_FEEDS,
    )

    shell, plan, call = next(
        (shell, plan, calls[0]) for shell, plan in captured
        if shell.process_graph.G.graph.get("function_name") == "recurrence"
        for calls in (list(_flat_calls(plan.items)),)
        if calls
    )
    graph = shell.process_graph.G
    identities = graph.graph["identity_table"]
    bound = dict(call.argument_bindings)
    # ``state, output = leaf_step(inputs, state, output, *constants)``: the
    # arguments are the loop-entry values, never the call's own unpack
    # targets spelled left of it on the same line.
    assert int(identities["state"][0]) in bound
    assert int(identities["output"][0]) in bound
    for _callee_id, caller_id in call.result_bindings:
        assert caller_id not in bound
    assert call.enclosing_loop_ids
    # The starred aggregate binds its member formal, not a recycled port id.
    rest_member = next(
        (member_id, data) for member_id, data in graph.nodes(data=True)
        if (data.get("attributes") or {}).get("aggregate_parent_binding")
        == "constants"
    )
    assert graph.nodes[rest_member[0]]["type"] == "Input"

    callee = next(
        function for name, function in module.functions.items()
        if "recurrence__specialized" in name and "planned_region" not in name
    )
    callee_returns = _ret_args(callee)
    # Five physical outputs in structural path order.  The first two are the
    # loop-carried results (their carried phi values carry no shape receipt
    # of their own today); the nested aggregate leaves and the flag follow.
    assert len(callee_returns) == 5
    assert [tuple(value.shape) for value in callee_returns[2:]] == [
        (8, 4, 3), (8, 4), (8,),
    ]
    root = module.functions["loop_call_carry__tick"]
    assert [tuple(value.shape) for value in _ret_args(root)] == [
        (8, 4, 3), (8, 4, 1), (8, 4, 3), (8, 4), (8,),
    ]


def test_returned_record_parameter_keeps_its_field_formals():
    from src.common.dt_system.dt_scaler import Metrics

    source = """
def keep(metrics):
    metrics.max_vel = metrics.max_vel + 1.0
    return metrics

def tick(metrics):
    same = keep(metrics)
    return same.max_vel + metrics.max_vel
"""
    module, _, _ = lower_ast_source_to_ssa(
        source, "tick", name="returned_record_parameter",
        # The class the contract names must be ingested through the real route.
        python_bindings={"Metrics": Metrics},
        extraction_contract=ExtractionContract(CONTRACTS / "program_extraction.yaml"),
        runtime_closure_only=True,
    )
    callees = [function for name, function in module.functions.items()
               if name.startswith("returned_record_parameter__keep")
               and "planned_region" not in name]
    assert len(callees) == 1
    callee = callees[0]
    returned = _ret_args(callee)
    assert returned
    assert all(any(value is formal for formal in callee.args) for value in returned), (
        [(value.id, value.accounting) for value in returned],
        [(value.id, value.accounting) for value in callee.args],
    )
    records = module.record_tables["returned_record_parameter__tick"].records
    velocity_slots = {
        field.value_ids
        for record in records.values()
        for field in record.fields
        if field.name == "max_vel"
    }
    assert len(velocity_slots) == 1, records


def test_coerce_metrics_return_keeps_caller_storage():
    from src.common.dt_system.dt_scaler import coerce_metrics

    source = """
def tick(metrics):
    same = coerce_metrics(metrics)
    return same.max_vel + metrics.max_vel
"""
    module, _, _ = lower_ast_source_to_ssa(
        source, "tick", name="coerce_record_parameter",
        python_bindings={"coerce_metrics": coerce_metrics},
        extraction_contract=ExtractionContract(CONTRACTS / "program_extraction.yaml"),
        runtime_closure_only=True,
    )
    records = module.record_tables["coerce_record_parameter__tick"].records
    slots = {field.value_ids for record in records.values()
             for field in record.fields if field.name == "max_vel"}
    assert len(slots) == 1, records


def test_fresh_record_return_has_distinct_caller_storage():
    from src.common.dt_system.dt_scaler import Metrics

    source = """
def copy(metrics):
    return Metrics(metrics.max_vel + 1.0, 0.0, 0.0, 0.0)

def tick(metrics):
    other = copy(metrics)
    return other.max_vel + metrics.max_vel
"""
    module, _, _ = lower_ast_source_to_ssa(
        source, "tick", name="fresh_record_parameter",
        python_bindings={"Metrics": Metrics},
        extraction_contract=ExtractionContract(CONTRACTS / "program_extraction.yaml"),
        runtime_closure_only=True,
    )
    records = module.record_tables["fresh_record_parameter__tick"].records
    slots = {field.value_ids for record in records.values()
             for field in record.fields if field.name == "max_vel"}
    assert len(slots) == 2, records


def test_process_value_ids_are_never_recycled():
    graph = nx.DiGraph()
    graph.add_node(0)
    graph.add_node(7)
    first = next_process_value_id(graph)
    assert first == 8
    graph.add_node(first)
    graph.remove_node(first)
    graph.remove_node(7)
    second = next_process_value_id(graph)
    assert second > first
    assert graph.graph["value_id_watermark"] == second


def test_dependency_order_cache_keys_on_node_identity():
    class Graph:
        def __init__(self, ids):
            self.G = nx.DiGraph()
            for node_id in ids:
                self.G.add_node(node_id, parents=[])
            self.levels = {}

    first = Graph((0, 1, 2))
    order = planner._dependency_order(first)
    assert order == (0, 1, 2)
    # Same counts and (empty) semantic edges, different identities: the
    # cached order must not be reused from an inherited metadata dict.
    second = Graph((0, 1, 5))
    second.G.graph.update(dict(first.G.graph))
    assert planner._dependency_order(second) == (0, 1, 5)


def test_dependency_order_cache_keys_on_exact_edges():
    class Graph:
        def __init__(self):
            self.G = nx.DiGraph()
            self.G.add_nodes_from(
                (node_id, {"parents": []}) for node_id in range(4)
            )
            self.levels = {}

    graph = Graph()
    graph.G.add_edges_from(((0, 1), (1, 3)))
    assert planner._dependency_order(graph) == (0, 1, 2, 3)
    graph.G.remove_edges_from(tuple(graph.G.edges))
    graph.G.add_edges_from(((0, 2), (2, 1)))
    assert planner._dependency_order(graph) == (0, 2, 1, 3)
