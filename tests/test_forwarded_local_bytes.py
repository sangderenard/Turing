"""The actual variadic octet header call must preserve its tuple and heap owner."""
import json
from inspect import getsource
from pathlib import Path

import pytest

from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.common.tensors.compression.octet_lz import _header
from src.compiler.concordance_declarations import PUBLIC_OWNED_SEQUENCE_RETURN
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import ConcordanceRefusal, CorrelationTable
from src.compiler.work_contract import active_contract, scoped_work_contract, with_expansion_policy
from src.compiler.source_forwarded_local_bytes import validated_public_return
from src.compiler.ssa_fortran_backend import emit_module
from src.compiler.ssa_storage_requirements import public_owned_sequence_returns


def test_real_header_call_and_forwarded_frame(monkeypatch):
    source = getsource(_header) + """
def header_caller(n: int, groups: int, commands: bytes) -> bytes:
    return _header(n, groups, len(commands))
"""
    contract = ExtractionContract(Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml")
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "header_caller", extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(), progress=lambda _: None, progress_bars=False,
    )
    name, = exports
    call, = (op for block in module.functions[name].blocks.values() for op in block.instrs
             if op.op == "Call" and op.attributes.get("callee", "").endswith("___header"))
    child = module.functions[call.attributes["callee"]]
    assert "values" in dict(child.metadata["parameter_names"])
    ports, = public_owned_sequence_returns(module, name)
    book = module.metadata["identity_book"]
    public = book.latest_ref(PUBLIC_OWNED_SEQUENCE_RETURN, (name, ports.data_id))
    assert validated_public_return(module, public) is not None
    emission = emit_module(module, outputs=outputs, extra_roots=exports)
    assert emission.complete
    assert emission.api.metadata["sequence_output_surfaces"][name][0]["materialization_identity"] == "builtins.bytes"

    with monkeypatch.context() as broken:
        broken.setitem(call.attributes, "callee_input_ids", call.attributes["callee_input_ids"][:-1])
        assert validated_public_return(module, public) is None
        assert not public_owned_sequence_returns(module, name)
    append, = (op for block in child.blocks.values() for op in block.instrs
               if op.attributes.get("ssa_sequence_operation") == "append")
    with monkeypatch.context() as broken:
        broken.setitem(append.attributes, "source_effect_node_id", -1)
        assert validated_public_return(module, public) is None
        assert not public_owned_sequence_returns(module, name)


def test_exact_bytes_in_two_return_slots_reuse_their_own_inputs(tmp_path):
    import numpy as np

    from src.compiler.ssa_c_backend import emit_ssa_module_to_c

    repo = Path(__file__).resolve().parents[1]
    case = json.loads(
        (repo / "tools/python_rows/repro_cases.json").read_text(encoding="utf-8"),
    )["bytes_of_bytes_two_results"]
    contract = ExtractionContract(
        repo / "extraction_contracts/program_extraction.yaml",
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": name, "storage": "span",
             "rank": 1, "dtype": "int64", "python_type": "builtins.bytes"}
            for name in case["ports"]
        ],
    })
    module, outputs, (entry,) = lower_ast_source_to_ssa(
        case["source"], "root", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )

    assert CorrelationTable.build(module).findings(module) == []
    root = module.functions[entry]
    parameters = dict(root.metadata["parameter_names"])
    state, rk_x, scalar = outputs[entry]
    assert (state.id, rk_x.id) == (parameters["state"], parameters["rk_x"])
    assert state.id != rk_x.id
    assert not public_owned_sequence_returns(module, entry)

    artifact = emit_ssa_module_to_c(module, entry)
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path)
    namespace = {}
    exec(case["source"], namespace)

    for left, right in ((b"\x00\xff", b"rk_x"), (b"", b"1234"), (bytes(range(256)), b"")):
        feeds = {
            state.id: np.asarray(list(left), dtype=np.int64),
            rk_x.id: np.asarray(list(right), dtype=np.int64),
        }
        result = artifact.prepare_execution(feeds).run().buffers
        actual = (
            bytes(result[state.id].tolist()),
            bytes(result[rk_x.id].tolist()),
            result[scalar.id].item(),
        )
        assert actual == namespace["root"](left, right)


# ``b = bytes(out); return b`` with no write after the snapshot shares out's
# arena exactly like ``return bytes(out)`` (issue c8b78366, the f56525ea
# regression), and so does a snapshot followed only by reads (``len(out)``;
# review 4a80d775, comment 1202).  A write after the snapshot must keep
# refusing: directly, through an alias bound before or after the snapshot,
# by an index store, or through a call whose effects are unknown.
_AFTER_CONVERSION = {
    "direct": None,
    "snapshot": "    b = bytes(out)\n    return b",
    "read_after": "    b = bytes(out)\n    if len(out) > 1000:\n        return b\n    return b",
    "mutate": "    b = bytes(out)\n    out.append(7)\n    return b",
    "extend_mutate": "    b = bytes(out)\n    out.extend(data)\n    return b",
    "alias_mutate": "    b = bytes(out)\n    o2 = out\n    o2.append(7)\n    return b",
    "alias_early": "    o2 = out\n    b = bytes(out)\n    o2.append(7)\n    return b",
    "store_mutate": "    b = bytes(out)\n    out[0] = 7\n    return b",
    "unknown_call": "    b = bytes(out)\n    helper(out)\n    return b",
}
_REFUSED_AFTER_CONVERSION = frozenset({
    "mutate", "extend_mutate", "alias_mutate", "alias_early", "store_mutate", "unknown_call",
})
_UNKNOWN_EFFECT_HELPER = "def helper(z: bytearray) -> int:\n    z.append(9)\n    return 0\n\n"


@pytest.mark.parametrize("variant", tuple(_AFTER_CONVERSION))
def test_direct_bytes_forwarding_uses_its_live_frame(variant):
    mutate_after_conversion = variant in _REFUSED_AFTER_CONVERSION
    source = """def mk(data: bytes) -> bytes:
    out = bytearray()
    for x in data:
        out.append(x)
    return bytes(out)

def root(data: bytes) -> bytes:
    return mk(data)
"""
    if _AFTER_CONVERSION[variant] is not None:
        source = source.replace("    return bytes(out)", _AFTER_CONVERSION[variant])
    if variant == "unknown_call":
        source = _UNKNOWN_EFFECT_HELPER + source
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [{"function": "root", "parameter": "data", "storage": "span",
                    "dtype": "int64", "rank": 1, "python_type": "builtins.bytes"}],
        "records": {}, "bindings": [],
    })

    def lower():
        with scoped_work_contract(with_expansion_policy(
            active_contract(), dict(inline_depth=0, unroll_depth=0, custom_version_depth=0),
        )):
            return lower_ast_source_to_ssa(
                source, "root", name="probe", extraction_contract=contract,
                tensor_ssa_reference=c_backend_repository_ssa_reference(),
                progress=lambda _: None, progress_bars=False,
            )

    if mutate_after_conversion:
        with pytest.raises(ConcordanceRefusal, match="bytes snapshot .* requires independent storage"):
            lower()
        return

    module, outputs, (root,) = lower()
    record, = module.call_table[root]
    child_id, semantic_result = record.result_bindings[0]
    child = module.sequence_tables[record.callee_symbol].sequences[child_id]
    instructions = tuple(op for block in module.functions[root].blocks.values() for op in block.instrs)
    call, = (op for op in instructions if op.op == "Call" and op.attributes.get("callee") == record.callee_symbol)
    ret, = (op for op in instructions if op.op == "Ret" and not op.attributes.get("fault_exit"))
    actuals = dict(zip(call.attributes["callee_input_ids"], call.args, strict=True))
    data = actuals[child_id]
    owner = actuals[child.heap_owner_value_id]
    assert call.attributes["semantic_result_id"] == semantic_result
    assert call.res is data
    assert ret.args == [data]
    assert outputs[root] == (data,)
    assert data.accounting["heap_owner_value_id"] == owner.id
    assert (child.heap_owner_value_id, "caller_storage", owner.id) in record.frame_bindings


@pytest.mark.parametrize("snapshot", (False, True))
def test_direct_bytes_forwarding_executes_owned_native_result(tmp_path, snapshot):
    """The direct caller must return copied bytes through the public owned ABI."""
    from src.compiler.fortran_c_shell import compile_fortran_module_c_shell
    from src.compiler.project_compilation_product import ProjectCompilationProduct

    source = """def mk(data: bytes) -> bytes:
    out = bytearray()
    for x in data:
        out.append(x)
    return bytes(out)

def root(data: bytes) -> bytes:
    return mk(data)
"""
    if snapshot:
        source = source.replace("    return bytes(out)", "    b = bytes(out)\n    return b")
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [{"function": "root", "parameter": "data", "storage": "span",
                    "dtype": "int64", "rank": 1, "python_type": "builtins.bytes"}],
        "records": {}, "bindings": [],
    })
    with scoped_work_contract(with_expansion_policy(
        active_contract(), dict(inline_depth=0, unroll_depth=0, custom_version_depth=0),
    )):
        module, outputs, exports = lower_ast_source_to_ssa(
            source, "root", name="forwarded_native", extraction_contract=contract,
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=lambda _: None, progress_bars=False,
        )
    name, = exports
    ports, = public_owned_sequence_returns(module, name)
    assert CorrelationTable.build(module).findings(module) == []
    emitted = emit_module(module, outputs=outputs, extra_roots=exports)
    assert emitted.complete, emitted.shortfalls
    built = compile_fortran_module_c_shell(emitted, {}, tmp_path, entrypoint=name, library=True)
    project = ProjectCompilationProduct(tmp_path, {}, {"root": {
        "native_api": str(built.api_path), "native_library": str(built.executable_path),
        "native_entrypoint": name,
    }})
    namespace = {}
    exec(source, namespace)
    probes = [(b"",), (b"\x00\xff",), (bytes(range(256)),)]
    expected = [namespace["root"](*args) for args in probes]
    caller = project.verify_native_sequence_callable(
        "root", namespace["root"], probes, capacity=256,
        expected_probe_results=expected,
    )
    for _ in range(3):
        assert [caller(*args) for args in probes] == expected
    assert caller.__turing_native_route_counts__["native"] == 12
    assert caller.__turing_native_route_counts__["fallback"] == 0


def _snapshot_graph(write_line, *, loop, read_after=False):
    """The process-graph shape of ``out = bytearray()`` (line 2), one
    ``out.append`` on *write_line*, ``bytes(out)`` on line 5, optionally a
    ``for`` spanning lines 3-5 and a ``len(out)`` on line 6."""
    import networkx as nx

    graph = nx.DiGraph()

    def node(node_id, kind, line=None, start=0, end=0, children=(), **attributes):
        span = None if line is None else {
            "line": line, "column": start, "end_line": line, "end_column": end,
        }
        graph.add_node(node_id, type=kind, source_span=span, children=tuple(children), **attributes)
        for child, _role in children:
            graph.add_edge(node_id, child)

    def symbol(name):
        return {"static_python_reference": name, "reference_kind": "static_symbol"}

    node(4, "append", write_line, 8, 21)
    node(6, "Call", 5, 12, 22)
    reads = [(4, "operand"), (6, "arg:0")]
    if read_after:
        node(8, "Call", 6, 7, 15)
        node(7, "StaticReference", children=[(8, "callee")], attributes=symbol("len"))
        reads.append((8, "arg:0"))
    node(1, "StaticReference", children=[(2, "callee")], attributes=symbol("bytearray"))
    node(2, "Call", 2, 10, 21, children=reads)
    node(5, "StaticReference", children=[(6, "callee")], attributes=symbol("bytes"))
    if loop:
        graph.add_node(3, type="For", children=(), source_span={
            "line": 3, "column": 4, "end_line": 5, "end_column": 22,
        })
    return graph


def test_snapshot_guard_refuses_a_write_the_loop_repeats_after_it():
    """``for ...: out.append(7); b = bytes(out)`` writes textually before
    the snapshot, but the next iteration writes after it.  Full programs of
    that shape stop earlier in lowering (issue c8b78366), so the guard's
    loop rule is exercised on the graph directly: the same write passes
    when no loop encloses the snapshot, and fails when one does."""
    from src.compiler.fortran_c_shell import _bytes_snapshot_is_last_write

    assert _bytes_snapshot_is_last_write(_snapshot_graph(4, loop=False), 6, 2)
    assert not _bytes_snapshot_is_last_write(_snapshot_graph(4, loop=True), 6, 2)
    assert not _bytes_snapshot_is_last_write(_snapshot_graph(6, loop=False), 6, 2)


def test_snapshot_guard_refuses_a_loop_whose_span_is_unknown():
    """A loop with no usable span might enclose the snapshot, so the guard
    refuses rather than dropping it from the loop scan (codex 1207 on
    review 07c6ba2d).  Control: the same graph with a loop that has a span
    and does not enclose the snapshot (lines 7-8) still passes."""
    from src.compiler.fortran_c_shell import _bytes_snapshot_is_last_write

    outside = _snapshot_graph(4, loop=False)
    outside.add_node(3, type="For", children=(), source_span={
        "line": 7, "column": 4, "end_line": 8, "end_column": 10,
    })
    assert _bytes_snapshot_is_last_write(outside, 6, 2)
    for kind in ("For", "While", "AsyncFor"):
        for broken in (None, {}, {"line": 3, "column": 4}, {
            "line": "x", "column": 4, "end_line": 5, "end_column": 22,
        }, {
            # The intact loop's endpoints, reversed (codex 1213).
            "line": 8, "column": 10, "end_line": 7, "end_column": 4,
        }):
            graph = _snapshot_graph(4, loop=False)
            graph.add_node(3, type=kind, children=(), source_span=broken)
            assert not _bytes_snapshot_is_last_write(graph, 6, 2), (kind, broken)


def test_snapshot_guard_lets_reads_follow_the_snapshot():
    from src.compiler.fortran_c_shell import _bytes_snapshot_is_last_write

    assert _bytes_snapshot_is_last_write(_snapshot_graph(4, loop=False, read_after=True), 6, 2)


def _with_use_after_snapshot(kind, role, *, end_line=6):
    """``_snapshot_graph(4)`` plus one use of the birth (node 2) after the
    snapshot: node 9 of *kind* on lines 6..*end_line*, reached by *role*."""
    graph = _snapshot_graph(4, loop=False)
    graph.add_node(9, type=kind, children=(), source_span={
        "line": 6, "column": 4, "end_line": end_line, "end_column": 20,
    })
    graph.nodes[2]["children"] = tuple(graph.nodes[2]["children"]) + ((9, role),)
    graph.add_edge(2, 9)
    return graph


def test_snapshot_guard_lets_index_and_iteration_reads_follow_the_snapshot():
    """``out[i]`` (Indexed base) and ``for x in out`` (For iterable) after
    the snapshot are reads, so the snapshot may share storage (operator-gpt
    1217 on review e1c92fc3).  The positive shapes copy the ingested graph
    (claude 1220): the bytearray birth reaches an Indexed by ``base`` and a
    For by ``iterable``.  Each control below changes only the role or the
    node kind of that same use and must refuse: the read rule admits
    exactly these pairs.  ``async for`` is never produced for this storage
    by a sync def, so AsyncFor/iterable is not admitted (operator-gpt 1221)."""
    from src.compiler.fortran_c_shell import _bytes_snapshot_is_last_write

    assert _bytes_snapshot_is_last_write(_with_use_after_snapshot("Indexed", "base"), 6, 2)
    assert _bytes_snapshot_is_last_write(
        _with_use_after_snapshot("For", "iterable", end_line=7), 6, 2)
    refused = (
        ("Indexed", "value"),        # out is stored into an index, not read
        ("IndexedStore", "base"),    # a store through out[i]
        ("While", "iterable"),       # not an iteration form
        ("AsyncFor", "iterable"),    # not produced by ingestion here
        ("For", "body"),             # out used in the body: unknown effect
        ("Call", "arg:0"),           # an unknown call (no callee) of out
    )
    for kind, role in refused:
        graph = _with_use_after_snapshot(kind, role, end_line=7)
        assert not _bytes_snapshot_is_last_write(graph, 6, 2), (kind, role)
