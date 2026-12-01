from src.compiler.identity_concordance import (
    CorrelationTable,
    Mode,
    Novel,
    begin_identity_book,
    concord_loop_scope_latch_residents,
    declare_loop_scope,
    end_identity_book,
    loop_scope_declarations,
    rebind_loop_scope_inner,
)
from src.compiler.concordance_declarations import (
    CANONICAL_VALUE,
    INGESTION,
    INGEST_SOURCE,
    LOOP_RESULT_USE_REBINDING,
)
from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue
from tests.compiler_provenance_inputs import publish_authored_ssa


def _value_roots(book, value_ids):
    """One CANONICAL_VALUE root cell per value id, as the sanctioned
    id-only fixture shape (see test_sourced_loop_generations_advance_from_
    their_own_cells)."""

    return {
        value_id: book.post(
            CANONICAL_VALUE, ("loop-scope-test", value_id),
            ("test-value", value_id),
            stage=INGESTION,
            provenance=Novel(INGEST_SOURCE, ()),
            mode=Mode.CONCORD,
        )
        for value_id in value_ids
    }


def test_loop_inner_transition_preserves_declaration_and_publishes_resident():
    book, token = begin_identity_book()
    try:
        cells = _value_roots(book, (10, 11, 12, 99))
        # Stands in for _ControlSSABuilder's declare_loop_scope call
        # (precompile_to_ssa.py, loop lowering) and its
        # complete_loop_latch_carried rebind_loop_scope_inner call.
        declare_loop_scope(
            "artifact__step__specialized_deadbeef",
            7,
            "loop_header",
            "loop_latch",
            "loop_exit",
            ((10, 11, 12, 100, 101),),
            boundary_cells=(cells[10],),
            rebind_cells=lambda *ids: tuple(cells[i] for i in ids),
        )
        rebind_loop_scope_inner(
            "artifact__step__specialized_deadbeef",
            7,
            12,
            99,
            "complete_loop_latch_carried",
            cells=(cells[12], cells[99]),
        )

        # Rows are keyed by the lowered symbol (``loop_scope_owner``): two
        # callsite specializations of one authored loop are two lowerings,
        # each with its own generations.  Keyed by the authored name, the
        # second specialization's declaration was refused ("already holds
        # carried ...").
        owner = "artifact__step__specialized_deadbeef"
        declarations = loop_scope_declarations(book, owner)
        assert declarations == [{
            "loop_node_id": 7,
            "boundary": ("loop_header", "loop_latch", "loop_exit"),
            "rebinds": [{
                "outer": 10,
                "carried": 11,
                "inner": 99,
                "declared_inner": 12,
            }],
        }]
        # The declaration stays the three authored generations, exactly;
        # the resident is published on the transition page, not over it.
        assert book.page("loop_scope").history((owner, 7, 10)) == (
            (0, 10), (1, 11), (2, 12),
        )
        assert book.page("loop_scope_inner_transition").latest(
            (owner, 7, 12)
        ) == (99, "complete_loop_latch_carried")
    finally:
        end_identity_book(token)


def test_completed_module_concords_latch_projection_with_declared_inner():
    outer = SSAValue(10, "float64")
    carried = SSAValue(11, "float64")
    declared_inner = SSAValue(12, "float64")
    resident_inner = SSAValue(99, "float64")
    phi = Instr(
        "Phi", [outer, resident_inner], carried,
        attributes={
            "incoming_blocks": ("entry", "loop_latch"),
            "binding": "loop_carried",
        },
    )
    function = Function("artifact__step__specialized_deadbeef", [], {
        "entry": BasicBlock("entry", [
            Instr("Br", [], None, attributes={"target": "loop_header"}),
        ], successors=["loop_header"]),
        "loop_header": BasicBlock("loop_header", [phi], successors=["loop_latch"]),
        "loop_latch": BasicBlock("loop_latch", [
            Instr("Copy", [declared_inner], resident_inner),
            Instr("Br", [], None, attributes={"target": "loop_header"}),
        ], successors=["loop_header"]),
        "loop_exit": BasicBlock("loop_exit", [Instr("Ret", [carried], None)]),
    })
    module = IRModule({function.name: function})
    book, token = begin_identity_book()
    module.metadata["identity_book"] = book
    try:
        publish_authored_ssa(module.functions)
        from src.compiler.ssa_record_return_state import ssa_value_identity_cell

        # Stands in for _ControlSSABuilder's declare_loop_scope call: cells
        # are the SSA_VALUE identity cells of the published values.
        declare_loop_scope(
            function.name, 7,
            "loop_header", "loop_latch", "loop_exit",
            ((outer.id, carried.id, declared_inner.id, 100, 101),),
            boundary_cells=(
                ssa_value_identity_cell(function, outer.id, book=book),
            ),
            rebind_cells=lambda *value_ids: tuple(
                ssa_value_identity_cell(function, value_id, book=book)
                for value_id in value_ids
            ),
        )

        receipts = concord_loop_scope_latch_residents(module)

        assert receipts == ({
            "function": function.name,
            "loop_node_id": 7,
            "carried": carried.id,
            "declared_inner": declared_inner.id,
            "resident_inner": resident_inner.id,
            "reason": "completed_module_latch_projection",
        },)
        declaration = loop_scope_declarations(book, function.name)[0]
        assert declaration["rebinds"][0]["inner"] == resident_inner.id
        assert resident_inner.accounting["loop_scope_inner_transition"] == (
            declared_inner.id,
            resident_inner.id,
            "completed_module_latch_projection",
        )
    finally:
        end_identity_book(token)


def test_shared_loop_seed_retains_each_authored_binding_row():
    """Simultaneous future updates are not identified by one incumbent."""

    book, token = begin_identity_book()
    try:
        cells = _value_roots(book, (10, 11, 12, 13, 14))
        # Stands in for _ControlSSABuilder's declare_loop_scope call.
        declare_loop_scope(
            "artifact__root", 7,
            "loop_header", "loop_latch", "loop_exit",
            (
                (10, 11, 12, 100, 101, ("cap",)),
                (10, 13, 14, 100, 102, ("last",)),
            ),
            boundary_cells=(cells[10],),
            rebind_cells=lambda *ids: tuple(cells[i] for i in ids),
        )

        declaration = loop_scope_declarations(book, "artifact__root")[0]
        assert declaration["rebinds"] == [
            {
                "outer": 10, "carried": 11, "inner": 12,
                "declared_inner": 12, "source_bindings": ("cap",),
            },
            {
                "outer": 10, "carried": 13, "inner": 14,
                "declared_inner": 14, "source_bindings": ("last",),
            },
        ]
    finally:
        end_identity_book(token)


def test_sourced_loop_generations_advance_from_their_own_cells():
    book, token = begin_identity_book()
    try:
        cells = {}
        for value_id in (10, 11, 12):
            cells[value_id] = book.post(
                CANONICAL_VALUE, ("loop-scope-test", value_id),
                ("test-value", value_id),
                stage=INGESTION,
                provenance=Novel(INGEST_SOURCE, ()),
                mode=Mode.CONCORD,
            )

        declare_loop_scope(
            "artifact__root", 7,
            "loop_header", "loop_latch", "loop_exit",
            ((10, 11, 12, 100, 101, ("value",)),),
            boundary_cells=(cells[10],),
            rebind_cells=lambda *value_ids: tuple(
                cells[value_id] for value_id in value_ids
            ),
        )

        declaration = loop_scope_declarations(book, "artifact__root")[0]
        assert declaration["rebinds"] == [{
            "outer": 10,
            "carried": 11,
            "inner": 12,
            "declared_inner": 12,
            "source_bindings": ("value",),
        }]
    finally:
        end_identity_book(token)


def test_completed_module_rebinds_declared_outer_read_to_header_phi():
    outer = SSAValue(10, "float64")
    carried = SSAValue(11, "float64")
    inner = SSAValue(12, "float64")
    call_result = SSAValue(13, "float64")
    phi = Instr(
        "Phi", [outer, inner], carried,
        attributes={
            "incoming_blocks": ("entry", "loop_latch"),
            "binding": "loop_carried",
        },
    )
    stale_call = Instr("Call", [outer], call_result)
    function = Function("artifact__root", [outer], {
        "entry": BasicBlock("entry", [
            Instr("Br", [], None, attributes={"target": "loop_header"}),
        ], successors=["loop_header"]),
        "loop_header": BasicBlock("loop_header", [
            phi,
            Instr("Br", [], None, attributes={"target": "loop_body"}),
        ], successors=["loop_body"]),
        "loop_body": BasicBlock("loop_body", [
            stale_call,
            Instr("Br", [], None, attributes={"target": "loop_latch"}),
        ], successors=["loop_latch"]),
        "loop_latch": BasicBlock("loop_latch", [
            Instr("Copy", [carried], inner),
            Instr("Br", [], None, attributes={"target": "loop_header"}),
        ], successors=["loop_header"]),
        "loop_exit": BasicBlock("loop_exit", [Instr("Ret", [carried], None)]),
    })
    module = IRModule({function.name: function})
    book, token = begin_identity_book()
    module.metadata["identity_book"] = book
    try:
        publish_authored_ssa(module.functions)
        from src.compiler.ssa_record_return_state import ssa_value_identity_cell

        declare_loop_scope(
            function.name, 7,
            "loop_header", "loop_latch", "loop_exit",
            ((outer.id, carried.id, inner.id, 100, 101, ("row",)),),
            boundary_cells=(
                ssa_value_identity_cell(function, outer.id, book=book),
            ),
            rebind_cells=lambda *value_ids: tuple(
                ssa_value_identity_cell(function, value_id, book=book)
                for value_id in value_ids
            ),
        )

        receipts = concord_loop_scope_latch_residents(module)

        assert stale_call.args == [carried]
        assert any(
            receipt.get("reason") == "declared_loop_scope_outer_read"
            for receipt in receipts
        )
        row = (function.name, "loop_body", 0, 0)
        cell = book.latest_ref(LOOP_RESULT_USE_REBINDING, row)
        assert cell is not None
        assert book.page(LOOP_RESULT_USE_REBINDING).latest(row) == (
            outer.id,
            carried.id,
            ("declared_loop_scope", 7, "loop_header", "loop_latch"),
        )
        assert book.edges_into(cell)
    finally:
        end_identity_book(token)


def test_concordance_reports_shared_carried_identity_for_distinct_bindings():
    outer = SSAValue(10, "float64")
    carried = SSAValue(11, "float64")
    first_inner = SSAValue(12, "float64")
    second_inner = SSAValue(14, "float64")
    function = Function("artifact__root", [outer], {
        "entry": BasicBlock("entry", [
            Instr("Br", [], None, attributes={"target": "loop_header"}),
        ], successors=["loop_header"]),
        "loop_header": BasicBlock("loop_header", [
            Instr(
                "Phi", [outer, first_inner], carried,
                attributes={
                    "incoming_blocks": ("entry", "loop_latch"),
                    "binding": "loop_carried",
                },
            ),
            Instr("Br", [], None, attributes={"target": "loop_latch"}),
        ], successors=["loop_latch"]),
        "loop_latch": BasicBlock("loop_latch", [
            Instr("Copy", [outer], first_inner),
            Instr("Copy", [outer], second_inner),
            Instr("Br", [], None, attributes={"target": "loop_header"}),
        ], successors=["loop_header"]),
        "loop_exit": BasicBlock("loop_exit", [Instr("Ret", [carried], None)]),
    })
    module = IRModule({function.name: function})
    book, token = begin_identity_book()
    module.metadata["identity_book"] = book
    try:
        publish_authored_ssa(module.functions)
        from src.compiler.ssa_record_return_state import ssa_value_identity_cell

        # Stands in for _ControlSSABuilder's declare_loop_scope call: cells
        # are the SSA_VALUE identity cells of the published values.
        declare_loop_scope(
            function.name, 7,
            "loop_header", "loop_latch", "loop_exit",
            (
                (10, 11, 12, 100, 101, ("cap",)),
                (10, 11, 14, 100, 102, ("last",)),
            ),
            boundary_cells=(
                ssa_value_identity_cell(function, outer.id, book=book),
            ),
            rebind_cells=lambda *value_ids: tuple(
                ssa_value_identity_cell(function, value_id, book=book)
                for value_id in value_ids
            ),
        )

        findings = CorrelationTable.build(module).findings(module)
        assert any(
            finding.kind == "loop-scope-simultaneous-binding-collapse"
            for finding in findings
        )
    finally:
        end_identity_book(token)


def test_selected_powers_return_requires_live_loop_exit_port(monkeypatch):
    import sys
    import pytest

    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
    from src.common.tensors.compression.octet_lz import _MODULI, _int, _prefix_hashes, _tensor
    from src.compiler import native_tensor_family
    from src.compiler.concordance_declarations import LOOP_CARRIED_BINDING, RETURN_SITE_SLOT
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.hierarchical_plan import PlanCall
    from src.compiler.loop_composer import selected_loop_return_sources
    from tests.test_explicit_tensor_index_dispatch import DECLARATION, policy

    source = """
def root(octets_data: bytes, positions_data: bytes, safe_data: bytes, source_data: bytes):
    octets = _tensor(octets_data)
    positions = _tensor(positions_data)
    safe = _tensor(safe_data)
    source = _tensor(source_data)
    tables = [_prefix_hashes(octets, modulus) for modulus in _MODULI]
    total = 0
    for (hashes, powers), modulus in zip(tables, _MODULI):
        here = (hashes[positions + safe] - hashes[positions] * powers[safe]) % modulus
        there = (hashes[source + safe] - hashes[source] * powers[safe]) % modulus
        total = total + _int(((here - there) == 0).to_dtype("int64").sum())
    return total
"""
    contract = policy([DECLARATION])
    abi = contract.program_abi.receipt()
    abi["values"] = [
        {
            "function": "root", "parameter": name, "storage": "span", "rank": 1,
            "dtype": "int64", "python_type": "builtins.bytes",
        }
        for name in ("octets_data", "positions_data", "safe_data", "source_data")
    ]
    verify_factories = native_tensor_family.require_numpy_factory_calls

    class ResultObserved(Exception):
        pass

    def observe(book, caller, calls, children, **kwargs):
        verify_factories(book, caller, calls, children, **kwargs)
        if caller.G.graph.get("function_name") != "root":
            return
        caller_frame = sys._getframe(1)
        assert "shell" in caller_frame.f_locals, "factory observer requires the active shell"
        shell = caller_frame.f_locals["shell"]
        selected = []
        for plan in calls:
            prefix = shell.callsite_function_shells.get(plan.callsite_id)
            if prefix is None or prefix.process_graph.G.graph.get("function_name") != "_prefix_hashes":
                continue
            for item in plan.callee.items:
                if not isinstance(item, PlanCall):
                    continue
                child = prefix.callsite_function_shells.get(item.callsite_id)
                if child is None or child.process_graph.G.graph.get("function_name") != "_powers":
                    continue
                ((port_id, _),) = item.result_bindings
                selected.append((child.process_graph, port_id))
        assert len(selected) == 4
        assert len({graph.G.graph["lexical_read_scope"] for graph, _ in selected}) == 4

        for graph, port_id in selected:
            proof = selected_loop_return_sources(book, graph, port_id)
            assert proof
            carry, = (ref for ref in proof if ref.page == LOOP_CARRIED_BINDING)
            slot, = (ref for ref in proof if ref.page == RETURN_SITE_SLOT
                     and ref == book.latest_ref(ref.page, ref.row)
                     and ref.row[0] == graph.G.graph["lexical_read_scope"])
            binding = graph.G.nodes[port_id]["attributes"]["binding_name"]
            loop = graph.G.nodes[carry.row[1]]
            ports = loop["attributes"]["loop_result_ports"]
            wrong = next(value for name, value in ports.items() if name != binding)
            for damaged in (
                {name: value for name, value in ports.items() if name != binding},
                {**ports, binding: wrong},
                {**ports, "aliased_binding": port_id},
            ):
                with monkeypatch.context() as scoped:
                    scoped.setitem(loop["attributes"], "loop_result_ports", damaged)
                    assert not selected_loop_return_sources(book, graph, port_id)
            edges_into = type(book).edges_into

            def missing_predecessor(self, ref, *args, **kwargs):
                edges = edges_into(self, ref, *args, **kwargs)
                if ref != slot:
                    return edges
                return tuple((source, stage) for source, stage in edges if source.page != RETURN_SITE_SLOT)

            with monkeypatch.context() as scoped:
                scoped.setattr(type(book), "edges_into", missing_predecessor)
                assert not selected_loop_return_sources(book, graph, port_id)
        raise ResultObserved

    monkeypatch.setattr(native_tensor_family, "require_numpy_factory_calls", observe)
    with AbstractTensor.use_backend("numpy"), pytest.raises(ResultObserved):
        lower_ast_source_to_ssa(
            source, "root", name="reduced_octet_actual_gather",
            python_bindings={
                "AbstractTensor": AbstractTensor, "_MODULI": _MODULI, "_int": _int,
                "_prefix_hashes": _prefix_hashes, "_tensor": _tensor,
            },
            extraction_contract=contract.with_program_abi(abi),
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=lambda _: None, progress_bars=False,
        )
