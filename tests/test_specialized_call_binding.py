"""Shared source activation retains an exact binding for each lexical fork."""
import sys

import pytest

from src.common.tensors.compression.octet_lz import _MODULI, _prefix_hashes, _tensor
from src.common.tensors.topological_reducer import node_identity_cell
from src.compiler import glsl_deployment_strategy as planner
from src.compiler import planner_concordance_posts as posts
from src.compiler.concordance_declarations import (
    CALL_BINDING, CANONICAL_VALUE, PLANNER_CALL_BINDING, SCOPE_ORIGIN,
    SOURCE_CALLSITE_ACTIVATION, CallBinding, CallResolution,
)
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import Derived, Mode, current_identity_book
from src.compiler.project_compilation_product import DEFAULT_PROJECT_EXTRACTION_CONTRACT


SOURCE = """\
def root(data: bytes):
    octets = _tensor(data)
    moduli = _MODULI
    tables = [_prefix_hashes(octets, modulus) for modulus in moduli]
    return tables
"""


@pytest.mark.parametrize("damaged_binding", [False, True])
def test_specialized_source_calls_publish_local_binding(monkeypatch, damaged_binding):
    class VerifiedForks(Exception):
        pass

    writer = planner._post_call_binding
    activation_owner = posts._callsite_activation_owner
    local_by_author = {}
    injected = {}

    def observe_owner(graph):
        identity = activation_owner(graph)
        if not damaged_binding or str(graph.G.graph.get("function_name")) != "_prefix_hashes":
            return identity
        visit = sys._getframe(1).f_locals
        node_id, reference = visit.get("node_id"), visit.get("reference")
        if node_id is None or reference is None:
            return identity
        book = current_identity_book()
        local = node_identity_cell(graph, node_id, book=book)
        parents = tuple(parent for parent, stage in book.edges_into(local)
                        if stage.name == "read_scope_fork" and parent.page == CANONICAL_VALUE)
        if len(parents) == 1:
            foreign = local_by_author.get(parents[0])
            if (foreign is not None and foreign.row != local.row
                    and book.latest_ref(CALL_BINDING, local.row) is None):
                injected[local.row] = book.post(
                    CALL_BINDING, local.row,
                    CallBinding(int(reference) + 1, CallResolution.CALLSITE_SHELL),
                    stage=PLANNER_CALL_BINDING, provenance=Derived((foreign,)),
                    mode=Mode.CONCORD,
                )
        return identity

    def observe_writer(graph, node_id, reference, resolution, **kwargs):
        cell = writer(graph, node_id, reference, resolution, **kwargs)
        if (str(graph.G.graph.get("function_name")) != "_prefix_hashes"
                or resolution != "callsite_shell"):
            return cell
        book = current_identity_book()
        origin = node_identity_cell(graph, node_id, book=book)
        parents = tuple(
            parent for parent, stage in book.edges_into(origin)
            if stage.name == "read_scope_fork" and parent.page == CANONICAL_VALUE
        )
        assert len(parents) == 1
        row = origin.row
        assert cell is not None and cell.row == row
        assert origin in {source for source, _ in book.edges_into(cell)}
        scope_origin = book.page(SCOPE_ORIGIN).latest((row[0],))
        assert scope_origin.source_scope == parents[0].row[0]
        previous = local_by_author.get(parents[0])
        if previous is None:
            local_by_author[parents[0]] = cell
            return cell
        if previous.row == cell.row:
            assert previous == cell
            return cell
        assert previous.row[0] != cell.row[0]
        before = injected.get(cell.row)
        assert bool(before) == damaged_binding
        for local in (previous, cell):
            expected_history = 2 if local == cell and before is not None else 1
            assert len(book.page(CALL_BINDING).history(local.row)) == expected_history
            assert book.page(CALL_BINDING).cell(local.row, local.column) == CallBinding(
                int(reference), CallResolution.CALLSITE_SHELL,
            )
            local_calls = {cause.row for cause, _ in book.edges_into(local)
                           if cause.page == CANONICAL_VALUE}
            assert local_calls == {local.row}
        if before is not None:
            assert previous not in {source for source, _ in book.edges_into(cell)}
        assert writer(graph, node_id, reference, resolution, **kwargs) == cell
        assert len(book.page(CALL_BINDING).history(cell.row)) == (2 if before else 1)
        activation_row = (activation_owner(graph), int(node_id))
        assert len(book.page(SOURCE_CALLSITE_ACTIVATION).history(activation_row)) == 1
        activation = book.latest_ref(SOURCE_CALLSITE_ACTIVATION, activation_row)
        assert previous in {source for source, _ in book.edges_into(activation)}
        raise VerifiedForks

    monkeypatch.setattr(posts, "_callsite_activation_owner", observe_owner)
    monkeypatch.setattr(planner, "_post_call_binding", observe_writer)
    with pytest.raises(VerifiedForks):
        lower_ast_source_to_ssa(
            SOURCE, "root", name="specialized_source_calls",
            python_bindings={"_tensor": _tensor, "_prefix_hashes": _prefix_hashes, "_MODULI": _MODULI},
            extraction_contract=DEFAULT_PROJECT_EXTRACTION_CONTRACT,
            progress_bars=False,
        )
