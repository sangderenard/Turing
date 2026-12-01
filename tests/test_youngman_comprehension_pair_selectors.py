"""Source geometry of authored scalar selectors from resident pair rows."""

import ast
from pathlib import Path

import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.topological_reducer import node_identity_cell
from src.compiler import glsl_deployment_strategy as planner
from src.compiler.concordance_declarations import (
    OPERAND_POSITION, PROCESS_GRAPH_OPERANDS, SEQUENCE_ROW_LAYOUT,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import (
    Derived, Mode, SHAPE_EDGE_PAGE, committed_sequence_row_layout,
    concordant_shape_transformation_state, current_identity_book, shape_scope_of,
)
from src.compiler.process_graph_facts import operands


SOURCE = """
def root(vertex_offsets: AbstractTensor, n: int):
    active_edges = []
    for idx in range(3):
        v1 = int(idx)
        v2 = int(idx + 1)
        if idx < n:
            active_edges.append((v1, v2))
    edge_midpoints = [(vertex_offsets[v1] + vertex_offsets[v2]) / 2 for v1, v2 in active_edges]
    return AbstractTensor.mean(AbstractTensor.stack(edge_midpoints), dim=0)
"""


class Observed(Exception):
    pass


@pytest.mark.parametrize("case", (
    "pair", "comp-then-zip", "crossed-bindings", "duplicate-bindings",
    "wrong-tuple-operand", "sibling-names", "mixed-appends", "multiple-generators",
    "foreign-layout", "invariant-element",
))
def test_row_pair_comprehension_selected_indices_keep_vertex_width(monkeypatch, case):
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [],
        "values": [{
            "function": "root", "parameter": "vertex_offsets", "storage": "span",
            "dtype": "float64", "rank": 2, "shape": [4, 3],
            "python_type": "src.common.tensors.abstraction.AbstractTensor",
        }],
    })
    source = SOURCE
    if case == "comp-then-zip":
        source = source.replace(
            "    return AbstractTensor.mean(AbstractTensor.stack(edge_midpoints), dim=0)",
            "    total = 0\n    for midpoint, edge in zip(edge_midpoints, active_edges):\n"
            "        total = total + int(midpoint[0])\n    return total",
        )
    elif case == "sibling-names":
        source = source.replace("    edge_midpoints =", (
            "    sibling = [v1 + v2 for v1, v2 in active_edges]\n    edge_midpoints ="
        )).replace("    return AbstractTensor.mean", "    return len(sibling) + AbstractTensor.mean")
    elif case == "mixed-appends":
        source = source.replace("    edge_midpoints =", (
            "        else:\n            active_edges.append((float(v1), v2))\n    edge_midpoints ="
        ))
    elif case == "multiple-generators":
        source = source.replace("for v1, v2 in active_edges]", (
            "for v1, v2 in active_edges for unused in range(2)]"
        ))
    elif case == "invariant-element":
        source = source.replace("(vertex_offsets[v1] + vertex_offsets[v2]) / 2", "int(n)")

    def iterator_data(graph, list_data):
        G = graph.G
        (generator,) = (
            node for node, role in list_data["parents"]
            if role == "generators" and isinstance(G.nodes[node]["expr_obj"].target, ast.Tuple)
        )
        gen_data = G.nodes[generator]
        (iterator,) = (node for node, role in gen_data["parents"] if role == "iter")
        return generator, iterator, gen_data["attributes"]["loop_target_bindings"]

    original = planner._publish_exact_zip_loop_target_descriptors

    def observe(graph):
        G = graph.G
        comprehensions = {
            node: data for node, data in G.nodes(data=True)
            if isinstance(data.get("expr_obj"), ast.ListComp)
        }
        selected = {
            node: data for node, data in comprehensions.items()
            if case == "invariant-element"
            or any(isinstance(item, ast.Subscript) for item in ast.walk(data["expr_obj"].elt))
        }
        if not selected:
            return original(graph)
        ((owner, data),) = selected.items()
        generator, resident, bindings = iterator_data(graph, data)
        ids = (bindings["v1"], bindings["v2"])
        book = current_identity_book()
        scope = shape_scope_of(graph)
        if case == "crossed-bindings":
            bindings.update(v1=ids[1], v2=ids[0])
        elif case == "duplicate-bindings":
            bindings.update(v2=ids[0])
        elif case == "wrong-tuple-operand":
            previous, old = operands(graph, generator)
            wrong = node_identity_cell(graph, resident)
            revised = tuple((wrong if role == "target" else parent, role) for parent, role in previous)
            assert previous != revised
            book.post(PROCESS_GRAPH_OPERANDS, old.row, revised, stage=OPERAND_POSITION,
                      provenance=Derived((old, wrong)), mode=Mode.REVISE)
        elif case == "sibling-names":
            (sibling,) = (item for node, item in comprehensions.items() if node != owner)
            _generator, _iterator, sibling_bindings = iterator_data(graph, sibling)
            assert set(ids).isdisjoint(sibling_bindings.values())
            bindings.update(sibling_bindings)
        elif case == "comp-then-zip":
            # A provisional tensor descriptor of the whole pair sequence must
            # never win after this pass commits the exact tuple row layout.
            G.nodes[resident]["tensor"] = {"shape": (4,), "dtype": "int64", "rank": 1}
        elif case == "foreign-layout":
            row = (scope, owner)
            prior = book.latest_ref(SEQUENCE_ROW_LAYOUT, row)
            assert prior is not None
            foreign = book.post(
                SEQUENCE_ROW_LAYOUT, row, (((),), ("float64",), "independent authored layout"),
                stage=OPERAND_POSITION,
                provenance=Derived((prior, node_identity_cell(graph, owner))), mode=Mode.REVISE,
            )
        elif case == "invariant-element":
            assert planner._tensor_descriptor(graph, owner)["sequence_row_shape"] == ()
            scalar_layout = book.latest_ref(SEQUENCE_ROW_LAYOUT, (scope, owner))
            assert scalar_layout is not None

        original(graph)
        if case == "foreign-layout":
            assert book.latest_ref(SEQUENCE_ROW_LAYOUT, (scope, owner)) == foreign
            assert all(concordant_shape_transformation_state(scope, target) == (
                (), "int64", 0, "static", None,
            ) for target in ids)
            raise Observed()
        if case == "invariant-element":
            assert book.latest_ref(SEQUENCE_ROW_LAYOUT, (scope, owner)) == scalar_layout
            assert all(concordant_shape_transformation_state(scope, target) == (
                (), "int64", 0, "static", None,
            ) for target in ids)
            raise Observed()
        if case in {"pair", "comp-then-zip"}:
            for ordinal, target in enumerate(ids):
                assert concordant_shape_transformation_state(scope, target) == (
                    (), "int64", 0, "static", None,
                )
                assert book.latest_ref(SHAPE_EDGE_PAGE, (
                    scope, target, scope, ("yield_row", resident, ordinal),
                    "projected_iterable_type", "projected_iterable_member", f"column:{ordinal}",
                )) is not None
            indexed = {
                node for node, indexed_data in G.nodes(data=True)
                if indexed_data.get("type") == "Indexed"
                and any(parent in ids and role == "index"
                        for parent, role in indexed_data.get("parents") or ())
            }
            assert len(indexed) == 2
            for result in indexed:
                assert planner._tensor_descriptor(graph, result) == {
                    "shape": (3,), "dtype": "float64", "rank": 1,
                }
            if case == "pair":
                assert planner._tensor_descriptor(graph, owner)["sequence_row_shape"] == (3,)
                assert committed_sequence_row_layout(scope, owner).column_shapes == ((3,),)
            if case == "comp-then-zip":
                (loop,) = (
                    item for _node, item in G.nodes(data=True)
                    if isinstance(item.get("expr_obj"), ast.For)
                    and isinstance(item["expr_obj"].iter, ast.Call)
                    and isinstance(item["expr_obj"].iter.func, ast.Name)
                    and item["expr_obj"].iter.func.id == "zip"
                )
                edge = loop["attributes"]["loop_target_bindings"]["edge"]
                assert concordant_shape_transformation_state(scope, edge) is None
        else:
            assert all(concordant_shape_transformation_state(scope, target) is None for target in ids)
        raise Observed()

    monkeypatch.setattr(planner, "_publish_exact_zip_loop_target_descriptors", observe)
    with pytest.raises(Observed):
        lower_ast_source_to_ssa(
            source, "root", name="youngman_comp_pairs", extraction_contract=contract,
            python_bindings={"AbstractTensor": AbstractTensor},
            progress=lambda _: None, progress_bars=False,
        )
