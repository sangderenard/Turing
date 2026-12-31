import ast

from src.common.tensors.topological_reducer import fork_operand_position_scope
from src.compiler.concordance_declarations import SOURCE_ACTIVITY_NODE
from src.compiler.control_activity import binding
from src.compiler.identity_concordance import begin_identity_book, end_identity_book
from src.compiler.source_control_ingestion import ingest_control_activity
from src.compiler.source_exception_ingestion import _copy_source
from src.transmogrifier.graph.graph_express2 import (
    ProcessGraph, _annotate_visual_source_owners, post_source_span,
)


def test_control_activity_follows_registered_source_copy_past_path_reuse():
    scope = ("test.control", "entry")
    tree = ast.parse("def entry(flag):\n    if flag:\n        value = 1\n")
    _annotate_visual_source_owners(tree, module_name=scope[0])
    branch = tree.body[0].body[0]

    book, token = begin_identity_book()
    try:
        graph = ProcessGraph(materialize_memory=False)
        graph.G.graph["ingestion_value_scope"] = book.mint_scope("test-control-ingestion")
        owner = post_source_span(None, branch)
        branch_id, _ = graph.ensure_node(branch)
        fork_operand_position_scope(graph, (branch_id,), "test source activity")

        rewritten = _copy_source(tree)
        definition = rewritten.body[0]
        replacement = ast.parse("value = 0").body[0]
        definition.body.insert(0, replacement)
        _annotate_visual_source_owners(rewritten, module_name=scope[0])
        unrelated = post_source_span(None, replacement)
        assert unrelated.row == owner.row and unrelated != owner

        ingest_control_activity(graph, definition, scope)

        points, _ = binding(graph, branch_id, book=book, scope=scope)
        assert points[0].row == (scope, owner, "enter")
        assert book.latest_ref(SOURCE_ACTIVITY_NODE, (scope, owner, "select")) is not None
        assert book.latest_ref(SOURCE_ACTIVITY_NODE, (scope, unrelated, "select")) is None
    finally:
        end_identity_book(token)
