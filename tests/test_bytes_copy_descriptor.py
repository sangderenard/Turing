from src.common.tensors.compression import octet_lz
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.project_compilation_product import (
    DEFAULT_PROJECT_EXTRACTION_CONTRACT,
)

def test_bytes_copies_retain_octet_descriptor_through_concat_and_call():
    source = (
        "def head_of(octets):\n"
        "    return _int(octets[1:][0])\n\n\n"
        "def root(data: bytes, dictionary: bytes):\n"
        "    data, dictionary = bytes(data), bytes(dictionary)\n"
        "    octets = _tensor(dictionary + data)\n"
        "    return head_of(octets)\n"
    )
    module, _, _ = lower_ast_source_to_ssa(
        source, "root",
        python_bindings={"_tensor": octet_lz._tensor, "_int": octet_lz._int},
        extraction_contract=DEFAULT_PROJECT_EXTRACTION_CONTRACT,
        name="bytes_rebind",
    )
    receivers = [
        function.args[0]
        for name, function in module.functions.items()
        if "___int__specialized" in name and "planned_region" not in name
    ]
    assert receivers
    assert all(str(arg.dtype) == "int64" for arg in receivers)


def test_bytes_length_does_not_inherit_scalar_operand_without_result_abi():
    from src.common.tensors.topological_reducer import _source_numeric_scope
    from src.compiler.concordance_declarations import INGESTION, INGEST_SOURCE, SOURCE_VALUE_CLASS
    from src.compiler.glsl_deployment_strategy import (
        _concorded_value_type_descriptor, _tensor_descriptor_rule,
    )
    from src.compiler.identity_concordance import Mode, Novel, begin_identity_book, end_identity_book
    from src.transmogrifier.graph.graph_express2 import ProcessGraph

    graph = ProcessGraph(materialize_memory=False)
    graph.G.graph["function_name"] = "bytes_from_length"
    scalar = {"shape": (), "dtype": "int64", "rank": 0}
    graph.G.add_node(0, type="Input", op="input", value_id=0,
                     tensor=scalar, parents=[],
                     attributes={"binding_kind": "parameter", "binding_name": "length"})
    graph.G.add_node(1, type="Call", op="Call", value_id=1, parents=[(0, "arg:0")],
                     attributes={"extraction_contract": {"identity": "builtins.bytes"}})
    graph.G.add_edge(0, 1)
    book, token = begin_identity_book()
    try:
        book.post(
            SOURCE_VALUE_CLASS, (_source_numeric_scope(graph.G), 0),
            ("builtins.int", 1, "length formal"), stage=INGESTION,
            provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD,
        )
        assert _tensor_descriptor_rule(graph, 0) == scalar
        assert _concorded_value_type_descriptor(graph, 1) is None
        result = _tensor_descriptor_rule(graph, 1)
        assert result is None or result["rank"] == 1
    finally:
        end_identity_book(token)
