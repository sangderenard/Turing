"""Projected source classes keep their authored declaration identities."""

import ast
import copy
import inspect

import pytest

from src.common.tensors.compression.bitstream import PackedBitstream
from src.common.tensors.compression.huffman import CanonicalHuffmanTable
from src.compiler.concordance_declarations import (
    CLASS_DECLARATION, CLASS_FIELD_DECLARATION, CLASS_METHOD_DECLARATION,
    SOURCE_RECORD_VIEW_SCHEMA,
)
from src.compiler.fortran_c_shell import _authored_dataclass_record_views
from src.compiler.identity_concordance import begin_identity_book, end_identity_book
from src.transmogrifier.graph.graph_express2 import (
    _class_schema_from_ast, _stamp_reference_class_identity,
)


def test_sequence_field_class_uses_its_declaring_module(monkeypatch):
    import sys
    from types import ModuleType
    from src.common.tensors.topological_reducer import (
        _concord_source_value_class, _field_element_class_declaration,
    )
    from src.compiler.identity_concordance import Derived
    from src.compiler.compressed_tiles import CompressedTable, CompressedTile

    book, token = begin_identity_book()
    try:
        for target in (CompressedTable, CompressedTile):
            definition = ast.parse(inspect.getsource(target)).body[0]
            _stamp_reference_class_identity(target, definition)
            _class_schema_from_ast(definition)
        module = ModuleType("other_sequence_fields")
        monkeypatch.setitem(sys.modules, module.__name__, module)
        module.ImportedTile = CompressedTile
        source = (
            "class CompressedTile: pass\n"
            "class Owner:\n"
            "    def __init__(self, shadow):\n"
            "        self.rows: list[CompressedTile] = []\n"
            "        self.imported: list[ImportedTile] = []\n"
            "        self.local: list[shadow] = []\n"
        )
        exec(source, vars(module))
        module.shadow = CompressedTile
        for definition in ast.parse(source).body:
            _stamp_reference_class_identity(vars(module)[definition.name], definition)
            _class_schema_from_ast(definition)

        def resolve(owner, field, spelling):
            cell = book.latest_ref(
                CLASS_FIELD_DECLARATION, (owner.__module__, owner.__qualname__, field),
            )
            return _field_element_class_declaration(book, cell, spelling)

        real = book.latest_ref(CLASS_DECLARATION, (CompressedTile.__module__, "CompressedTile"))
        other = book.latest_ref(CLASS_DECLARATION, (module.__name__, "CompressedTile"))
        assert real is not None and other is not None and real != other
        assert resolve(CompressedTable, "_tiles", "CompressedTile") == real
        assert resolve(module.Owner, "rows", "CompressedTile") == other
        assert resolve(module.Owner, "imported", "ImportedTile") == real
        assert resolve(module.Owner, "local", "shadow") is None

        scope = (module.__name__, "consume")
        _concord_source_value_class(scope, 7, ".".join(real.row),
                                   source="actual", provenance=Derived((real,)))
        with pytest.raises(ValueError, match="source value class concordance disagreement"):
            _concord_source_value_class(scope, 7, ".".join(other.row),
                                       source="receiver", provenance=Derived((other,)))
    finally:
        end_identity_book(token)


def test_projected_packet_schema_keeps_authored_field_cells():
    book, token = begin_identity_book()
    try:
        definition = ast.parse(inspect.getsource(PackedBitstream)).body[0]
        _stamp_reference_class_identity(PackedBitstream, definition)
        original = _class_schema_from_ast(definition)
        row = (PackedBitstream.__module__, PackedBitstream.__qualname__)
        assert original["class_identity"] == row[1]
        fields = {
            field: book.latest_ref(CLASS_FIELD_DECLARATION, (*row, field))
            for field in ("octets", "valid_bits", "symbol_offsets", "symbol_lengths")
        }
        assert all(fields.values())

        # Run54's pursued ClassDef contains the original field statements,
        # without the docstring/methods, and carries this same live identity.
        projected = copy.deepcopy(definition)
        projected.body = [item for item in projected.body
                          if isinstance(item, ast.AnnAssign)]
        projected._python_source_identity = row
        schemas = {}
        _authored_dataclass_record_views(
            ast.Module(body=[projected], type_ignores=[]),
            projection_schemas=schemas, carried_declarations=True,
        )
        assert schemas[PackedBitstream.__name__]["source_record_view_schema"] == row
        schema_ref = book.latest_ref(SOURCE_RECORD_VIEW_SCHEMA, row)
        assert schema_ref is not None
        schema_causes = {source for source, _ in book.edges_into(schema_ref)}
        for field, authored in fields.items():
            assert book.latest_ref(CLASS_FIELD_DECLARATION, (*row, field)) == authored
            assert authored in schema_causes
            assert authored not in {source for source, _ in book.edges_into(authored)}
        assert book.latest_ref(
            CLASS_DECLARATION, (row[0], ".".join(row)),
        ) is None
    finally:
        end_identity_book(token)


def test_pursued_huffman_method_keeps_its_declaration_and_global_map_label():
    book, token = begin_identity_book()
    try:
        definition = ast.parse(inspect.getsource(CanonicalHuffmanTable)).body[0]
        _stamp_reference_class_identity(CanonicalHuffmanTable, definition)
        _class_schema_from_ast(definition)
        owner = (CanonicalHuffmanTable.__module__, CanonicalHuffmanTable.__qualname__)
        row = (*owner, "from_code_lengths")
        declaration = book.latest_ref(CLASS_METHOD_DECLARATION, row)
        assert declaration is not None
        original = book.page(CLASS_METHOD_DECLARATION).latest(row)
        projected = copy.deepcopy(definition)
        projected.body = [item for item in projected.body
                          if not (isinstance(item, ast.Expr)
                                  and isinstance(item.value, ast.Constant)
                                  and isinstance(item.value.value, str))]
        projected._python_source_identity = owner
        for member in projected.body:
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                member._python_source_identity = (
                    owner[0], f"{owner[1]}.{member.name}",
                )
        schema = _class_schema_from_ast(projected)
        assert book.latest_ref(CLASS_METHOD_DECLARATION, row) == declaration
        assert book.page(CLASS_METHOD_DECLARATION).latest(row) == original
        method = next(item for item in schema["methods"]
                      if item["name"] == "from_code_lengths")
        assert method["graph_identity"] == ".".join((*owner, "from_code_lengths"))
        assert declaration not in {source for source, _ in book.edges_into(declaration)}
    finally:
        end_identity_book(token)


@pytest.mark.parametrize("module,qualname", (
    ("first_module", "Outer.Payload"),
    ("second_module", "Outer.Payload"),
    ("first_module", "Other.Payload"),
))
def test_pursued_class_keeps_lexical_qualification(module, qualname):
    book, token = begin_identity_book()
    try:
        definition = ast.parse("class Payload:\n    count: int\n").body[0]
        definition._turing_source_module = module
        definition._turing_source_qualname = qualname
        _class_schema_from_ast(definition)
        row = (module, qualname)
        declaration = book.latest_ref(CLASS_DECLARATION, row)
        field = book.latest_ref(CLASS_FIELD_DECLARATION, (*row, "count"))
        assert declaration is not None and field is not None
        definition._python_source_identity = row
        pursued = _class_schema_from_ast(definition, carried_declarations=True)
        # Map IR needs its global object label; the declaration has the same
        # source owner and field cells under either source representation.
        assert pursued["class_identity"] == f"{module}.{qualname}"
        assert pursued["class_node_id"][:2] == row
        assert book.latest_ref(CLASS_DECLARATION, row) == declaration
        assert book.latest_ref(CLASS_FIELD_DECLARATION, (*row, "count")) == field
        assert book.latest_ref(CLASS_DECLARATION,
                               (module, pursued["class_identity"])) is None
    finally:
        end_identity_book(token)

@pytest.mark.parametrize("binding", ("unique", "local", "imported"))
def test_projected_constructor_class_matches_authored_method_receiver(binding):
    from src.common.tensors.topological_reducer import reduce_abstract_tensor_topology
    from src.compiler.concordance_declarations import (
        SOURCE_CALL_ACTUAL_FORMAL, SOURCE_FUNCTION_REACHABILITY, SOURCE_VALUE_CLASS,
    )
    from src.compiler.source_constructor_field_demand import source_constructor_declaration
    from src.transmogrifier.graph.graph_express2 import ProcessGraph

    tree = ast.parse("""
class Counter:
    def __init__(self, start: int):
        self.start: int = start

    def read(self) -> int:
        return self.start

def root(start: int) -> int:
    counter = Counter(start)
    return counter.read()
""")
    class_def, root = tree.body
    root._source_pursuit_active = True
    module = "test_projected_counter"
    class_def._python_source_identity = (module, "Counter")
    if binding != "unique":
        other_module = "other_projected_counter"
        other = ast.parse("class Counter: pass").body[0]
        other._python_source_identity = (other_module, "Counter")
        tree.body.append(other)
        root._python_source_identity = (
            other_module if binding == "imported" else module, "root",
        )
        if binding == "imported":
            namespace = {"__name__": module}
            exec(compile(ast.Module(body=[class_def], type_ignores=[]),
                         "<authored-counter>", "exec"), namespace)
            root._python_bindings = {"Counter": namespace["Counter"]}
    for method in class_def.body:
        method._python_source_identity = (module, f"Counter.{method.name}")

    book, token = begin_identity_book()
    try:
        graph = ProcessGraph(materialize_memory=False)
        graph.build_from_ast(tree)
        reduce_abstract_tensor_topology(graph)
        declaration = book.latest_ref(CLASS_DECLARATION, (module, "Counter"))
        page = book.page(SOURCE_VALUE_CLASS)
        constructions = tuple(
            book.latest_ref(SOURCE_VALUE_CLASS, row)
            for row in page.rows()
            if row[0][1] == "root"
            and page.latest(row)[2] == "source class construction"
        )
        assert constructions
        for construction in constructions:
            assert page.latest(construction.row)[:2] == (f"{module}.Counter", 1)
        reachability = book.page(SOURCE_FUNCTION_REACHABILITY)
        init_reach, = (
            row for row in reachability.rows()
            if row[0][1] == "root" and row[2] == (module, "Counter.__init__")
        )
        construction = book.latest_ref(SOURCE_VALUE_CLASS, init_reach[:2])
        assert declaration is not None
        assert source_constructor_declaration(book, construction) == declaration
        actual_formal, = (
            row for row in book.page(SOURCE_CALL_ACTUAL_FORMAL).rows()
            if row[0] == construction.row[0] and row[2] == (module, "Counter.read")
        )
        receiver = book.latest_ref(SOURCE_VALUE_CLASS, (actual_formal[2], actual_formal[3]))
        assert page.latest(receiver.row)[:2] == (f"{module}.Counter", 1)
        assert construction in {cause for cause, _ in book.edges_into(receiver)}
    finally:
        end_identity_book(token)


@pytest.mark.parametrize(
    ("actual", "expected"),
    (("7", 7), ("'float32'", "float32"), ("", "float64"), ("runtime", None)),
)
def test_imported_constructor_field_reaches_nested_method_after_static_callee_elision(
    tmp_path, monkeypatch, actual, expected,
):
    from src.common.tensors.topological_reducer import reduce_abstract_tensor_topology
    from src.compiler.concordance_declarations import (
        PROCESS_GRAPH_OPERANDS, SOURCE_CALL_ACTUAL_FORMAL,
        SOURCE_CALL_OBJECT_ALIAS, SOURCE_FUNCTION_REACHABILITY,
        SOURCE_LITERAL_VALUE, SOURCE_PARAMETER_MEMORY_CONTRACT,
    )
    from src.compiler.source_field_state_transfer import post_receiver_field_transfers
    from src.compiler.glsl_deployment_strategy import _source_call_default_reader
    from src.compiler.compilation_units import record_compilation_unit_plan
    from src.compiler.project_compilation_product import (
        _dump_resolved_process_graph, _dump_scoped_resolved_process_graph,
        _load_pickle_artifact, project_process_graph_acceptance,
    )
    from src.transmogrifier.graph.graph_express2 import ProcessGraph

    module = "imported_counter_for_static_constructor"
    (tmp_path / f"{module}.py").write_text(
        "class Counter:\n"
        "    def __init__(self, start='float64'):\n"
        "        self.start = start\n"
        "    def read(self):\n"
        "        return self._read()\n"
        "    def _read(self):\n"
        "        return self.start\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    book, token = begin_identity_book()
    try:
        graph = ProcessGraph(materialize_memory=False)
        graph.build_from_ast(
            f"from {module} import Counter\n"
            f"def root({'runtime' if actual == 'runtime' else ''}):\n"
            f"    counter = Counter({actual})\n"
            "    return counter.read()\n",
            resolve_unresolved_parents=True,
            pursuit_roots=("root",),
        )
        reduce_abstract_tensor_topology(graph)
        constructor_scope = (module, "Counter.__init__")
        root = graph.function_table.entry("root").graph
        call_id, = (
            node_id for node_id, node in root.G.nodes(data=True)
            if isinstance(node.get("expr_obj"), ast.Call)
            and isinstance(node["expr_obj"].func, ast.Name)
            and node["expr_obj"].func.id == "Counter"
        )
        operands = book.page(PROCESS_GRAPH_OPERANDS).latest(
            (root.G.graph["operand_position_scope"], call_id)
        )
        assert tuple(role for _, role in operands) == (("arg:0",) if actual else ())
        reachability = book.page(SOURCE_FUNCTION_REACHABILITY)
        reach, = (
            row for row in reachability.rows()
            if row[0][1] == "root" and row[1:] == (call_id, constructor_scope)
        )
        actual_formal = book.page(SOURCE_CALL_ACTUAL_FORMAL)
        assert bool(any(
            row[:3] == reach and actual_formal.latest(row)[2] == "start"
            for row in actual_formal.rows()
        )) == bool(actual)
        memory = book.latest_ref(
            SOURCE_PARAMETER_MEMORY_CONTRACT, (constructor_scope, "self"),
        )
        assert memory is not None
        aliases = book.page(SOURCE_CALL_OBJECT_ALIAS)
        alias, = (row for row in aliases.rows() if row[:3] == reach)
        assert aliases.latest(alias)[2] == memory
        nested_alias, = (
            row for row in aliases.rows()
            if row[0] == (module, "Counter.read")
            and row[2] == (module, "Counter._read")
        )
        references = [entry.reference.address for entry in graph.function_table if entry.graph is not None]
        full = project_process_graph_acceptance(graph, references, book=book)
        graph.G.graph['compilation_unit_identity_book'] = full
        full_path = tmp_path / 'full.pkl'
        with full_path.open('wb') as stream:
            _dump_resolved_process_graph(graph, stream)
        restored = _load_pickle_artifact(full_path).G.graph['compilation_unit_identity_book']
        for page, row in ((SOURCE_FUNCTION_REACHABILITY, reach),
                          (SOURCE_CALL_OBJECT_ALIAS, alias),
                          (SOURCE_CALL_OBJECT_ALIAS, nested_alias)):
            assert restored.latest_ref(page, row) == book.latest_ref(page, row)
        default_reader = _source_call_default_reader(graph)
        assert post_receiver_field_transfers(restored, omitted_default=default_reader) == int(expected is not None)

        units = record_compilation_unit_plan(graph).to_mapping()['units']
        reader, = (entry.reference.address for entry in graph.function_table
                   if str(entry.qualified_name).endswith('Counter._read'))
        read_unit, = (index for index, unit in enumerate(units)
                      if reader in unit['function_references'])
        scoped_path = tmp_path / 'scoped.pkl'
        with scoped_path.open('wb') as stream:
            _dump_scoped_resolved_process_graph(graph, units, read_unit, stream)
        scoped = _load_pickle_artifact(scoped_path).G.graph['compilation_unit_identity_book']
        assert scoped.latest_ref(SOURCE_CALL_OBJECT_ALIAS, nested_alias) is None
        assert post_receiver_field_transfers(scoped) == 0

        assert post_receiver_field_transfers(book, omitted_default=default_reader) == int(expected is not None)
        nested_receiver = aliases.latest(nested_alias)[1]
        literals = book.page(SOURCE_LITERAL_VALUE)
        assert {
            literals.latest(row) for row in literals.rows() if row[0] == nested_receiver.row[0]
        } == ({expected} if expected is not None else set())
    finally:
        end_identity_book(token)


@pytest.mark.parametrize("case", ("projected", "local", "different"))
def test_name_call_prefers_exact_return_class_declaration(case):
    from src.common.tensors.topological_reducer import reduce_abstract_tensor_topology
    from src.compiler.concordance_declarations import (
        FUNCTION_RETURN_ANNOTATION, SOURCE_CALL_RESULT_IDENTITY,
    )
    from src.transmogrifier.graph.graph_express2 import ProcessGraph

    tree = ast.parse("""
class SpillResult:
    def __init__(self, cells_dropped: int):
        self.cells_dropped: int = cells_dropped

def spill_pages(value: int) -> SpillResult:
    return SpillResult(value)

def relay(value: int):
    return spill_pages(value)

def root(value: int) -> int:
    result = relay(value)
    return result.cells_dropped
""")
    cls, factory, _relay, root = tree.body
    module = "projected_spill"
    if case != "local":
        cls._python_source_identity = (module, "SpillResult")
        cls.body[0]._python_source_identity = (module, "SpillResult.__init__")
        factory._python_source_identity = (module, "spill_pages")
    if case == "different":
        other = ast.parse("class OtherResult: pass").body[0]
        tree.body.insert(1, other)
        factory.body[0].value.func.id = "OtherResult"
    root._source_pursuit_active = True

    book, token = begin_identity_book()
    try:
        graph = ProcessGraph(materialize_memory=False)
        graph.build_from_ast(tree)
        if case == "different":
            with pytest.raises(ValueError, match="source call result identity concordance disagreement"):
                reduce_abstract_tensor_topology(graph)
            return
        reduce_abstract_tensor_topology(graph)
        page = book.page(SOURCE_CALL_RESULT_IDENTITY)
        rows = tuple(row for row in page.rows() if row[0][1] == "relay")
        assert rows
        expected = f"{module}.SpillResult" if case == "projected" else "SpillResult"
        address, = {page.latest(row)[0] for row in rows}
        for row in rows:
            assert page.latest(row) == (address, expected, 1)
        if case == "projected":
            declaration = book.latest_ref(CLASS_DECLARATION, (module, "SpillResult"))
            annotation = book.latest_ref(FUNCTION_RETURN_ANNOTATION, (module, "spill_pages"))
            assert declaration is not None and annotation is not None
            assert any(
                {declaration, annotation} <= {
                    cause for cause, _ in book.edges_into(
                        book.latest_ref(SOURCE_CALL_RESULT_IDENTITY, row)
                    )
                }
                for row in rows
            )
    finally:
        end_identity_book(token)


@pytest.mark.parametrize("different", (False, True))
def test_lexical_method_result_uses_its_exact_declared_class(different):
    from src.common.tensors.topological_reducer import reduce_abstract_tensor_topology
    from src.compiler.concordance_declarations import (
        CALLABLE_IDENTITY, FUNCTION_RETURN_ANNOTATION, SOURCE_CALL_RESULT_IDENTITY,
    )
    from src.transmogrifier.graph.graph_express2 import ProcessGraph

    tree = ast.parse("""
class Ref:
    def __init__(self, row: int):
        self.row: int = row

class Book:
    def _post(self, row: int) -> Ref:
        return Ref(row)

    def _post_taking_readers(self, row: int) -> tuple[Ref, list]:
        target = self._post(row)
        return target, []

def root(row: int):
    return Book()._post_taking_readers(row)
""")
    ref, owner, root = tree.body
    module = "projected_ref"
    for definition in (ref, owner):
        definition._python_source_identity = (module, definition.name)
        for method in definition.body:
            method._python_source_identity = (module, f"{definition.name}.{method.name}")
    if different:
        other = ast.parse("class OtherRef: pass").body[0]
        tree.body.insert(1, other)
        owner.body[0].body[0].value.func.id = "OtherRef"
    root._source_pursuit_active = True

    book, token = begin_identity_book()
    try:
        graph = ProcessGraph(materialize_memory=False)
        graph.build_from_ast(tree)
        if different:
            with pytest.raises(ValueError, match="source call result identity concordance disagreement"):
                reduce_abstract_tensor_topology(graph)
            return
        reduce_abstract_tensor_topology(graph)
        scope = (module, "Book._post_taking_readers")
        page = book.page(SOURCE_CALL_RESULT_IDENTITY)
        selected = book.page(CALLABLE_IDENTITY)
        rows = tuple(row for row in page.rows() if row[0] == scope)
        assert rows
        annotation = book.latest_ref(FUNCTION_RETURN_ANNOTATION, (module, "Book._post"))
        declaration = book.latest_ref(CLASS_DECLARATION, (module, "Ref"))
        assert annotation is not None and declaration is not None
        address, = {page.latest(row)[0] for row in rows}
        assert all(page.latest(row) == (address, f"{module}.Ref", 1) for row in rows)
        bound_rows = tuple(row for row in rows if selected.latest(row) is not None)
        assert bound_rows and all(selected.latest(row) == address for row in bound_rows)
        assert any(
            {annotation, declaration, book.latest_ref(CALLABLE_IDENTITY, row)} <= {
                cause for cause, _ in book.edges_into(
                    book.latest_ref(SOURCE_CALL_RESULT_IDENTITY, row)
                )
            }
            for row in bound_rows
        )
        outer = tuple(page.latest(row)[1] for row in page.rows() if row[0][1] == "root")
        assert outer and set(outer) == {"builtins.tuple"}
    finally:
        end_identity_book(token)
