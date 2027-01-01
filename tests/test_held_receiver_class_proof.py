"""A method called through a field still receives the constructed object."""

from pathlib import Path

from src.compiler.concordance_declarations import (
    CLASS_DECLARATION, SOURCE_CALL_ACTUAL_FORMAL, SOURCE_CALL_OBJECT_ALIAS,
    SOURCE_LITERAL_VALUE,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.source_constructor_field_demand import source_value_class_declaration
from src.compiler.source_field_state_transfer import post_receiver_field_transfers


CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"


def test_imported_held_receiver_carries_its_own_class_declaration(tmp_path, monkeypatch):
    module = "held_receiver_example"
    authored = tmp_path / f"{module}.py"
    authored.write_text('''
class Reader:
    def __init__(self, precision):
        self.precision = precision

    def read(self):
        return self.inner()

    def inner(self):
        return self.precision

class Owner:
    def __init__(self, precision):
        self.component = Reader(precision)

    def use(self):
        return self.component.read()
''', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    graphs = []
    lower_ast_source_to_ssa(
        f"from {module} import Owner\n"
        "def root():\n"
        "    obj = Owner('float32')\n"
        "    return obj.use()\n",
        "root", extraction_contract=ExtractionContract(CONTRACT).with_sources(
            ((module, authored),),
        ),
        resolved_process_graph_sink=graphs.append,
        stop_after_compilation_unit_plan=True, progress=lambda _: None,
    )
    parent, = graphs
    book = parent.G.graph["compilation_unit_identity_book"]
    bindings = book.page(SOURCE_CALL_ACTUAL_FORMAL)
    aliases = book.page(SOURCE_CALL_OBJECT_ALIAS)
    row, = (
        row for row in bindings.rows()
        if row[0] == (module, "Owner.use") and row[2] == (module, "Reader.read")
        and bindings.latest(row)[2] == "self"
    )
    alias = aliases.latest(row)
    assert alias is not None
    assert alias[0] == bindings.latest(row)[0]
    held = book.latest_ref(CLASS_DECLARATION, (module, "Reader"))
    assert held is not None
    assert alias[4] == source_value_class_declaration(book, alias[3]) == held

    post_receiver_field_transfers(book)
    inner, = (key for key in aliases.rows() if key[2] == (module, "Reader.inner"))
    scope = aliases.latest(inner)[1].row[0]
    literals = book.page(SOURCE_LITERAL_VALUE)
    assert {literals.latest(key) for key in literals.rows() if key[0] == scope} == {"float32"}
