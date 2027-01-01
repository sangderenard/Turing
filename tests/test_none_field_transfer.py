"""A proven None survives receiver transfer, an unknown value does not."""

from pathlib import Path

from src.compiler.concordance_declarations import (
    CANONICAL_VALUE, PROCESS_GRAPH_OPERANDS, REDUCER_FIELD_STATE,
    SOURCE_CALL_FIELD_STATE_TRANSFER, SOURCE_CALL_OBJECT_ALIAS, SOURCE_LITERAL_VALUE,
    SOURCE_PARAMETER_DEFAULT, FieldStateKind,
)
from src.compiler.concorded_literals import MISSING, literal_from_identity
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.glsl_deployment_strategy import _source_call_default_reader
from src.compiler.identity_concordance import current_identity_book
from src.compiler.source_field_state_transfer import post_receiver_field_transfers


CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"


def test_omitted_none_reaches_the_read_but_unknown_and_competing_actuals_do_not(
    tmp_path, monkeypatch,
):
    module = "receiver_optional_fields"
    authored = tmp_path / f"{module}.py"
    authored.write_text("""\
class Holder:
    def __init__(self, runtime, optional=None, variant=None):
        self.dynamic = runtime
        self.omitted = optional
        self.competing = variant

    def read(self):
        return self.dynamic, self.omitted, self.competing
""", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    observed = {}

    def inspect_plan(graph):
        book = current_identity_book()
        post_receiver_field_transfers(book, omitted_default=_source_call_default_reader(graph))
        aliases = book.page(SOURCE_CALL_OBJECT_ALIAS)
        receiver, = {
            (aliases.latest(row)[1].row[0], row[3])
            for row in aliases.rows() if row[2] == (module, "Holder.read")
        }
        states = book.page(REDUCER_FIELD_STATE)
        for field in ("dynamic", "omitted", "competing"):
            state = states.latest((*receiver, field))
            assert state.kind is FieldStateKind.OBSERVED
            assert state.value.page == CANONICAL_VALUE
            observed[field] = literal_from_identity(book, state.value)
        assert observed["dynamic"] == observed["competing"] == (MISSING, ())
        value, proof = observed["omitted"]
        assert value is None
        literal, = proof
        assert literal.page == SOURCE_LITERAL_VALUE
        causes = {source for source, _ in book.edges_into(literal)}
        assert book.latest_ref(
            SOURCE_PARAMETER_DEFAULT, ((module, "Holder.__init__"), "optional"),
        ) in causes
        assert sum(cell.page == PROCESS_GRAPH_OPERANDS for cell in causes) == 2
        assert any(cell.page == SOURCE_CALL_FIELD_STATE_TRANSFER for cell in causes)

    lower_ast_source_to_ssa(
        f"from {module} import Holder\n"
        "def root(runtime: int):\n"
        "    left = Holder(runtime)\n"
        "    right = Holder(runtime, variant=7)\n"
        "    return left.read(), right.read()\n",
        "root", extraction_contract=ExtractionContract(CONTRACT).with_sources(((module, authored),)),
        resolved_process_graph_sink=inspect_plan, stop_after_compilation_unit_plan=True,
        progress=lambda _: None, progress_bars=False,
    )
    assert set(observed) == {"dynamic", "omitted", "competing"}
