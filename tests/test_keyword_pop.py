"""An absent keyword pop feeds the exact default to an ordinary source call."""

from src.common.tensors.abstraction_methods.random import RANDOM_KIND
from src.compiler.concordance_declarations import SOURCE_CALL_ACTUAL_FORMAL, SOURCE_SPAN
from src.compiler.concorded_literals import MISSING, literal_from_identity
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import current_identity_book


def _receive(*, enabled, tape):
    if enabled:
        return 1
    if tape is None:
        return 2
    return 3


def _pack(**options):
    enabled = bool(options.pop("enabled", False))
    tape = options.pop("tape", None)
    return _receive(enabled=enabled, tape=tape)


def _changed(**options):
    def bool(value):
        return not value
    enabled = bool(options.pop("enabled", False))
    options.setdefault("tape", 7)
    tape = options.pop("tape", None)
    return _receive(enabled=enabled, tape=tape)


def _lower(fn, expression):
    books = []
    policy = ExtractionContract("extraction_contracts/program_extraction.yaml").with_sources(
        [(__name__, __file__)]
    )
    lower_ast_source_to_ssa(
        f"def root():\n    return {expression}\n", "root", name="keyword_pop",
        python_bindings={"pack": fn, "Kind": RANDOM_KIND}, extraction_contract=policy,
        resolved_process_graph_sink=lambda _graph: books.append(current_identity_book()),
        stop_after_compilation_unit_plan=True,
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    book, = books
    bindings = book.page(SOURCE_CALL_ACTUAL_FORMAL)
    values = {}
    for row in bindings.rows():
        if row[0] != (fn.__module__, fn.__qualname__) or row[2] != (__name__, "_receive"):
            continue
        actual, role, name, *_ = bindings.latest(row)
        assert role == f"kw:{name}"
        values[name] = literal_from_identity(book, actual)
    assert set(values) == {"enabled", "tape"}
    return book, values


def test_absent_pop_literals_reach_both_keyword_actuals():
    book, values = _lower(_pack, "pack(kind=Kind.PRNG)")
    assert values["enabled"][0] is False and values["enabled"][1]
    assert values["tape"][0] is None and values["tape"][1]
    from src.compiler.concordance_declarations import SOURCE_KEYWORD_POP_DEFAULT

    page = book.page(SOURCE_KEYWORD_POP_DEFAULT)
    assert {page.latest(row)[0] for row in page.rows()} == {"enabled", "tape"}
    for row in page.rows():
        proof = book.latest_ref(SOURCE_KEYWORD_POP_DEFAULT, row)
        key, keys, default, wrapper = page.latest(row)
        assert keys == ("kind",)
        assert (wrapper is not None) == (key == "enabled")
        assert default in {cell for cell, _ in book.edges_into(proof)}
        assert any(cell.page == SOURCE_SPAN
                   and book.page(SOURCE_SPAN).cell(cell.row, cell.column).kind == "Constant"
                   for cell, _ in book.edges_out_of(proof))


def test_second_caller_with_explicit_keys_reopens_the_pops():
    _, values = _lower(_pack, "pack(kind=Kind.PRNG) + pack(kind=Kind.PRNG, enabled=True, tape=7)")
    assert values["enabled"][0] is MISSING
    assert values["tape"][0] is MISSING


def test_shadowed_bool_and_preceding_write_are_not_defaults():
    book, _ = _lower(_changed, "pack(kind=Kind.PRNG)")
    from src.compiler.concordance_declarations import SOURCE_KEYWORD_POP_DEFAULT

    assert not tuple(book.page(SOURCE_KEYWORD_POP_DEFAULT).rows())
