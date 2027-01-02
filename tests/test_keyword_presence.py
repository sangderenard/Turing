"""Only the body guarded by known keyword absence may leave source pursuit."""

from src.common.tensors.abstraction_methods.random import RANDOM_KIND
from src.compiler.concordance_declarations import SOURCE_PURSUIT_ACTIVATION
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import current_identity_book


def _pack(n: int, **options):
    requires_grad = bool(options.pop("requires_grad", False))
    tape = options.pop("tape", None)
    options = dict(options)
    options.setdefault("batch_size", n)
    if "kind" not in options:
        options["kind"] = RANDOM_KIND.CSPRNG
    return n


def _fallback(n: int):
    return n - 1


def _guard(n: int, **options):
    if "kind" not in options:
        return _fallback(n)
    return n


def _lower(fn, expression):
    books = []
    policy = ExtractionContract("extraction_contracts/program_extraction.yaml").with_sources(
        [(__name__, __file__)]
    )
    lower_ast_source_to_ssa(
        f"def root():\n    return {expression}\n", "root", name="keyword_presence",
        python_bindings={"pack": fn, "Kind": RANDOM_KIND}, extraction_contract=policy,
        resolved_process_graph_sink=lambda _graph: books.append(current_identity_book()),
        stop_after_compilation_unit_plan=True,
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    book, = books
    return book


def test_present_keyword_survives_other_writes_and_copy():
    book = _lower(_pack, "pack(3, kind=Kind.PRNG)")
    from src.compiler.concordance_declarations import SOURCE_KEYWORD_MEMBERSHIP_ARM

    decisions = book.page(SOURCE_KEYWORD_MEMBERSHIP_ARM)
    row, = decisions.rows()
    assert decisions.latest(row) == (1, ("kind",))


def test_differing_keyword_packs_keep_the_general_body():
    book = _lower(_guard, "pack(3, kind=Kind.PRNG) + pack(7)")
    assert book.latest_ref(SOURCE_PURSUIT_ACTIVATION, (__name__, "_fallback")) is not None
