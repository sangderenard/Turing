"""A shared ``proven_literal`` row binds only to a copy it holds for.

``proven_literal`` is keyed by (plain function name, value id), so every
specialization of one function shares a row.  Program: GLSL
``uint bump(uint x) { return x + 1u; }`` called as ``bump(uint(k))`` and as
``bump(7u)``.  The proof of ``x + 1u`` == 8 cites copy fork 1 while the Const
is made in fork 4; both forks specialize ``x`` = 7u, so the proof holds for
fork 4.  A sibling with the same literal and the same value ids but another
specialization fact must not lend its proof (issue 250c1b07, review fabd0c85
comment 998).
"""
from collections import namedtuple

from src.compiler.concordance_declarations import (
    CANONICAL_VALUE, PLANNER_SPECIALIZATION_PAGE, PROVEN_LITERAL,
    SCOPE_ORIGIN, ScopeFork, SpecializationFact, SpecializationSource,
)
from src.compiler.concorded_literals import proven_literal_copy_scope

Cell = namedtuple("Cell", "page row column")
SOURCE = ("lexical_reads:bump", 0)
FORK = {n: ("lexical_reads:bump|fork", n) for n in range(5)}


class _Page:
    def __init__(self, book, page):
        self.book, self.page = book, page

    def cell(self, row, _column):
        return self.book.facts[(self.page.name, row)]


class _Book:
    def __init__(self):
        self.facts, self.edges = {}, {}

    def post(self, page, row, fact, causes=()):
        self.facts[(page.name, row)] = fact
        cell = Cell(page, row, 0)
        self.edges[cell] = list(causes)
        return cell

    def latest_ref(self, page, row):
        return Cell(page, row, 0) if (page.name, row) in self.facts else None

    def edges_into(self, cell):
        return [(cause, None) for cause in self.edges.get(cell, ())]

    def page(self, page):
        return _Page(self, page)


def _uint(value, dtype="uint32"):
    return SpecializationFact(value, SpecializationSource.LITERAL, dtype)


def _book(sibling_fact=_uint(7), sibling_source=SOURCE):
    """The bump record: the proof of value 2 (``x + 1u``) made in fork 1
    from ``x`` (value 0, itself proven from fork 1's specialization) and
    ``1u`` (value 1); fork 4 receives it."""
    book = _Book()
    for n in (1, 4):
        book.post(SCOPE_ORIGIN, (FORK[n],), ScopeFork(
            SOURCE if n == 4 else sibling_source, "extract"))
    book.post(PLANNER_SPECIALIZATION_PAGE, (FORK[4], "x"), _uint(7))
    spec = book.post(PLANNER_SPECIALIZATION_PAGE, (FORK[1], "x"), sibling_fact)
    canon = {v: book.post(CANONICAL_VALUE, (FORK[1], v), ()) for v in range(3)}
    x = book.post(PROVEN_LITERAL, ("bump", 0), sibling_fact.value,
                  (canon[0], spec))
    proof = book.post(PROVEN_LITERAL, ("bump", 2), sibling_fact.value + 1,
                      (canon[2], canon[0], x, canon[1]))
    return book, proof


def test_proof_binds_to_its_own_copy():
    book, proof = _book()
    assert proven_literal_copy_scope(book, proof, 2, FORK[1]) == FORK[1]


def test_sibling_fork_with_the_same_specialization_lends_its_proof():
    book, proof = _book()
    assert proven_literal_copy_scope(book, proof, 2, FORK[4]) == FORK[1]


def test_sibling_specialized_to_another_dtype_lends_nothing():
    # Same literal (8), same value ids, same body; x was declared int32.
    book, proof = _book(sibling_fact=_uint(7, "int32"))
    assert proven_literal_copy_scope(book, proof, 2, FORK[4]) is None


def test_sibling_specialized_to_another_value_lends_nothing():
    book, proof = _book(sibling_fact=_uint(6))
    assert proven_literal_copy_scope(book, proof, 2, FORK[4]) is None


def test_fork_of_another_source_lends_nothing():
    book, proof = _book(sibling_source=("lexical_reads:other", 0))
    assert proven_literal_copy_scope(book, proof, 2, FORK[4]) is None


def test_receiving_copy_without_the_specialization_lends_nothing():
    # Fork 3 is the dynamic ``bump(uint(k))`` copy: no LITERAL fact for x.
    book, proof = _book()
    book.post(SCOPE_ORIGIN, (FORK[3],), ScopeFork(SOURCE, "extract"))
    assert proven_literal_copy_scope(book, proof, 2, FORK[3]) is None


def test_proof_mixing_copies_lends_nothing():
    book, proof = _book()
    book.edges[proof].append(Cell(CANONICAL_VALUE, (FORK[4], 1), 0))
    assert proven_literal_copy_scope(book, proof, 2, FORK[4]) is None
