"""Packed ordinary pages read exactly as the dictionary pages did.

The same writes go to a book whose ordinary pages are packed records and to
a book whose ordinary pages are the dictionary ``IdentityPage``.  Every read
api, copy-on-read forks, the rendered log, pickling, deepcopy and spill
must agree.
"""
from __future__ import annotations

import copy
import ctypes
import pickle

import pytest

from src.compiler.identity_concordance import (
    Derived, IdentityBook, IdentityPage, Mode, Novel, PackedCellPage, Registry,
    RowField, RowFieldKind, render_identity_book,
)
from src.compiler.packed_pages import CellRecord, RowRecord


def _registry():
    registry = Registry()
    value = registry.declare_page("cells_value", (
        RowField("scope", RowFieldKind.SCOPE),
        RowField("identity", RowFieldKind.VALUE_ID)), object)
    label = registry.declare_page("cells_label", (
        RowField("scope", RowFieldKind.SCOPE),
        RowField("name", RowFieldKind.NAME)), object)
    stage = registry.declare_stage("cells_stage")
    origin = registry.declare_transform("cells_root", 0)
    return registry, value, label, stage, origin


def _book(packed: bool):
    registry, value, label, stage, origin = _registry()
    book = IdentityBook(registry=registry)
    if not packed:
        for page in (value, label):
            book.pages[page.name] = IdentityPage(page.name, clock=book.clock, book=book)
    refs = []
    for identity in range(30):
        scope = ("fn", identity % 4)
        provenance = (Novel(origin, ()) if identity < 2
                      else Derived((refs[-1], refs[identity // 2])))
        refs.append(book.post(value, (scope, identity), ("fact", identity % 5),
                              stage=stage, provenance=provenance, mode=Mode.CONCORD))
    # Revisions: a row grows columns, out of first-seen column order too.
    for round_ in range(3):
        cause = book.post(label, (("fn", 4), f"cause{round_}"), round_, stage=stage,
                          provenance=Novel(origin, ()), mode=Mode.CONCORD)
        refs.append(book.post(value, (("fn", 1), 5), ("rev", round_), stage=stage,
                              provenance=Derived((cause,)), mode=Mode.REVISE))
    page = book.page(value)
    # The page's writer itself (the closed latch refuses raw ``set``): a
    # column first seen later, then one first seen earlier, on one row.
    page._stamp((("fn", 3), 7), 4, ("raw", 4))
    book.clock[0] += 1
    page._stamp((("fn", 2), 6), 3, ("raw", 3))
    book.clock[0] += 1
    page._stamp((("fn", 3), 7), 3, ("raw", 33))  # earlier position than 4
    book.clock[0] += 1
    page._stamp((("fn", 3), 7), 4, ("raw", 44))  # overwrite in place
    book.clock[0] += 1
    # A new row whose first cell is at a later column position than its
    # second: the second is linked before it (the dictionary page sorts).
    page._stamp((("fn", 2), 40), 4, ("late", 4))
    book.clock[0] += 1
    page._stamp((("fn", 2), 40), 0, ("early", 0))
    book.clock[0] += 1
    page._stamp((("fn", 2), 40), 3, ("middle", 3))
    book.clock[0] += 1
    refs.append(book.post(label, (("fn", 0), "x"), [1, 2], stage=stage,
                          provenance=Derived((refs[3],)), mode=Mode.CONCORD))
    return book, refs, value, label


def _reads(book, value, label):
    reads = {}
    for declared in (value, label):
        page = book.page(declared)
        rows = page.rows()
        reads[declared.name] = {
            "rows": rows,
            "cells": list(page.cells.items()),
            "stamps": list(page.stamps.items()),
            "row_columns": list(page.row_columns.items()),
            "scopes": [(scope, tuple(rows_)) for scope, rows_ in page.scopes.items()],
            "columns": list(page.columns),
            "latest": [page.latest(row) for row in rows],
            "latest_column": [page.latest_column(row) for row in rows],
            "history": [page.history(row) for row in rows],
            "spans": [page.spans(row) for row in rows],
            "scope_rows": [page.scope_rows(("fn", index)) for index in range(5)],
            "scope_count": [page.scope_row_count(("fn", index)) for index in range(5)],
            "cell": [page.cell(row, column) for row in rows for column in range(6)],
            "missing": (page.latest(("nowhere", 0)), page.history(("nowhere", 0)),
                        page.cell(("nowhere", 0), 0, "d"), page.holds(("nowhere", 0))),
            "counts": (page.cell_count(), page.row_count()),
        }
    reads["log"] = render_identity_book(book)
    reads["clock"] = book.clock[0]
    return reads


def test_packed_pages_read_exactly_as_dictionary_pages():
    packed, packed_refs, value, label = _book(True)
    plain, plain_refs, _, _ = _book(False)
    assert type(dict.get(packed.pages, value.name)) is PackedCellPage
    assert type(dict.get(plain.pages, value.name)) is IdentityPage
    assert packed_refs == plain_refs
    assert _reads(packed, value, label) == _reads(plain, value, label)


def test_record_sizes_and_read_only_tables():
    book, _refs, value, _label = _book(True)
    assert (ctypes.sizeof(CellRecord), ctypes.sizeof(RowRecord)) == (24, 12)
    page = book.page(value)
    with pytest.raises(TypeError):
        page.cells[(("fn", 0), 0), 0] = 1
    with pytest.raises(TypeError):
        page.cells = {}
    assert ([], 0) not in page.cells  # unhashable probe


@pytest.mark.parametrize("clone", ["pickle", "deepcopy"])
def test_pickle_and_deepcopy(clone):
    book, refs, value, label = _book(True)
    copied = pickle.loads(pickle.dumps(book)) if clone == "pickle" else copy.deepcopy(book)
    assert type(dict.get(copied.pages, value.name)) is PackedCellPage
    assert _reads(copied, value, label) == _reads(book, value, label)
    page = copied.page(copied.registry.pages[value.name])
    page._stamp((("fn", 9), 99), 0, ("after", 1))
    assert page.latest((("fn", 9), 99)) == ("after", 1)


def test_exactly_equal_facts_share_one_object_and_near_equal_do_not():
    from src.compiler.packed_pages import intern_fact

    registry, value, _label, stage, origin = _registry()
    book = IdentityBook(registry=registry)
    ref = book.post(value, (("fn", 0), 0), ("seed",), stage=stage,
                    provenance=Novel(origin, ()), mode=Mode.CONCORD)
    page = book.page(value)
    facts = {
        1: ("shared", 1, ref), 2: ("shared", 1, ref), 3: (0.0, "x"), 4: (-0.0, "x"),
        5: (1, "y"), 6: (True, "y"), 7: (float("nan"),), 8: (float("nan"),),
        9: [1, 2], 10: [1, 2], 11: ("shared", 1, ref),
    }
    for identity, fact in facts.items():
        page._stamp((("fn", 1), identity), 0, fact)
        book.clock[0] += 1
    stored = {identity: page.latest((("fn", 1), identity)) for identity in facts}
    assert stored == facts
    assert stored[1] is stored[2] is stored[11]
    assert stored[3] is not stored[4] and repr(stored[4][0]) == "-0.0"
    assert stored[5] is not stored[6] and type(stored[6][0]) is bool
    assert stored[7] is not stored[8]
    assert stored[9] is not stored[10]  # mutable: never shared
    assert intern_fact({}, {"unhashable": 1}) == {"unhashable": 1}


def test_spill_writes_records_and_reload_reads_the_same(tmp_path, monkeypatch):
    monkeypatch.setenv("TURING_IDENTITY_SPILL_DIR", str(tmp_path))
    book, _refs, value, label = _book(True)
    before = _reads(book, value, label)
    result = book.spill_pages([value.name], trigger="explicit")
    assert result.spilled == (value.name,) and not result.refused
    page = dict.get(book.pages, value.name)
    assert page.spilled and "store" not in page.__dict__
    assert page.cell_count() == before[value.name]["counts"][0]
    # Any read brings the records back.
    assert page.latest((("fn", 1), 5)) == ("rev", 2)
    assert not page.spilled
    after = _reads(book, value, label)
    for name in (value.name, label.name):
        assert after[name] == before[name]
