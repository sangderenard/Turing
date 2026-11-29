"""Packed provenance edges read exactly as the dictionary edge pages did.

The same posts go to a book whose edge pages are packed records and to a
book whose edge pages are the dictionary ``IdentityPage`` (a book unpickled
from before the change keeps those).  Every read api, the rendered log,
pickling, deepcopy and ``project_cells`` must agree.
"""
from __future__ import annotations

import copy
import ctypes
import pickle

import pytest

from src.compiler.identity_concordance import (
    DEPENDENTS_PAGE, EDGE_PAGE, ConcordanceRefusal, Derived, IdentityBook,
    IdentityPage, Mode, Novel, PackedEdgePage, Registry, RowField,
    RowFieldKind, render_identity_book,
)
from src.compiler.packed_edges import WIDE, PostRecord, SlotRecord


def _registry():
    registry = Registry()
    value = registry.declare_page("packed_value", (
        RowField("scope", RowFieldKind.SCOPE),
        RowField("identity", RowFieldKind.VALUE_ID)), int)
    label = registry.declare_page("packed_label", (
        RowField("scope", RowFieldKind.SCOPE),
        RowField("name", RowFieldKind.NAME)), str)
    stages = (registry.declare_stage("first"), registry.declare_stage("second"))
    origin = registry.declare_transform("packed_root", 0)
    return registry, value, label, stages, origin


def _book(packed: bool):
    registry, value, label, (first, second), origin = _registry()
    book = IdentityBook(registry=registry)
    if not packed:
        for name in (EDGE_PAGE.name, DEPENDENTS_PAGE.name):
            book.pages[name] = IdentityPage(name, clock=book.clock, book=book)
    refs = []
    for identity in range(40):
        if identity < 3:
            provenance = Novel(origin, ())
        else:
            # Diamonds, shared sources and a revision: each target's and
            # each source's list order matters.
            provenance = Derived((refs[identity - 1], refs[identity // 2],
                                  refs[identity % 3]))
        refs.append(book.post(value, ("f", identity), identity,
                              stage=first if identity % 2 else second,
                              provenance=provenance, mode=Mode.CONCORD))
    # A REVISE with a changed source set, then the same CONCORD re-post.
    refs.append(book.post(value, ("f", 5), 50, stage=first,
                          provenance=Derived((refs[39],)), mode=Mode.REVISE))
    again = book.post(value, ("f", 39), 39, stage=first,
                      provenance=Derived((refs[38], refs[19], refs[0])),
                      mode=Mode.CONCORD)
    # A wide merge past the duplicate-check index threshold.
    wide = book.post(label, ("g", "merge"), "all", stage=second,
                     provenance=Derived(tuple(refs[:WIDE + 5])),
                     mode=Mode.CONCORD)
    return book, refs + [again, wide]


def _reads(book, refs):
    edge, dependents = book.page(EDGE_PAGE), book.page(DEPENDENTS_PAGE)
    return {
        "into": [book.edges_into(ref) for ref in refs],
        "out": [book.edges_out_of(ref) for ref in refs],
        "edge_rows": edge.rows(),
        "dependents_rows": dependents.rows(),
        "edge_cells": list(edge.cells.items()),
        "edge_stamps": list(edge.stamps.items()),
        "dependents_stamps": list(dependents.stamps.items()),
        "edge_scopes": [edge.scope_rows(ref.key) for ref in refs],
        "dependents_scopes": [dependents.scope_rows(ref.key) for ref in refs],
        "scope_order": list(edge.scopes), "counts": (edge.cell_count(), edge.row_count()),
        "history": [edge.history(row) for row in edge.rows()[:20]],
        "latest": [edge.latest(row) for row in dependents.rows()[:20]],
        "log": render_identity_book(book),
        "clock": book.clock[0],
    }


def test_packed_pages_read_exactly_as_dictionary_pages():
    packed, packed_refs = _book(True)
    plain, plain_refs = _book(False)
    assert isinstance(dict.get(packed.pages, EDGE_PAGE.name), PackedEdgePage)
    assert type(dict.get(plain.pages, EDGE_PAGE.name)) is IdentityPage
    assert packed_refs == plain_refs
    assert _reads(packed, packed_refs) == _reads(plain, plain_refs)


def test_one_record_per_edge_and_absent_probes():
    book, refs = _book(True)
    store = dict.get(book.pages, EDGE_PAGE.name).store
    assert (ctypes.sizeof(SlotRecord), ctypes.sizeof(PostRecord)) == (12, 24)
    assert len(store) == len(book.page(EDGE_PAGE).rows())
    # One post record per post that wrote edges, its edges a contiguous run.
    assert store.posts.count < len(store)
    assert dict.get(book.pages, DEPENDENTS_PAGE.name).store is store
    cells = book.page(EDGE_PAGE).cells
    assert ((refs[0].key, refs[0].key, "first"), 0) not in cells
    assert ("not", "a", "row") not in cells
    assert ([], 0) not in cells  # unhashable probe
    assert book.page(EDGE_PAGE).scope_rows(("nowhere",)) == ()


def test_tables_are_read_only():
    book, _refs = _book(True)
    page = book.page(EDGE_PAGE)
    with pytest.raises(TypeError):
        page.cells[(("a",), 0)] = True
    with pytest.raises(TypeError):
        page.cells = {}
    with pytest.raises(ConcordanceRefusal):
        page._stamp(next(iter(page.rows())), 1, True)


@pytest.mark.parametrize("clone", [pickle.loads, copy.deepcopy])
def test_pickle_and_deepcopy_keep_records_and_sharing(clone):
    book, refs = _book(True)
    copied = clone(pickle.dumps(book)) if clone is pickle.loads else clone(book)
    edge = dict.get(copied.pages, EDGE_PAGE.name)
    assert isinstance(edge, PackedEdgePage)
    assert dict.get(copied.pages, DEPENDENTS_PAGE.name).store is edge.store
    assert _reads(copied, refs) == _reads(book, refs)
    # The copy keeps writing records.
    registry_page = copied.registry.pages["packed_value"]
    stage = copied.registry.stages["first"]
    copied.post(registry_page, ("f", 99), 99, stage=stage,
                provenance=Derived((refs[1], refs[2])), mode=Mode.CONCORD)
    assert len(edge.store) == len(dict.get(book.pages, EDGE_PAGE.name).store) + 2


def test_project_cells_matches_dictionary_projection():
    packed, packed_refs = _book(True)
    plain, plain_refs = _book(False)
    roots = (packed_refs[-2], packed_refs[25])
    projected_packed = packed.project_cells(roots)
    projected_plain = plain.project_cells(roots)
    assert isinstance(dict.get(projected_packed.pages, EDGE_PAGE.name), PackedEdgePage)
    for ref in packed_refs:
        assert projected_packed.edges_into(ref) == projected_plain.edges_into(ref)
        assert projected_packed.edges_out_of(ref) == projected_plain.edges_out_of(ref)
    assert (dict(projected_packed.page(EDGE_PAGE).stamps.items())
            == dict(projected_plain.page(EDGE_PAGE).stamps.items()))
