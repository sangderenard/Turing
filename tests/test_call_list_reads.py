"""Reading a caller's call records one at a time costs one record each.

``_BookCallList`` inherits ``__iter__``, ``__contains__``, ``index`` and
``__reversed__`` from ``collections.abc.Sequence``, which read through
``__getitem__``; that method attached the row's cell to every record of the
row for each one it returned.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from src.compiler.concordance_declarations import CALL_RECORD
from src.compiler.identity_concordance import (
    begin_identity_book, end_identity_book,
)
from src.transmogrifier import ssa
from src.transmogrifier.ssa import SSACallRecord, SSACallTable

COUNT = 12


@pytest.fixture
def calls():
    """One caller's live list; each stored record lacks the row's cell."""
    book, token = begin_identity_book()
    try:
        table = SSACallTable({"caller": tuple(
            SSACallRecord("caller", site, None, "callee", "callee")
            for site in range(COUNT)
        )}, owner="calls", mutable=True, book=book)
        yield table
    finally:
        end_identity_book(token)


def _newest_cell(table):
    return table.book.latest_ref(CALL_RECORD, (table.owner, "caller"))


@pytest.mark.parametrize("read", (
    lambda records, last: list(records),
    lambda records, last: list(reversed(records)),
    lambda records, last: records.index(last),
    lambda records, last: last in records,
), ids=("iterate", "reversed", "index", "contains"))
def test_reading_every_record_builds_each_record_once(calls, read, monkeypatch):
    records = calls["caller"]
    last = records[COUNT - 1]
    built = []
    monkeypatch.setattr(ssa, "replace", lambda record, **changes: (
        built.append(record.callsite_id), replace(record, **changes)
    )[1])

    read(records, last)

    assert sorted(built) == list(range(COUNT))


def test_a_record_read_after_a_publication_carries_the_new_cell(calls):
    records = calls["caller"]
    seen = []
    for index, record in enumerate(records):
        assert record.cell == _newest_cell(calls)
        seen.append(record.callsite_id)
        records.replace(
            index, replace(record, resolution="native_call"),
            sources=(record.cell,),
        )

    assert seen == list(range(COUNT))
    assert {record.resolution for record in records} == {"native_call"}
    assert {record.cell for record in records} == {_newest_cell(calls)}
