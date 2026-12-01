"""A bounded call keeps a fresh scalar display's physical row at materialization."""

from dataclasses import replace

from src.common.tensors.abstraction import AbstractTensor
from src.compiler import planner_concordance_posts as posts
from src.compiler.concordance_declarations import SEQUENCE_ROW_DTYPE, VALUE_TYPE_ABI
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.project_compilation_product import DEFAULT_PROJECT_EXTRACTION_CONTRACT
from src.compiler.whole_program_compiler_bootstrap import BOOTSTRAP_EXPANSION_POLICY
from src.compiler.work_contract import active_contract, scoped_work_contract, with_expansion_policy


def test_bounded_list_materialization_requires_every_display_member(monkeypatch):
    source = (
        "def make(values):\n"
        "    return AbstractTensor.tensor(list(values)).to_dtype('int64')\n"
        "def root(data: bytes):\n"
        "    n = len(data)\n"
        "    return make([n, n + 1]).sum().item()\n"
    )
    checked = []
    original = posts.post_bound_display_rows

    def exercise(edges, wrappers, book):
        for caller, actual, callee, formal in edges:
            if callee.graph.get("function_name") != "make":
                continue
            caller_scope = caller.graph["lexical_read_scope"]
            target = (callee.graph["lexical_read_scope"], formal)
            display = caller.nodes[actual]
            if len(display.get("parents") or ()) != 2:
                continue
            row_page = book.page(SEQUENCE_ROW_DTYPE)
            leaf, _role = display["parents"][-1]
            abi = book.latest_ref(VALUE_TYPE_ABI, (caller_scope, leaf))
            abi_page = book.page(VALUE_TYPE_ABI)
            fact = abi_page.cell(abi.row, abi.column)
            (arm,) = fact.physical_alternatives
            with monkeypatch.context() as change:
                page_type = type(abi_page)
                read_cell = page_type.cell

                def wrong_member(page, row, column):
                    if page is abi_page and (row, column) == (abi.row, abi.column):
                        return replace(fact, physical_alternatives=(replace(arm, dtype="bool"),))
                    return read_cell(page, row, column)

                change.setattr(page_type, "cell", wrong_member)
                original(edges, wrappers, book)
                assert row_page.latest(target) is None
            with monkeypatch.context() as change:
                change.setitem(display, "children", [*display["children"], (actual, "alias")])
                original(edges, wrappers, book)
                assert row_page.latest(target) is None
            original(edges, wrappers, book)
            assert row_page.latest(target) == (("int64",), "fresh scalar display call arguments")
            receipt = book.latest_ref(SEQUENCE_ROW_DTYPE, target)
            assert abi in {cell for cell, _ in book.edges_into(receipt)}
            checked.append((abi.row, abi.column))
            return
        original(edges, wrappers, book)

    monkeypatch.setattr(posts, "post_bound_display_rows", exercise)
    with scoped_work_contract(with_expansion_policy(active_contract(), BOOTSTRAP_EXPANSION_POLICY)):
        module, _, _ = lower_ast_source_to_ssa(
            source, "root", name="bounded_list_materialization",
            python_bindings={"AbstractTensor": AbstractTensor},
            extraction_contract=DEFAULT_PROJECT_EXTRACTION_CONTRACT,
        )
    from src.compiler.identity_concordance import CorrelationTable

    assert not CorrelationTable._bound_display_row_findings(module)
    assert checked
    assert "bounded_list_materialization__make" in module.functions
    row, column = checked[0]
    abi_page = module.metadata["identity_book"].page(VALUE_TYPE_ABI)
    page_type = type(abi_page)
    read_cell = page_type.cell

    def corrupt_member(page, key, index):
        fact = read_cell(page, key, index)
        if page is abi_page and (key, index) == (row, column):
            arm, = fact.physical_alternatives
            return replace(fact, physical_alternatives=(replace(arm, dtype="float64"),))
        return fact

    monkeypatch.setattr(page_type, "cell", corrupt_member)
    assert CorrelationTable._bound_display_row_findings(module)


def test_bounded_list_materialization_needs_all_reaching_calls(monkeypatch):
    import ast
    import pytest

    source = (
        "def make(values):\n"
        "    return AbstractTensor.tensor(list(values)).to_dtype('int64')\n"
        "def root(data: bytes):\n"
        "    n = len(data)\n"
        "    other = [n + 1]\n"
        "    return make([n]).sum().item() + make(other).sum().item()\n"
    )
    original = posts.post_bound_display_rows

    class CheckedBothCalls(Exception):
        pass

    def exercise(edges, wrappers, book):
        targets = {}
        for caller, actual, callee, formal in edges:
            if callee.graph.get("function_name") == "make":
                targets.setdefault((id(callee), formal), []).append((caller, actual, callee, formal))
        for group in targets.values():
            if len(group) != 2:
                continue
            ordered = []
            for edge in group:
                caller, actual, callee, formal = edge
                (call, _role), = caller.nodes[actual]["children"]
                argument, = caller.nodes[call]["expr_obj"].args
                ordered.append((isinstance(argument, ast.List), edge))
            assert {eligible for eligible, _ in ordered} == {False, True}
            eligible, ineligible = [edge for _, edge in sorted(ordered, key=lambda item: not item[0])]
            target = (callee.graph["lexical_read_scope"], formal)
            page = book.page(SEQUENCE_ROW_DTYPE)
            original([eligible, ineligible], wrappers, book)
            assert page.latest(target) is None
            original([eligible], wrappers, book)
            assert page.latest(target) == (("int64",), "fresh scalar display call arguments")
            raise CheckedBothCalls
        original(edges, wrappers, book)

    monkeypatch.setattr(posts, "post_bound_display_rows", exercise)
    with scoped_work_contract(with_expansion_policy(active_contract(), BOOTSTRAP_EXPANSION_POLICY)):
        with pytest.raises(CheckedBothCalls):
            lower_ast_source_to_ssa(
                source, "root", name="bounded_list_all_callers",
                python_bindings={"AbstractTensor": AbstractTensor},
                extraction_contract=DEFAULT_PROJECT_EXTRACTION_CONTRACT,
            )
