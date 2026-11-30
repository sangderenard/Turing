"""Static tensor class proofs follow the installed callable and authored tuple."""

import inspect
from pathlib import Path

import pytest

from src.common.tensors import power_scale, topological_reducer
from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler import process_graph_facts
from src.compiler.concordance_declarations import (
    SOURCE_CALLABLE_SIGNATURE, SOURCE_VALUE_CLASS, STATIC_REFERENCE_USE,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import (
    begin_identity_book, current_identity_book, end_identity_book,
)


def test_only_exact_installed_static_cat_has_declared_signature(monkeypatch):
    installed = inspect.getattr_static(AbstractTensor, "cat")
    original = installed.__func__.__wrapped__
    foreign = power_scale._static_seam("cat", "align", original)
    foreign._power_scale_seam = True
    assert foreign.__code__ is installed.__func__.__code__
    assert "cat" in power_scale.STATIC_SEAMS
    assert all(isinstance(name, str) for name in power_scale.STATIC_SEAMS)
    signature = topological_reducer._installed_static_tensor_cat_signature
    book, token = begin_identity_book()
    try:
        assert signature(installed.__func__) is not None
        assert signature(foreign) is None
        with monkeypatch.context() as damage:
            damage.setattr(AbstractTensor, "cat", staticmethod(foreign))
            assert signature(foreign) is None
        with monkeypatch.context() as damage:
            damage.setattr(AbstractTensor, "cat", staticmethod(installed.__func__))
            assert signature(installed.__func__) is None
        with monkeypatch.context() as damage:
            damage.setattr(installed.__func__, "__wrapped__", AbstractTensor.index_select)
            assert signature(installed.__func__) is None
        for function in (installed.__func__, original):
            with monkeypatch.context() as damage:
                damage.setattr(function, "__code__", function.__code__.replace())
                assert signature(installed.__func__) is None
        rule_cell = dict(zip(installed.__func__.__code__.co_freevars, installed.__func__.__closure__, strict=True))["rule"]
        with monkeypatch.context() as damage:
            damage.setattr(rule_cell, "cell_contents", "preserve")
            assert signature(installed.__func__) is None
        saved_rule = rule_cell.cell_contents
        try:
            del rule_cell.cell_contents
            assert signature(installed.__func__) is None
        finally:
            rule_cell.cell_contents = saved_rule
        assert len(book.page(SOURCE_CALLABLE_SIGNATURE).rows()) == 1
    finally:
        end_identity_book(token)


def test_authored_static_cat_class_requires_current_use_and_first_member(monkeypatch):
    class ClassProved(BaseException):
        pass

    original = topological_reducer._abstract_tensor_static_cat_class
    tensor = "src.common.tensors.abstraction.AbstractTensor"

    def check(graph, value_id, data, scope, page):
        name = original(graph, value_id, data, scope, page)
        if name is None:
            return None
        assert name == tensor
        book = current_identity_book()
        result = book.latest_ref(SOURCE_VALUE_CLASS, (scope, value_id))
        causes = {parent for parent, _ in book.edges_into(result)}
        use, = (parent for parent in causes if parent.page == STATIC_REFERENCE_USE)
        signature, = (parent for parent in causes if parent.page == SOURCE_CALLABLE_SIGNATURE)
        assert signature in {parent for parent, _ in book.edges_into(use)}
        first_class, = (parent for parent in causes if parent.page == SOURCE_VALUE_CLASS)

        edges_into = type(book).edges_into
        def remove_signature(self, ref):
            edges = edges_into(self, ref)
            return tuple((parent, stage) for parent, stage in edges if parent != signature) if ref == use else edges

        latest_ref = type(book).latest_ref
        def missing_receipt(ref):
            def reader(self, declaration, row, *args, **kwargs):
                if self is book and declaration == ref.page and row == ref.row:
                    return None
                return latest_ref(self, declaration, row, *args, **kwargs)
            return reader

        with monkeypatch.context() as damage:
            damage.setattr(type(book), "edges_into", remove_signature)
            assert original(graph, value_id, data, scope, page) is None
        for ref in (signature, first_class):
            with monkeypatch.context() as damage:
                damage.setattr(type(book), "latest_ref", missing_receipt(ref))
                assert original(graph, value_id, data, scope, page) is None

        operands = process_graph_facts.operands
        args, _ = operands(graph, value_id)
        outer, = (parent for parent, role in args if role == "arg:0")
        def crossed_members(owner, node_id):
            members, ref = operands(owner, node_id)
            if owner is graph and node_id == int(outer.row[-1]):
                members = members[::-1]
            return members, ref

        with monkeypatch.context() as damage:
            damage.setattr(process_graph_facts, "operands", crossed_members)
            assert original(graph, value_id, data, scope, page) is None
        raise ClassProved

    monkeypatch.setattr(topological_reducer, "_abstract_tensor_static_cat_class", check)
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [{
            "function": "root", "parameter": parameter, "storage": "span",
            "dtype": "int64", "rank": 1, "shape": [2], "python_type": tensor,
        } for parameter in ("left", "right")],
        "records": {}, "bindings": [],
    })
    with pytest.raises(ClassProved):
        lower_ast_source_to_ssa(
            "def root(left: AbstractTensor, right: AbstractTensor):\n"
            "    mixed = AbstractTensor.cat((left, right), dim=0)\n"
            "    return ((mixed * mixed) % 7).sum().item()\n",
            "root", name="exact_static_tensor_cat_class",
            python_bindings={"AbstractTensor": AbstractTensor},
            extraction_contract=contract,
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=lambda _: None, progress_bars=False,
        )
