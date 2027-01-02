"""A cross product supplies a tensor to the full norm specialization."""

import numpy as np

from src.common.tensors import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.common.tensors.linalg import norm
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.concordance_declarations import SOURCE_CALLABLE_SIGNATURE, SOURCE_PYTHON_IDENTITY
from src.compiler.hierarchical_plan import static_trailing_cross_shape
from src.compiler.identity_concordance import (
    begin_identity_book, concordance_report, end_identity_book,
)
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)
from src.transmogrifier.graph.graph_express2 import ingest_callable_signature_by_reference
from src.transmogrifier.graph.python_identity_programs import resolve_python_identity


def test_installed_static_methods_keep_distinct_signatures():
    book, token = begin_identity_book()
    try:
        cat, cross = (
            ingest_callable_signature_by_reference(target)
            for target in (AbstractTensor.cat, AbstractTensor.cross)
        )
        assert cat.row != cross.row
        page = book.page(SOURCE_CALLABLE_SIGNATURE)
        assert page.latest(cat.row)[0].row[:2] == (
            "src.common.tensors.abstraction", "AbstractTensor.cat",
        )
        assert page.latest(cross.row)[0].row[:2] == ("src.common.tensors.linalg", "cross")
    finally:
        end_identity_book(token)


def test_trailing_cross_requires_left_component_axis_to_stay_trailing():
    program = resolve_python_identity("src.common.tensors.linalg.cross")
    assert program is not None
    policy = program.direct_attributes["component_axis_from_left"]
    assert static_trailing_cross_shape(
        (3,), (2, 3), component_axis_from_left=policy,
    ) is None
    assert static_trailing_cross_shape(
        (2, 3), (3,), component_axis_from_left=policy,
    ) == (2, 3)
    assert static_trailing_cross_shape((3,), (2, 3)) == (2, 3)


def test_cross_supplies_the_full_norm_input(tmp_path):
    contract = ExtractionContract(
        "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": parameter, "storage": "span",
             "rank": 1, "dtype": "float64", "shape": [3],
             "python_type": "AbstractTensor"}
            for parameter in ("a", "b")
        ],
    })
    module, outputs, exports = lower_ast_source_to_ssa(
        """
from src.common.tensors import AbstractTensor

def root(a, b):
    c = AbstractTensor.cross(a, b)
    return AbstractTensor.norm(c)
""", "root", name="source_cross_norm", extraction_contract=contract,
        tensor_code_references={"norm": norm},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    report = concordance_report(module)
    assert report.splitlines()[0].endswith(", 0 finding(s)"), report
    book = module.metadata["identity_book"]
    page = book.page(SOURCE_PYTHON_IDENTITY)
    rows = [
        row for row in page.rows()
        if page.latest(row)[0] == "src.common.tensors.abstraction.AbstractTensor.cross"
    ]
    assert rows
    for row in rows:
        # Canonical relabel and specialization project the authored row.
        # Follow only those copies, never unrelated graph operands.
        current = book.latest_ref(SOURCE_PYTHON_IDENTITY, row)
        seen = set()
        while current.page == SOURCE_PYTHON_IDENTITY:
            assert current not in seen
            seen.add(current)
            current, = (
                ref for ref, _ in book.edges_into(current)
                if ref.page in (SOURCE_PYTHON_IDENTITY, SOURCE_CALLABLE_SIGNATURE)
            )
        assert book.page(current.page).cell(current.row, current.column)[0].row[:2] == (
            "src.common.tensors.linalg", "cross",
        )
    assert not any(
        (instruction.attributes or {}).get("external_reference")
        for function in module.functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
    )
    name, = exports
    parameters = dict(module.functions[name].metadata["parameter_names"])
    result, = outputs[name]
    artifact = emit_ssa_function_to_llvm(module, name)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path / "llvm")
    for a, b, expected in (
        ([3., 0., 0.], [0., 4., 0.], 12.),
        ([1., 2., 3.], [2., 4., 6.], 0.),
        ([0., 0., 1.], [3., 4., 5.], 5.),
    ):
        values = {parameters["a"]: np.asarray(a), parameters["b"]: np.asarray(b)}
        assert prepare_artifact_execution(native, values).run().buffers[result.id].item() == expected
