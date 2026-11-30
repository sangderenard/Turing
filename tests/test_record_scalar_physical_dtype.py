"""A declared scalar record field gives its slot the physical dtype.

Issue 6116ccdf0a7c46109684ba357cd60e39 (corpus c795, from issue 4ac175fb):
``__init__`` sets ``self.check = 0`` and ``root`` reads ``S().check``.  The
self slot first carried shape ``(1,)``;
``normalize_declared_scalar_record_shapes`` made it a scalar with
KEEP_PHYSICAL, the row had no ``physical_dtype``, and
``require_physical_layout`` refused it (``missing_physical_dtype``).  Rule:
the owning scalar field's declared fixed-width dtype fills an absent
physical dtype; a Python spelling or a structural label never does.
"""
from pathlib import Path

from src.compiler.concordance_declarations import SSA_VALUE, SSAValueFact
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import identity_book
from src.compiler.source_evidence_resolver import (
    PhysicalLayoutEvidence, require_physical_layout,
)
from src.compiler.ssa_c_backend import emit_ssa_to_c
from src.compiler.ssa_record_return_state import (
    _NATIVE_SCALAR_FIELD_DTYPES, function_scope_of,
)

CONTRACT = Path("extraction_contracts/program_extraction.yaml")
SOURCE = '''
class S:
    def __init__(self):
        self.check = 0


def root(n: int):
    s = S()
    return s.check + n
'''


def test_constant_initialised_field_slot_has_int64_physical_layout():
    module, _, exports = lower_ast_source_to_ssa(
        SOURCE, "root", name="record_scalar_physical",
        extraction_contract=ExtractionContract(CONTRACT),
        progress=lambda message: None, progress_bars=False,
    )
    book = identity_book(module)
    checked = 0
    for symbol, table in module.record_tables.items():
        function = module.functions[symbol]
        scope = function_scope_of(function)
        for descriptor in table.records.values():
            for field in descriptor.fields:
                if field.name != "check":
                    continue
                for value_id in field.value_ids:
                    ref = book.latest_ref(SSA_VALUE, (scope, int(value_id)))
                    fact = book.page(SSA_VALUE).cell(ref.row, ref.column)
                    assert isinstance(fact, SSAValueFact)
                    assert fact.shape == ()
                    assert (fact.physical_dtype, fact.storage, fact.rank) == (
                        "int64", "scalar", 0), (symbol, value_id, fact)
                    layout = require_physical_layout(scope, int(value_id), book=book)
                    assert isinstance(layout, PhysicalLayoutEvidence), layout
                    checked += 1
    assert checked
    artifact = emit_ssa_to_c(module, exports[0])
    assert not artifact.shortfalls, artifact.shortfalls


def test_python_spellings_and_labels_are_not_physical_evidence():
    assert {"int64", "float64", "bool"} <= _NATIVE_SCALAR_FIELD_DTYPES
    assert not {"int", "float", "row", "S", None} & _NATIVE_SCALAR_FIELD_DTYPES


METHOD_SOURCE = '''
class S:
    def __init__(self):
        self.check = 0

    def use(self, hi: int):
        self.check = (self.check * 31 + hi) % 1000003
        return self.check


def root(n: int):
    s = S()
    return s.use(n)
'''


def test_field_reload_after_store_has_physical_dtype_and_runs(tmp_path):
    # Issue 6116ccdf0a7c46109684ba357cd60e39 (variant v5): ``use`` stores
    # ``self.check`` and then returns ``self.check``.  The reload after the
    # store got storage/rank from its linked field contract
    # (_publish_linked_field_physical_rows) but no physical dtype, so C
    # emission refused ``use__specialized`` value 9 with
    # missing_physical_dtype.
    import numpy as np

    module, _, exports = lower_ast_source_to_ssa(
        METHOD_SOURCE, "root", name="record_field_reload_physical",
        extraction_contract=ExtractionContract(CONTRACT),
        progress=lambda message: None, progress_bars=False,
    )
    artifact = emit_ssa_to_c(module, exports[0])
    assert not artifact.shortfalls, artifact.shortfalls
    root = module.functions[exports[0]]
    outputs = [
        value
        for block in root.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Ret" and not instruction.attributes.get("fault_exit")
        for value in instruction.args
    ]
    assert len(outputs) == 1
    parameters = dict(root.metadata["parameter_names"])
    artifact.compile(tmp_path / "native")
    for n in (0, 7, 1000010):
        execution = artifact.prepare_execution(
            {parameters["n"]: np.array(n, dtype=np.int64)}
        ).run()
        namespace = {}
        exec(METHOD_SOURCE, namespace)
        expected = namespace["root"](n)
        got = int(execution.buffers[int(outputs[0].id)].reshape(-1)[0])
        assert got == expected, (n, got, expected)
