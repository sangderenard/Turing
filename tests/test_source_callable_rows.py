"""A guarded static mapping selects the exact callable and its captures."""

from pathlib import Path

import numpy as np
import pytest

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)
from src.compiler.string_table import string_token


TABLES = {
    "functions": """
def increase(value: int) -> int:
    return value + 7

def decrease(value: int) -> int:
    return value - 3

ROUTES = {3: (identity, increase), 5: (identity, decrease)}
""",
    "closures": """
def make(offset: int):
    def change(value: int) -> int:
        return value + offset
    return change

ROUTES = {3: (identity, make(7)), 5: (identity, make(-3))}
""",
    "lambdas": """
def make(offset: int):
    return lambda value: value + offset

ROUTES = {3: (identity, make(7)), 5: (identity, make(-3))}
""",
    "writes": """
class Box:
    value: int

    def __init__(self, value: int) -> None:
        self.value = value

def make(offset: int):
    def put(box: Box) -> None:
        box.value = box.value + offset
    return put

ROUTES = {3: (identity, make(7)), 5: (identity, make(-3))}
""",
}


@pytest.mark.parametrize("kind,key_type", [
    ("functions", "int"), ("closures", "int"), ("lambdas", "int"),
    ("writes", "int"), ("closures", "str"),
])
def test_guarded_callable_row_native(kind, key_type, tmp_path, monkeypatch):
    source = tmp_path / f"callable_rows_{kind}_{key_type}.py"
    table = TABLES[kind]
    dispatch = '''
def dispatch(key: int, value: int) -> int:
    row = ROUTES.get(key)
    if row is None:
        return value
    return row[1](value)
'''
    if kind == "writes":
        dispatch = '''
def dispatch(key: int, value: int) -> int:
    box = Box(value)
    for _ in range(1):
        row = ROUTES.get(key)
        if row is None:
            continue
        row[1](box)
    return box.value
'''
    if key_type == "str":
        table = table.replace("{3:", '{"pressure":').replace(" 5:", ' "temperature":')
        dispatch = dispatch.replace("key: int", "key: str")
    source.write_text('''def identity(value: int) -> int:
    return value
''' + table + dispatch, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    contract = ExtractionContract(
        Path(__file__).parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_sources([(source.stem, source)])
    module, _, (entry,) = lower_ast_source_to_ssa(f'''from {source.stem} import dispatch

def root(key: {key_type}, value: int) -> int:
    return dispatch(key, value)
''', "root", name="callable_rows", extraction_contract=contract,
        runtime_closure_only=True, progress=lambda _: None, progress_bars=False)
    function = module.functions[entry]
    parameters = dict(function.metadata["parameter_names"])
    result_id = next(i.args[0].id for b in function.blocks.values()
                     for i in b.instrs if str(i.op) == "Ret")
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert emitted.complete, emitted.shortfalls
    native = compile_artifact(emitted, directory=tmp_path)
    if key_type == "str":
        cases = (("pressure", 9, 16), ("temperature", 9, 6), ("press", 9, 9), ("", 9, 9))
        key_id = parameters["key"]
        sequence = module.sequence_tables[entry].by_id(key_id)
    else:
        cases = ((3, 9, 16), (5, 9, 6), (6, 9, 9), (5, 2**54 + 1, 2**54 - 2))
        sequence = None
    for key, value, expected in cases:
        feeds = {parameters["value"]: np.array(value, dtype=np.int64)}
        if sequence is None:
            feeds[parameters["key"]] = np.array(key, dtype=np.int64)
        else:
            feeds.update({
                sequence.column_value_ids[0]: np.array([string_token(char) for char in key], dtype=np.int64),
                sequence.length_address_id: np.array([len(key)], dtype=np.int64),
                sequence.capacity_value_id: np.array([len(key)], dtype=np.int64),
            })
        result = prepare_artifact_execution(native, feeds).run()
        assert int(result.buffers[result_id].reshape(-1)[0]) == expected
