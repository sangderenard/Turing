"""Native regressions for borrowed and reference-valued collections."""
from pathlib import Path
from textwrap import indent

import numpy as np
import pytest

from src.compiler.authored_parameter_abi import (
    _authored_sequence_annotation_contract, _authored_parameter_sequence_contracts,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import IdentityBook
from src.compiler.concordance_declarations import (
    SOURCE_CALL_BORROWED_ROW_RETURN, SOURCE_FIELD_FACTORY_RESULT,
)
from src.compiler.ssa_llvm_backend import (
    emit_ssa_function_to_llvm, compile_artifact, prepare_artifact_execution,
)

ROOT = Path(__file__).resolve().parents[1]


def boundary_policy(annotated=False):
    values = [
        {'function': 'root', 'parameter': 'key', 'storage': 'scalar',
         'dtype': 'int64', 'python_type': 'builtins.int'},
        {'function': 'root', 'parameter': 'value', 'storage': 'reference',
         'python_type': 'builtins.object'},
    ]
    if not annotated:
        values.append({'function': 'root', 'parameter': 'memo', 'storage': 'keyed',
            'dtype': 'opaque_ref', 'mutable': True, 'key_encoding': 'integer_identity',
            'python_type': 'builtins.dict'})
    return ExtractionContract(ROOT / 'extraction_contracts/program_extraction.yaml').with_program_abi(
        {'records': {}, 'bindings': [], 'values': values}
    ).with_execution_file(ROOT / 'extraction_contracts/vehicle_full_native_execution.yaml')


@pytest.mark.parametrize('annotated', [False, True])
def test_memo_rows_keep_handle_layout_and_execute_native_store_lookup(annotated, tmp_path):
    annotation = ': dict[int, object]' if annotated else ''
    module, _, exports = lower_ast_source_to_ssa(
        f'def root(memo{annotation}, key, value):\n'
        '    memo[key] = value\n'
        '    return memo[key]\n',
        'root', name='reference_boundary', extraction_contract=boundary_policy(annotated),
        runtime_closure_only=True, progress=lambda _: None, progress_bars=False,
    )
    function = module.functions[exports[0]]
    descriptors = tuple(module.sequence_tables[function.name].sequences.values())
    assert len(descriptors) == 1, 'the declared mapping must not become a flat indexed pointer'
    descriptor = descriptors[0]
    assert descriptor.column_dtypes == ('int64', 'opaque_ref')
    assert descriptor.key_columns == (0,)
    assert all(value_id in {value.id for value in function.args}
               for value_id in (*descriptor.column_value_ids, descriptor.length_address_id,
                                descriptor.capacity_value_id, descriptor.status_address_id))
    calls = [i.attributes.get('callee', '') for b in function.blocks.values() for i in b.instrs if i.op == 'Call']
    assert any(str(name).endswith('_store') for name in calls)
    assert any(str(name).endswith('_lookup') for name in calls)
    artifact = emit_ssa_function_to_llvm(module, function.name)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path / 'memo')
    parameters = dict(function.metadata['parameter_names'])
    output = next(i.args[0].id for b in function.blocks.values() for i in b.instrs if i.op == 'Ret')
    # Allocation is deliberately supplied by the caller; storage semantics
    # and native execution must not depend on a chosen arena placement.
    capacity = 4
    keys, handles = np.zeros(capacity, dtype=np.int64), np.zeros(capacity, dtype=np.int64)
    length, status = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int32)
    buffers = {
        descriptor.column_value_ids[0]: keys, descriptor.column_value_ids[1]: handles,
        descriptor.length_address_id: length,
        descriptor.capacity_value_id: np.array([capacity], dtype=np.int64),
        descriptor.status_address_id: status,
    }
    if descriptor.live_flags_value_id is not None:
        buffers[descriptor.live_flags_value_id] = np.zeros(capacity, dtype=np.bool_)
    for key, handle in ((2**60 + 3, 2**60 + 17), (23, 2**60 + 29), (2**60 + 3, 31)):
        buffers[parameters['key']] = np.array([key], dtype=np.int64)
        buffers[parameters['value']] = np.array([handle], dtype=np.int64)
        execution = prepare_artifact_execution(native, buffers).run()
        assert execution.buffers[output].item() == handle
    assert length[0] == 2
    assert list(keys[:2]) == [2**60 + 3, 23]
    assert list(handles[:2]) == [31, 2**60 + 29]


def test_object_annotation_proves_handle_slots_not_object_payload():
    assert _authored_sequence_annotation_contract('dict[int, object]') == (
        'unique', 2, True, ('int64', 'opaque_ref'))
    assert _authored_sequence_annotation_contract('list[object]') == (
        'duplicates', 1, True, ('opaque_ref',))
    assert _authored_sequence_annotation_contract(
        'Iterable[tuple[Any, Any, Any]]'
    ) == (
        'duplicates', 3, False,
        ('opaque_ref', 'opaque_ref', 'opaque_ref'),
    )


def test_typed_parameter_selects_its_retained_program_abi_record():
    import networkx as nx

    from src.compiler.fortran_c_shell import (
        _typed_parameter_record_receipts,
    )

    graph = nx.DiGraph()
    graph.add_node(3, type='Input', attributes={
        'binding_name': 'page',
        'binding_kind': 'parameter',
        'result_class_ref': 'IdentityPage',
    })
    record = {
        'identity': 'IdentityPage',
        'fields': {'name': {
            'storage': 'span', 'dtype': 'int64', 'rank': 1,
        }},
    }

    assert _typed_parameter_record_receipts(
        {'records': {'IdentityPage': record}}, graph,
    ) == {'page': record}


def test_fixed_tuple_element_annotation_declares_every_sequence_column():
    assert _authored_sequence_annotation_contract(
        'list[tuple[int, float]]'
    ) == ('duplicates', 2, True, ('int64', 'float64'))
    assert _authored_sequence_annotation_contract(
        'Sequence[Tuple[bool, int]]'
    ) == ('duplicates', 2, False, ('bool', 'int64'))


def test_conflicting_boundary_row_contract_is_not_silently_overridden():
    import networkx as nx
    graph = nx.DiGraph()
    graph.graph['function_parameter_annotations'] = {'memo': 'dict[int, float]'}
    graph.graph['parameter_value_abi'] = {'memo': {
        'storage': 'keyed', 'dtype': 'opaque_ref', 'mutable': True,
    }}
    with pytest.raises(ValueError, match='disagree about sequence row layout'):
        _authored_parameter_sequence_contracts(graph)


def test_existing_keyed_record_view_exposes_runtime_kind_natively(tmp_path):
    # This uses the incumbent keyed value_record ABI, not a second object
    # registry. Caller-owned descriptor columns provide the runtime facts;
    # this does NOT claim an opaque Python handle supplies those columns.
    kinds = ('builtins.dict', 'builtins.list', 'builtins.tuple',
             'builtins.set', 'builtins.frozenset', 'leaf')
    policy = ExtractionContract(ROOT / 'extraction_contracts/program_extraction.yaml').with_program_abi({
        'records': {
            'Book': {'identity': 'metadata.Book', 'fields': {'objects': {
                'storage': 'keyed', 'dtype': 'int64', 'key_encoding': 'integer_identity',
                'value_record': 'Object',
            }}},
            'Object': {'identity': 'metadata.Object', 'fields': {'kind': {
                'storage': 'scalar', 'dtype': 'int64', 'token_vocabulary': kinds,
            }}},
        },
        'bindings': [{'function': 'root', 'parameter': 'book', 'record': 'Book'}],
        'values': [{'function': 'root', 'parameter': 'handle', 'storage': 'reference',
                    'python_type': 'builtins.object'}],
    }).with_execution_file(ROOT / 'extraction_contracts/vehicle_full_native_execution.yaml')
    module, _, exports = lower_ast_source_to_ssa(
        'def root(book, handle):\n    item = book.objects[handle]\n    return item.kind\n',
        'root', name='reference_kind', extraction_contract=policy,
        runtime_closure_only=True, progress=lambda _: None, progress_bars=False,
    )
    function = module.functions[exports[0]]
    artifact = emit_ssa_function_to_llvm(module, function.name)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path / 'kind')
    facts = {
        'objects.length': np.array([3], dtype=np.int64),
        'objects.keys': np.array([2**60 + 3, 17, 29], dtype=np.int64),
        'objects.values': np.array([0, 1, 2], dtype=np.int64),
        'objects[].kind.column': np.array([1, 2, 6], dtype=np.int64),
    }
    buffers = {v.id: facts[v.accounting['program_abi_field']]
               for v in function.args if v.accounting.get('program_abi_field') in facts}
    assert len(buffers) == len(facts)
    parameter = dict(function.metadata['parameter_names'])['handle']
    output = next(i.args[0].id for b in function.blocks.values() for i in b.instrs if i.op == 'Ret')
    for handle, kind in ((2**60 + 3, 1), (17, 2), (29, 6)):
        buffers[parameter] = np.array([handle], dtype=np.int64)
        execution = prepare_artifact_execution(native, buffers).run()
        assert execution.buffers[output].item() == kind


def test_optional_record_lookup_distinguishes_a_missing_key_from_row_zero(tmp_path):
    from src.compiler.concordance_declarations import (
        SOURCE_KEYED_RECORD_LOOKUP, SOURCE_KEYED_RECORD_PRESENCE_TEST,
    )

    policy = ExtractionContract(ROOT / 'extraction_contracts/program_extraction.yaml').with_program_abi({
        "records": {
            "Field": {"identity": "optional_keyed.Field", "fields": {"mix": {
                "storage": "keyed", "dtype": "int64", "key_encoding": "integer_identity",
                "value_record": "Mix", "mutable": True,
            }}},
            "Mix": {"identity": "optional_keyed.Mix", "fields": {"mass": {
                "storage": "scalar", "dtype": "int64",
            }}},
        },
        "bindings": [{"function": "root", "parameter": "field", "record": "Field"}],
        "values": [],
    }).with_execution_file(ROOT / 'extraction_contracts/vehicle_full_native_execution.yaml')
    module, _, exports = lower_ast_source_to_ssa('''
from dataclasses import dataclass

@dataclass
class Mix:
    mass: int

@dataclass
class Field:
    mix: dict[int, Mix]

def root(field: Field, key: int, destination: int) -> int:
    item = field.mix.get(key)
    if item is None:
        return -9
    field.mix[destination] = item
    return item.mass
''', "root", name="optional_keyed", source_module="optional_keyed", extraction_contract=policy,
        runtime_closure_only=True, progress=lambda _: None, progress_bars=False)
    book = module.metadata["identity_book"]
    lookup_page = book.page(SOURCE_KEYED_RECORD_LOOKUP)
    lookup_row, = lookup_page.rows()
    assert lookup_page.latest(lookup_row).alternatives == ("Mix", "builtins.NoneType")
    comparison_page = book.page(SOURCE_KEYED_RECORD_PRESENCE_TEST)
    comparison_row, = comparison_page.rows()
    assert comparison_page.latest(comparison_row) == (
        book.latest_ref(SOURCE_KEYED_RECORD_LOOKUP, lookup_row), True,
    )

    symbol = exports[0]
    function = module.functions[symbol]
    branch, = (instruction for instruction in function.blocks["entry"].instrs
               if instruction.op == "CondBr")
    projection_blocks = {
        name for name, block in function.blocks.items()
        if any(instruction.attributes.get("binding") == "program_abi_record_field"
               for instruction in block.instrs)
    }
    assert projection_blocks == {branch.attributes["false_target"]}
    operations = {
        instruction.attributes["ssa_sequence_operation"]: instruction
        for block in function.blocks.values() for instruction in block.instrs
        if instruction.attributes.get("ssa_sequence_operation") in {"lookup", "table_store"}
    }
    assert [value.id for value in operations["lookup"].args[:4]] == [
        value.id for value in operations["table_store"].args[:4]
    ]
    artifact = emit_ssa_function_to_llvm(module, symbol)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)
    facts = {
        "mix.length": np.array([2], dtype=np.int64),
        "mix.keys": np.array([17, 29], dtype=np.int64),
        "mix.values": np.array([0, 1], dtype=np.int64),
        "mix[].mass.column": np.array([0, 13], dtype=np.int64),
    }
    buffers = {
        value.id: facts[field] for value in function.args
        if (field := value.accounting.get("program_abi_field")) in facts
    }
    assert len(buffers) == len(facts)
    parameters = dict(function.metadata["parameter_names"])
    buffers[parameters["destination"]] = np.array([17], dtype=np.int64)
    result_id = next(instruction.args[0].id for block in function.blocks.values()
                     for instruction in block.instrs if instruction.op == "Ret")
    for key, expected, stored_row in ((17, 0, 0), (29, 13, 1), (42, -9, 1)):
        buffers[parameters["key"]] = np.array([key], dtype=np.int64)
        execution = prepare_artifact_execution(native, buffers).run()
        assert execution.buffers[result_id].item() == expected
        assert facts["mix.values"][0] == stored_row


def test_sequence_call_binding_keeps_owner_and_refuses_storage_kind_change():
    from src.compiler.sequence_storage_binding import _bind_sequence_storage_members
    from src.transmogrifier.ssa import SSASequenceDescriptor
    callee = SSASequenceDescriptor(1, (2,), 3, 4,
        column_dtypes=('opaque_ref',), heap_owner_value_id=5)
    caller = SSASequenceDescriptor(11, (12,), 13, 14,
        column_dtypes=('opaque_ref',), heap_owner_value_id=15)
    bindings = {}
    assert _bind_sequence_storage_members(bindings, callee, caller)
    assert bindings == {1: 11, 2: 12, 3: 13, 4: 14, 5: 15}
    direct = SSASequenceDescriptor(11, (12,), 13, 14, column_dtypes=('opaque_ref',))
    unchanged = {99: 100}
    assert not _bind_sequence_storage_members(unchanged, callee, direct)
    assert unchanged == {99: 100}


@pytest.mark.parametrize("caller_reads_kg", [False, True], ids=["callee", "caller"])
def test_optional_record_insert_returns_its_resident_dictionary(tmp_path, caller_reads_kg):
    contents_name = "Field.contents" if caller_reads_kg else "contents"
    owner_name = "self" if caller_reads_kg else "owner"
    bindings = [{"function": contents_name, "parameter": owner_name, "record": "Field"}]
    if caller_reads_kg:
        bindings.append({"function": "root", "parameter": "owner", "record": "Field"})
    policy = ExtractionContract(ROOT / "extraction_contracts/program_extraction.yaml").with_program_abi({
        "records": {
            "Field": {"identity": "keyed_birth.Field", "fields": {"mix": {
                "storage": "keyed", "dtype": "int64", "key_encoding": "integer_identity",
                "value_record": "FluidMix", "mutable": True,
            }}},
            "FluidMix": {"identity": "keyed_birth.FluidMix", "fields": {"kg": {
                "storage": "keyed", "dtype": "int64", "key_encoding": "integer_identity", "mutable": True,
            }}},
        },
        "bindings": bindings,
        "values": [],
    })
    kg_type = "dict" if caller_reads_kg else "dict[int, int]"
    source = f'''
from dataclasses import dataclass

@dataclass
class FluidMix:
    kg: {kg_type}

@dataclass
class Field:
    mix: dict[int, FluidMix]
'''
    owner_parameter = "self" if caller_reads_kg else "owner: Field"
    contents = f'''def contents({owner_parameter}, key: int, value: int) -> FluidMix:
    item = {owner_name}.mix.get(key)
    if item is None:
        item = FluidMix({{1: value}})
        {owner_name}.mix[key] = item
    return item
'''
    if caller_reads_kg:
        source += indent(contents, "    ")
        source += '''
def root(owner: Field, key: int, value: int) -> int:
    return owner.contents(key, value).kg.get(1, -99)
'''
    else:
        source += "\n" + contents
    book = IdentityBook()
    module, _, exports = lower_ast_source_to_ssa(
        source, "root" if caller_reads_kg else "contents", name="keyed_birth",
        source_module="keyed_birth", extraction_contract=policy, identity_book=book,
        runtime_closure_only=True, progress=lambda _: None, progress_bars=False)
    if caller_reads_kg:
        returns = book.page(SOURCE_CALL_BORROWED_ROW_RETURN)
        assert any(returns.latest(row).record == "FluidMix" and not returns.latest(row).optional
                   for row in returns.rows())
    symbol, = exports
    function = module.functions[symbol]
    descriptors = module.sequence_tables[symbol].sequences.values()
    owner, = (descriptor for descriptor in descriptors if descriptor.child_table_pool is not None)
    pool = owner.child_table_pool
    parameters = dict(function.metadata["parameter_names"])

    def integer(value):
        return np.array([value], dtype=np.int64)

    buffers = {
        parameters["key"]: integer(17), parameters["value"]: integer(5),
        owner.column_value_ids[0]: np.zeros(2, dtype=np.int64),
        owner.column_value_ids[1]: np.zeros(2, dtype=np.int64),
        owner.length_address_id: integer(0), owner.capacity_value_id: integer(2),
        owner.status_address_id: np.zeros(1, dtype=np.int32),
        pool.column_value_ids[0]: np.zeros(4, dtype=np.int64),
        pool.column_value_ids[1]: np.zeros(4, dtype=np.int64),
        pool.length_value_id: np.zeros(2, dtype=np.int64),
        pool.capacity_value_id: integer(4), pool.row_stride_value_id: integer(2),
        pool.status_value_id: np.zeros(2, dtype=np.int32),
        pool.live_flags_value_id: np.zeros(4, dtype=np.bool_),
    }
    if not caller_reads_kg:
        default, = (descriptor for descriptor in descriptors if descriptor.child_table_pool is None)
        buffers.update({
            default.column_value_ids[0]: integer(0), default.column_value_ids[1]: integer(0),
            default.length_address_id: integer(0), default.capacity_value_id: integer(1),
            default.status_address_id: np.zeros(1, dtype=np.int32),
        })
    artifact = emit_ssa_function_to_llvm(module, symbol)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)
    execution = prepare_artifact_execution(native, buffers)
    slot = next(instruction.args[0].id for block in function.blocks.values()
                for instruction in block.instrs if instruction.op == "Ret" and instruction.args)
    keys, handles = (buffers[column] for column in owner.column_value_ids)
    mass = buffers[pool.column_value_ids[1]]
    assert execution.run().buffers[slot].item() == (5 if caller_reads_kg else 0)
    assert (keys[0], handles[0], mass[0]) == (17, 0, 5)
    mass[0] = 42
    buffers[parameters["value"]][0] = 100
    assert execution.run().buffers[slot].item() == (42 if caller_reads_kg else 0)
    assert buffers[owner.length_address_id].item() == 1 and mass[0] == 42
    buffers[parameters["key"]][0] = 21
    assert execution.run().buffers[slot].item() == (100 if caller_reads_kg else 1)
    assert list(keys) == [17, 21] and list(handles) == [0, 1]
    assert list(mass[::2]) == [42, 100]


@pytest.mark.parametrize("owner, operation", [
    ("parameter", "write"),
    ("declared", "write"),
    ("factory", "write"),
    ("imported_factory", "write"),
    ("imported_factory", "conditional_read"),
    ("imported_factory", "read_modify_write"),
])
def test_borrowed_optional_record_write_updates_the_original_row(tmp_path, monkeypatch, owner, operation):
    source = '''
from dataclasses import dataclass

@dataclass
class Circuit:
    kind: int
    flow_capacity_kg_s: float
'''
    records = {"Circuit": {"identity": "borrowed_circuit.Circuit", "fields": {
        "kind": {"storage": "scalar", "dtype": "int64"},
        "flow_capacity_kg_s": {"storage": "scalar", "dtype": "float64", "mutable": True},
    }}}
    table_field = {"storage": "table", "row_record": "Circuit", "mutable": True}
    dependency = None
    if owner != "parameter":
        drivetrain = '''
@dataclass
class Drivetrain:
    fluid_circuits: list[Circuit]
'''
        drivetrain_module = "borrowed_circuit"
        drivetrain_fields = {"fluid_circuits": table_field}
        if owner == "imported_factory":
            drivetrain_module = f"borrowed_circuit_types_{operation}"
            dependency = tmp_path / f"{drivetrain_module}.py"
            drivetrain = '''
@dataclass
class Drivetrain:
    generation: int

    def __init__(self, circuits: list[Circuit]):
        self.fluid_circuits: list[Circuit] = circuits
'''
            drivetrain_fields = {"generation": {"storage": "scalar", "dtype": "int64"}}
            dependency.write_text(source + drivetrain, encoding="utf-8")
            monkeypatch.syspath_prepend(str(tmp_path))
            source = f"from dataclasses import dataclass\nfrom {drivetrain_module} import Drivetrain\n"
            del records["Circuit"]
        else:
            source += drivetrain
        source += '''
@dataclass
class Engine:
    marker: int
'''
        engine_fields = {"marker": {"storage": "scalar", "dtype": "int64"}}
        if owner == "declared":
            source += '    _drivetrain: Drivetrain\n'
            engine_fields["_drivetrain"] = {"storage": "record", "record": "Drivetrain"}
        else:
            source += '''
    def __init__(self, drive: Drivetrain):
        self._drivetrain = self.make(drive)

    def replace(self, drive: Drivetrain):
        self._drivetrain = self.make(drive)

    def make(self, drive: Drivetrain) -> Drivetrain:
        return drive
'''
        if operation == "read_modify_write":
            source += '''
    def select(self, kind: int):
        if kind < 0:
            return None
        for row in self._drivetrain.fluid_circuits:
            if row.kind == kind:
                return row
        return None

    def step(self, requested: float, kind: int) -> float:
        circuit = self.select(kind)
        if circuit is not None and requested > 0.0:
            circuit.flow_capacity_kg_s = max(0.05, circuit.flow_capacity_kg_s + requested)
            return requested
        return -1.0
'''
        elif operation == "conditional_read":
            source += '''
    def select(self):
        return next((row for row in self._drivetrain.fluid_circuits if row.kind == 1), None)

    def step(self, requested: float) -> float:
        circuit = self.select()
        previous = circuit.flow_capacity_kg_s if circuit is not None else -1.0
        if circuit is not None:
            circuit.flow_capacity_kg_s = requested
        return previous
'''
        else:
            source += '''
    def select(self):
        return next((row for row in self._drivetrain.fluid_circuits if row.kind == 1), None)

    def step(self, requested: float) -> float:
        circuit = self.select()
        if circuit is not None:
            circuit.flow_capacity_kg_s = requested
            return requested
        return -1.0
'''
        records.update({
            "Drivetrain": {"identity": f"{drivetrain_module}.Drivetrain", "fields": drivetrain_fields},
            "Engine": {"identity": "borrowed_circuit.Engine", "fields": engine_fields},
        })
        bindings = [{"function": name, "parameter": "self", "record": "Engine"}
                    for name in ("Engine.select", "Engine.step")]
        values = []
        entry = "Engine.step"
    else:
        source += '''
def select(circuits: list[Circuit]):
    return next((row for row in circuits if row.kind == 1), None)

def step(circuits: list[Circuit], requested: float) -> float:
    circuit = select(circuits)
    if circuit is not None:
        circuit.flow_capacity_kg_s = requested
        return requested
    return -1.0
'''
        bindings = []
        values = [{**table_field, "function": name, "parameter": "circuits", "python_type": "builtins.list"}
                  for name in ("select", "step")]
        entry = "step"
    policy = ExtractionContract(ROOT / "extraction_contracts/program_extraction.yaml").with_program_abi({
        "records": records, "bindings": bindings, "values": values,
    })
    if dependency is not None:
        policy = policy.with_sources([(drivetrain_module, dependency)])
    book = IdentityBook()
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, entry, name="borrowed_circuit", source_module="borrowed_circuit",
        extraction_contract=policy, identity_book=book, runtime_closure_only=True,
        progress=lambda _: None, progress_bars=False,
    )
    returns = book.page(SOURCE_CALL_BORROWED_ROW_RETURN)
    assert any(returns.latest(row).record == "Circuit" and returns.latest(row).optional
               for row in returns.rows())
    if owner in {"factory", "imported_factory"}:
        assert book.page(SOURCE_FIELD_FACTORY_RESULT).latest(
            ("borrowed_circuit", "Engine", "_drivetrain"),
        ) == "Drivetrain"
    table, = module.sequence_tables[symbol].sequences.values()
    parameters = dict(module.functions[symbol].metadata["parameter_names"])
    kinds = np.array([0, 1, 1], dtype=np.int64)
    flows = np.array([3.0, 4.0, 5.0], dtype=np.float64)
    feeds = {
        table.column_value_ids[0]: kinds,
        table.column_value_ids[1]: flows,
        table.length_address_id: np.array([len(kinds)], dtype=np.int64),
        table.capacity_value_id: np.array([len(kinds)], dtype=np.int64),
        table.status_address_id: np.zeros(1, dtype=np.int32),
        parameters["requested"]: np.array([42.0], dtype=np.float64),
    }
    if operation == "read_modify_write":
        feeds[parameters["kind"]] = np.array([1], dtype=np.int64)
    artifact = emit_ssa_function_to_llvm(module, symbol)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)
    execution = prepare_artifact_execution(native, feeds)
    result, = (value for value, role in zip(artifact.buffer_order, artifact.buffer_roles) if role == "output")
    first = 46.0 if operation == "read_modify_write" else 42.0
    assert execution.run().buffers[result].item() == (4.0 if operation == "conditional_read" else 42.0)
    assert flows.tolist() == [3.0, first, 5.0]
    kinds[:] = 0
    assert execution.run().buffers[result].item() == -1.0
    assert flows.tolist() == [3.0, first, 5.0]
    kinds[0] = 1
    if operation == "read_modify_write":
        feeds[parameters["kind"]][0] = -1
        assert execution.run().buffers[result].item() == -1.0
        assert flows.tolist() == [3.0, first, 5.0]
        feeds[parameters["kind"]][0] = 1
    assert execution.run().buffers[result].item() == (3.0 if operation == "conditional_read" else 42.0)
    zero = 45.0 if operation == "read_modify_write" else 42.0
    assert flows.tolist() == [zero, first, 5.0]
    feeds[table.length_address_id][0] = 0
    assert execution.run().buffers[result].item() == -1.0
    assert flows.tolist() == [zero, first, 5.0]
