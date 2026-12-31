from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.native_faults import NativeKeyError
from src.compiler.concordance_declarations import SEQUENCE_COLUMN_STORAGE, SOURCE_AGGREGATE_VALUE_ORIGIN
from src.compiler.ssa_record_return_state import function_scope_of
from src.compiler.ssa_storage_requirements import function_storage_requirements
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


@pytest.mark.parametrize("access", ["absent", "explicit", "forced", "required", "mixed", "overwrite", "spread",
                                    "get-history"])
def test_native_mapping_guard_reads_the_current_key_version(tmp_path, access):
    initial = {
        "absent": '{"span": span}',
        "explicit": '{"span": span, "mode": 2.0}',
        "forced": '{"span": span, "mode": 2.0, "force": 0.0}',
        "required": '{"span": span}',
        "mixed": '{"span": span}',
        "overwrite": '{"span": span}',
        "spread": '{"span": span}',
        "get-history": '{"span": span}',
    }[access]
    value = 1 if access == "mixed" else 1.0
    source = f"""\
def root(span: float) -> float:
    edge = {initial}
    authored = "mode" in edge
    edge["mode"] = {value!r}
"""
    if access == "overwrite":
        source = """\
def root(span: float) -> float:
    edge = {"span": span}
    before = edge["span"]
    edge["span"] = 3
    after = edge["span"]
    return float(before) * 10.0 + float(after)
"""
    elif access == "spread":
        source = """
def root(span: float) -> float:
    options = {"other": span + 2.0, "span": -50.0}
    edge = {**options, "span": span}
    options["other"] = 4.0
    options["mode"] = 3.0
    if "mode" not in edge:
        return edge["other"] + 10.0 * edge["span"] + options["other"] * options["mode"]
    return span - 10.0
"""
    elif access == "get-history":
        source = """\
def root(span: float) -> float:
    edge = {"span": span}
    before = edge.get("span", 2.0)
    missing = edge.get("route", span * 3.0)
    edge["span"] = 3.0
    edge["route"] = 7.0
    after = edge.get("span", -1.0)
    return 10.0 * before + missing + after
"""
    elif access == "required":
        source += '    return edge["force"]\n'
    else:
        result = 'float(edge["span"]) + float(edge["mode"])' if access == "mixed" else "span + 10.0"
        source += f"""\
    if bool(edge.get("force", authored)):
        return 100.0 + span
    if "mode" in edge:
        return {result}
    return span
"""
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="mapping_guard_version", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )
    root = module.functions[symbol]
    if access == "get-history":
        sources = module.metadata["identity_book"].page(SOURCE_AGGREGATE_VALUE_ORIGIN)
        assert len({sources.latest(row) for row in sources.rows()}) >= 3
    if access in {"mixed", "overwrite"}:
        stores = [instruction for block in root.blocks.values() for instruction in block.instrs
                  if instruction.attributes.get("ssa_sequence_operation") == "table_store"]
        assert len(stores) == 2
        assert all(store.attributes.get("native_type_tag_sequence") for store in stores)
        requirements = function_storage_requirements(module, symbol)
        scope = function_scope_of(root)
        storage = module.metadata["identity_book"].page(SEQUENCE_COLUMN_STORAGE)
        columns = [requirements[value_id] for owner, _, value_id in storage.rows() if owner == scope]
        assert {column.dtype for column in columns} == {"int64", "float64"}
        for column in columns:
            assert not column.dynamic
            assert column.element_count >= (2 if access == "mixed" else 1)
    native = emit_ssa_function_to_llvm(module, symbol)
    assert native.complete, native.shortfalls
    compiled = compile_artifact(native, directory=tmp_path)
    slot = dict(root.metadata["parameter_names"])["span"]
    (returned,) = next(ins.args for block in root.blocks.values() for ins in block.instrs
                       if ins.op == "Ret")
    reference = {}
    exec(source, reference)
    for span in (0.0, 3.25, -18.5):
        runner = prepare_artifact_execution(compiled, {slot: np.array([span])})
        if access == "required":
            with pytest.raises(NativeKeyError):
                runner.run()
        else:
            result = runner.run()
            assert result.buffers[returned.id].item() == reference["root"](span)


def test_native_mapping_default_is_evaluated_on_hit_and_miss(tmp_path):
    source = """\
from dataclasses import dataclass

@dataclass
class Counter:
    count: float

def next_default(counter: Counter, span: float) -> float:
    counter.count += 1.0
    return span * 3.0

def root(counter: Counter, span: float, key: int) -> float:
    values = {1: span}
    return values.get(key, next_default(counter, span))
"""
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="eager_mapping_fallback", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )
    root = module.functions[symbol]
    parameters = dict(root.metadata["parameter_names"])
    count_id = next(arg.id for arg in root.args if (arg.accounting or {}).get("program_abi_field") == "count")
    (returned,) = next(ins.args for block in root.blocks.values() for ins in block.instrs if ins.op == "Ret")
    llvm = emit_ssa_function_to_llvm(module, symbol)
    assert llvm.complete, llvm.shortfalls
    compiled = compile_artifact(llvm, directory=tmp_path)
    count = np.array([4.0])
    for key, expected, calls in ((1, 2.5, 1), (2, 7.5, 2)):
        execution = prepare_artifact_execution(compiled, {
            count_id: count,
            parameters["span"]: np.array([2.5]),
            parameters["key"]: np.array([key], dtype=np.int64),
        }).run()
        assert count.item() == 4.0 + calls
        assert execution.buffers[returned.id].item() == expected


def test_native_mapping_fallback_can_write_to_the_same_mapping_before_lookup(tmp_path):
    source = """\
def set_value(mapping: dict[int, float], key: int, span: float) -> float:
    mapping[key] = span + 1.0
    return span * 3.0

def root(span: float, key: int) -> float:
    mapping = {1: span, 2: 0.0}
    return mapping.get(key, set_value(mapping, key, span))
"""
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="eager_mapping_update", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )
    root = module.functions[symbol]
    parameters = dict(root.metadata["parameter_names"])
    (returned,) = next(ins.args for block in root.blocks.values() for ins in block.instrs if ins.op == "Ret")
    llvm = emit_ssa_function_to_llvm(module, symbol)
    assert llvm.complete, llvm.shortfalls
    compiled = compile_artifact(llvm, directory=tmp_path)
    for key in (1, 2, 3):
        execution = prepare_artifact_execution(compiled, {
            parameters["span"]: np.array([3.25]),
            parameters["key"]: np.array([key], dtype=np.int64),
        }).run()
        assert execution.buffers[returned.id].item() == 4.25


@pytest.mark.parametrize("selection", ["literal", "computed", "moved-cross-source"])
def test_native_deferred_scalar_field_becomes_present_only_after_write(tmp_path, monkeypatch, selection):
    source = """\
from dataclasses import dataclass

@dataclass
class Sample:
    scale: float

    def update(self, value: float):
        self.measurement = value * self.scale

def reading(sample: Sample, default: float) -> float:
    return getattr(sample, 'measurement', default)

def root(scale: float, delta: float, tick: bool) -> float:
    sample = Sample(scale)
    before = reading(sample, 2.5)
    if tick:
        sample.update(delta)
    after = reading(sample, -4.0)
    return 10.0 * before + after
"""
    if selection != "literal":
        source = source.replace("@dataclass", 'FIELD_NAMES = ("scale", "measurement", "scale")\n\n@dataclass')
        source = source.replace("def reading(sample: Sample, default: float) -> float:\n"
                                "    return getattr(sample, 'measurement', default)", """\
def put(current, delta: float) -> float:
    if isinstance(current, float):
        return current * 10.0 + delta
    return -5000.0

def reading(sample: Sample, values: list[float]) -> float:
    out = [put(getattr(sample, name, -3.0), delta) for name, delta in zip(FIELD_NAMES, values)]
    return out[0] + 10.0 * out[1] + 100.0 * out[2]""")
        source = source.replace("tick: bool)", "tick: bool, values: list[float])")
        source = source.replace("reading(sample, 2.5)", "reading(sample, values)")
        source = source.replace("reading(sample, -4.0)", "reading(sample, values)")
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    if selection == "moved-cross-source":
        from src.compiler.extraction_contract import ExtractionContract

        start, end = source.index("@dataclass"), source.index("def put(")
        definition = source[start:end].replace(
            "        self.measurement = value * self.scale",
            '        """Write the measured value.\n'
            '        Its stored zero is observable by callers.\n'
            '        """\n'
            "        first, second = parts(value)\n"
            "        if value > 0.0:\n"
            "            self.measurement = first * self.scale + second\n"
            "        else:\n"
            "            self.measurement = value",
        )
        fixture = tmp_path / "moved_attribute_store.py"
        fixture.write_text(
            "from dataclasses import dataclass\n\n"
            "def parts(value: float) -> tuple[float, float]:\n"
            "    return value, value + 1.0\n\n" + definition,
            encoding="utf-8",
        )
        source = "from moved_attribute_store import Sample\n\n" + source[:start] + source[end:]
        monkeypatch.syspath_prepend(str(tmp_path))
        contract = ExtractionContract(contract).with_sources(((fixture.stem, fixture),))
        abi = contract.program_abi.receipt()
        abi["records"]["Sample"] = {
            "identity": "moved_attribute_store.Sample",
            "fields": {"scale": {"storage": "scalar", "dtype": "float64", "rank": 0, "mutable": False}},
        }
        contract = contract.with_program_abi(abi)
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="native_deferred_scalar_field", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )
    root = module.functions[symbol]
    parameters = dict(root.metadata["parameter_names"])
    (returned,) = next(ins.args for block in root.blocks.values() for ins in block.instrs if ins.op == "Ret")
    llvm = emit_ssa_function_to_llvm(module, symbol)
    assert llvm.complete, llvm.shortfalls
    compiled = compile_artifact(llvm, directory=tmp_path)
    reference = {}
    exec(source, reference)
    for delta, tick in ((3.0, False), (3.0, True), (0.0, True), (-4.0, True)):
        feeds = {
            parameters["scale"]: np.array([2.0]),
            parameters["delta"]: np.array([delta]),
            parameters["tick"]: np.array([tick], dtype=np.bool_),
        }
        arguments = (2.0, delta, tick)
        if selection != "literal":
            values = [1.0, -0.5, 8.0]
            arguments = (*arguments, values)
            sequence = module.sequence_tables[symbol].sequences[parameters["values"]]
            feeds.update({
                sequence.column_value_ids[0]: np.array(values),
                sequence.length_address_id: np.array([len(values)], dtype=np.int64),
                sequence.capacity_value_id: np.array([len(values)], dtype=np.int64),
                sequence.status_address_id: np.zeros(1, dtype=np.int32),
            })
        expected = reference["root"](*arguments)
        execution = prepare_artifact_execution(compiled, feeds).run()
        assert execution.buffers[returned.id].item() == expected


def test_native_constructor_helper_writes_reach_computed_getattr(tmp_path):
    source = """\
from dataclasses import dataclass

FIELD_NAMES = ('radius', 'mass', 'inertia')

@dataclass
class Model:
    scale: float

    def __post_init__(self):
        self.configure()

    def configure(self):
        self.radius = self.scale / 3.0
        self.mass = self.scale * 2.0
        self.inertia = self.scale + 8.0

def _put(current, delta: float) -> float:
    if isinstance(current, float):
        return current * 4.0 + delta
    return -100000.0

def root(scale: float, values: list[float]) -> float:
    model = Model(scale)
    updated = [_put(getattr(model, name, 0.0), delta) for name, delta in zip(FIELD_NAMES, values)]
    return updated[0] + 2.0 * updated[1] + 4.0 * updated[2]
"""
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="native_constructor_helper_fields", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )
    root = module.functions[symbol]
    parameters = dict(root.metadata["parameter_names"])
    sequence = module.sequence_tables[symbol].sequences[parameters["values"]]
    (returned,) = next(instruction.args for block in root.blocks.values()
                       for instruction in block.instrs if instruction.op == "Ret")
    artifact = emit_ssa_function_to_llvm(module, symbol)
    assert artifact.complete, artifact.shortfalls
    compiled = compile_artifact(artifact, directory=tmp_path)
    reference = {}
    exec(source, reference)
    for scale, values in ((6.0, [1.0, -2.0, 3.5]), (-12.0, [0.125, 3.0, -10.0])):
        execution = prepare_artifact_execution(compiled, {
            parameters["scale"]: np.array([scale]),
            sequence.column_value_ids[0]: np.array(values),
            sequence.length_address_id: np.array([len(values)], dtype=np.int64),
            sequence.capacity_value_id: np.array([len(values)], dtype=np.int64),
            sequence.status_address_id: np.zeros(1, dtype=np.int32),
        }).run()
        assert execution.buffers[returned.id].item() == reference["root"](scale, values)


def test_layout_pursuit_admits_dependencies_of_returned_storage(tmp_path, monkeypatch):
    import ast

    from src.compiler.extraction_contract import ExtractionContract
    from src.transmogrifier.graph.graph_express2 import ProcessGraph

    effects = tmp_path / "return_storage_effects.py"
    effects.write_text(
        "def measure(scale: float) -> float:\n    return scale / 2.0\n"
        "def inspect_rows(mapping: dict) -> int:\n    return len(mapping['rows'])\n"
        "def unrelated(scale: float) -> float:\n    return scale + 1.0\n",
        encoding="utf-8",
    )
    builder = tmp_path / "return_storage_builder.py"
    builder.write_text("""\
from return_storage_effects import inspect_rows, measure, unrelated

def annotate(mapping: dict):
    inspect_rows(mapping)
    return mapping

def make_rows():
    rows = []

    def insert(identity, **fields):
        rows.append({"identity": identity, **fields})

    return rows, insert

def build(scale: float):
    rows, insert = make_rows()
    spare = 2.0
    unrelated(spare)
    payload = measure(scale)
    insert("selected", payload=payload)
    return annotate({"rows": rows})
""", encoding="utf-8")
    owner = tmp_path / "return_storage_owner.py"
    owner.write_text("""\
from dataclasses import dataclass
from return_storage_builder import build

@dataclass
class Model:
    scale: float

    def __post_init__(self):
        self.configure()

    def configure(self):
        graph = build(self.scale)
        row = next(row for row in graph["rows"] if row["identity"] == "selected")
        self.reading = row["payload"]
""", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    policy = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_sources((file.stem, file) for file in (effects, builder, owner))
    source = ast.parse(
        "from return_storage_owner import Model\n"
        "def root(scale: float):\n"
        "    return Model(scale)\n"
    )
    graph = ProcessGraph(materialize_memory=False)
    graph.build_from_ast(
        source, resolve_unresolved_parents=True, parent_include=policy,
        pursuit_roots=("root",), progress=lambda _: None,
    )

    source_calls = {}
    for _, data in graph.G.nodes(data=True):
        expression = data.get("expr_obj")
        if not isinstance(expression, ast.Call) or not isinstance(expression.func, ast.Name):
            continue
        target = (data.get("attributes") or {}).get("resolved_ast_parent")
        if target is not None:
            definition = graph.G.nodes[target]["expr_obj"]
            source_calls[expression.func.id] = definition
    for name in ("measure", "inspect_rows"):
        definition = source_calls[name]
        assert definition._python_source_identity == (effects.stem, name)
        assert not getattr(definition, "_source_pursuit_active", False)
    assert "unrelated" not in source_calls


@pytest.mark.parametrize("selection", ["property", "merged", "merged_none", "both_optional", "borrowed"])
def test_native_property_projects_the_optional_record_and_its_presence(
    tmp_path, monkeypatch, selection,
):
    from src.compiler.extraction_contract import ExtractionContract

    fixture = tmp_path / f"optional_record_property_{selection}.py"
    local_annotation = "Reading | None" if selection == "both_optional" else "Reading"
    fixture.write_text(f"""\
from dataclasses import dataclass

@dataclass
class Reading:
    value: float

@dataclass
class Device:
    local: {local_annotation}
    stored: Reading | None = None

    @property
    def measurement(self) -> Reading | None:
        "Read the optional record owned by the device."
        return self.stored

@dataclass
class Cache:
    device: Device

    def borrowed(self):
        return self.device
""", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    policy = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_sources(((fixture.stem, fixture),))
    policy = policy.with_execution({
        **policy.execution.receipt(),
        "host_runtime": "native",
        "native_lowering": "required",
        "python_callbacks": "reject",
        "unlowered_behavior": "reject",
        "require_full_native": True,
    })
    select = (
        "    item = device.measurement\n"
        if selection == "property" else
        "    if local:\n        item = device.local\n    else:\n        item = device.measurement\n"
    )
    read = (
        "    if item is None:\n        value = 17.25\n    else:\n        value = item.value\n"
        if selection == "merged_none" else
        "    if item is not None:\n        value = item.value\n    else:\n        value = 17.25\n"
    )
    receiver = "cache: Cache" if selection == "borrowed" else "device: Device"
    acquire = "    device = cache.borrowed()\n" if selection == "borrowed" else ""
    source = f"""\
from {fixture.stem} import Cache, Device

def adjust(value, offset: float) -> float:
    if isinstance(value, float):
        return value + offset
    return -1.0

def root({receiver}, local: bool, offset: float) -> float:
{acquire}{select}{read}    return adjust(value, offset)
"""
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="optional_record_property_native",
        extraction_contract=policy, progress=lambda _: None, progress_bars=False,
    )
    native = emit_ssa_function_to_llvm(module, symbol)
    assert native.complete, native.shortfalls
    compiled = compile_artifact(native, directory=tmp_path)
    root = module.functions[symbol]
    parameter = "cache" if selection == "borrowed" else "device"
    prefix = "device." if selection == "borrowed" else ""
    slots = {
        arg.accounting["program_abi_field"].removeprefix(prefix): arg.id
        for arg in root.args if (arg.accounting or {}).get("program_abi_parameter") == parameter
    }
    parameters = dict(root.metadata["parameter_names"])
    (returned,) = next(ins.args for block in root.blocks.values() for ins in block.instrs
                       if ins.op == "Ret")
    cases = [
        (False, False, 123.0, True), (False, True, 0.0, True), (False, True, -11.5, True),
    ]
    if selection != "property":
        cases.extend(((True, False, 123.0, True), (True, True, 0.0, True)))
    if selection == "both_optional":
        cases.extend(((True, True, 11.0, False), (False, True, 11.0, False),
                      (True, False, 11.0, False), (False, False, 11.0, False)))
    for local, present, value, local_present in cases:
        feeds = {
            slots["stored"]: np.array([present], dtype=np.bool_),
            slots["stored.value"]: np.array([value], dtype=np.float64),
            parameters["offset"]: np.array([2.5], dtype=np.float64),
        }
        if selection != "property":
            feeds[parameters["local"]] = np.array([local], dtype=np.bool_)
            feeds[slots["local.value"]] = np.array([36.0], dtype=np.float64)
        if selection == "both_optional":
            feeds[slots["local"]] = np.array([local_present], dtype=np.bool_)
        result = prepare_artifact_execution(compiled, feeds).run()
        expected = (36.0 if local_present else 17.25) if local else (value if present else 17.25)
        assert result.buffers[returned.id].item() == expected + 2.5


@pytest.mark.parametrize("backend", ["llvm", "c", "fortran"])
def test_native_selected_record_writes_keep_the_original_slots_and_read_versions(
    backend, tmp_path, monkeypatch,
):
    from src.compiler.concordance_declarations import RECORD_FIELD_REFERENCE
    from src.compiler.extraction_contract import ExtractionContract

    fixture = tmp_path / f"selected_write_device_{backend}.py"
    fixture.write_text("""
from dataclasses import dataclass

@dataclass
class Reading:
    value: float

@dataclass
class Device:
    local: Reading
    stored: Reading | None

    @property
    def measurement(self) -> Reading | None:
        return self.stored
""", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_sources(((fixture.stem, fixture),))
    contract = contract.with_execution({
        **contract.execution.receipt(), "host_runtime": "native",
        "native_lowering": "required", "python_callbacks": "reject",
        "unlowered_behavior": "reject", "require_full_native": True,
    })
    source = f"""
from {fixture.stem} import Device

def root(device: Device, local: bool, delta: float) -> float:
    if local:
        selected = device.local
    else:
        selected = device.measurement
    earlier = device.local.value
    score = 0.0
    if selected is not None:
        before = selected.value
        selected.value += delta
        middle = selected.value
        selected.value += delta * 2.0
        score = 100.0 * before + 10.0 * middle + selected.value
    stored = device.stored
    if stored is not None:
        return 1000.0 * earlier + score + 10.0 * device.local.value + stored.value
    return 1000.0 * earlier + score + 10.0 * device.local.value
"""
    module, outputs, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="selected_record_write",
        extraction_contract=contract, progress=lambda _: None, progress_bars=False,
    )
    root = module.functions[symbol]
    (output,) = outputs[symbol]
    refs = module.metadata["identity_book"].page(RECORD_FIELD_REFERENCE)
    (reference_slot,) = [row[-1] for row in refs.rows() if row[0] == function_scope_of(root)]
    stores = [
        item for block in root.blocks.values() for item in block.instrs
        if item.attributes.get("record_field_reference") and item.op == "Store"
    ]
    assert [item.args[1].id for item in stores] == [reference_slot, reference_slot]

    if backend == "llvm":
        artifact = emit_ssa_function_to_llvm(module, symbol)
        assert artifact.complete, artifact.shortfalls
        compiled = compile_artifact(artifact, directory=tmp_path)

        def prepare(feeds):
            return prepare_artifact_execution(compiled, feeds)
    elif backend == "c":
        from src.compiler.ssa_c_backend import emit_ssa_to_c

        artifact = emit_ssa_to_c(module, symbol)
        assert artifact.complete, artifact.shortfalls
        artifact.compile(tmp_path)
        prepare = artifact.prepare_execution
    else:
        from src.compiler.fortran_c_shell import compile_fortran_module_c_shell
        from src.compiler.ssa_fortran_backend import FortranCoreNative, emit_module, fortran_compiler

        if fortran_compiler() is None:
            pytest.skip("Fortran compiler unavailable")
        artifact = emit_module(
            module, name="selected_record_write", outputs=outputs,
            extra_roots=(symbol,), progress=lambda _: None,
        )
        assert artifact.complete, artifact.shortfalls
        compiled = compile_fortran_module_c_shell(artifact, {}, tmp_path, entrypoint=symbol, library=True)
        prepare = FortranCoreNative(
            compiled.executable_path, artifact.api.entry_point(symbol), artifact.api,
        ).prepare_execution

    reference = {}
    exec(source, reference)
    definitions = import_module(fixture.stem)
    parameters = dict(root.metadata["parameter_names"])
    slots = {
        arg.accounting["program_abi_field"]: arg.id
        for arg in root.args if (arg.accounting or {}).get("program_abi_parameter") == "device"
    }
    for local in (False, True):
        for present in (False, True):
            for delta in (1.0, -0.5):
                stored = definitions.Reading(4.0) if present else None
                device = definitions.Device(definitions.Reading(2.5), stored)
                expected = reference["root"](device, local, delta)
                execution = prepare({
                    parameters["local"]: np.array([local]),
                    parameters["delta"]: np.array([delta]),
                    slots["local.value"]: np.array([2.5]),
                    slots["stored.value"]: np.array([4.0]),
                    slots["stored"]: np.array([present]),
                })
                execution.run()
                assert execution.buffers[output.id].item() == expected
                assert execution.buffers[slots["local.value"]].item() == device.local.value
                assert execution.buffers[slots["stored.value"]].item() == (stored.value if present else 4.0)


def test_native_method_returns_its_held_record_slot(tmp_path, monkeypatch):
    from src.compiler.extraction_contract import ExtractionContract

    fixture = tmp_path / "returned_held_record.py"
    fixture.write_text("""\
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Reading:
    value: float

@dataclass
class Cache:
    stored: Reading

    def reading(self):
        return self.stored
""", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    policy = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_sources(((fixture.stem, fixture),))
    policy = policy.with_execution({
        **policy.execution.receipt(),
        "host_runtime": "native", "native_lowering": "required", "python_callbacks": "reject",
        "unlowered_behavior": "reject", "require_full_native": True,
    })
    module, _, (symbol,) = lower_ast_source_to_ssa("""\
from returned_held_record import Cache

def score(reading, offset: float) -> float:
    if isinstance(reading, float):
        return reading + offset
    return -200.0

def root(cache: Cache, offset: float) -> float:
    output = cache.reading()
    return score(output.value, offset)
""", "root", name="native_returned_held_record", extraction_contract=policy,
        progress=lambda _: None, progress_bars=False)

    root = module.functions[symbol]
    member, = (arg.id for arg in root.args if (arg.accounting or {}).get("program_abi_field") == "stored.value")
    call, = (record for record in module.call_table[symbol] if record.callee_name == "reading")
    returned_record_id = call.result_bindings[0][1]
    returned_record = module.record_tables[symbol].records[returned_record_id]
    assert returned_record.fields[0].value_ids == (member,)

    native = emit_ssa_function_to_llvm(module, symbol)
    assert native.complete, native.shortfalls
    compiled = compile_artifact(native, directory=tmp_path)
    offset_id = dict(root.metadata["parameter_names"])["offset"]
    (returned,) = next(ins.args for block in root.blocks.values() for ins in block.instrs if ins.op == "Ret")
    for value, offset in ((0.0, 11.0), (14.5, -5.0), (-123.5, 0.125)):
        result = prepare_artifact_execution(compiled, {
            member: np.array([value], dtype=np.float64),
            offset_id: np.array([offset], dtype=np.float64),
        }).run()
        assert result.buffers[returned.id].item() == value + offset


@pytest.mark.parametrize("declared_field", [True, False], ids=["annotated", "from-writes"])
def test_zip_selected_nested_record_field_carries_native_union_into_call(
    tmp_path, monkeypatch, declared_field,
):
    records = """\
from dataclasses import dataclass

NAMES = ('demand', 'held', 'target')

@dataclass(frozen=True)
class Inputs:
    demand: float
    held: bool
    target: float | None
"""
    holder = """\

@dataclass
class System:
    inputs: Inputs
"""
    program = """\
def convert(current, value: float) -> float:
    if isinstance(current, bool):
        return 10.0 + value
    if isinstance(current, float):
        return value
    return 100.0 + value

def root(system: System, values: list[float]) -> float:
    converted = [convert(getattr(system.inputs, name), value)
                 for name, value in zip(NAMES, values)]
    return 4.0 * converted[0] + 2.0 * converted[1] + converted[2]
"""
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    if declared_field:
        source = records + holder + program
    else:
        # A read through the unannotated field asks source pursuit to join
        # its constructor and reassignment. The partial ABI knows the
        # containing class but does not declare that field.
        module_name = "record_selection_source_fixture"
        fixture = tmp_path / f"{module_name}.py"
        fixture.write_text(records + """\
    def demand_read(self) -> float:
        return self.demand

class System:
    def __init__(self):
        self.standby = False
        self.inputs = Inputs(0.0, False, None)

    def stage(self, inputs: Inputs):
        self.inputs = inputs
""", encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        policy = yaml.safe_load(contract.read_text(encoding="utf-8"))
        policy["sources"] = [{"name": module_name, "path": str(fixture)}]
        policy["program_abi"]["records"]["System"] = {
            "identity": f"{module_name}.System",
            "fields": {"standby": {"storage": "scalar", "dtype": "bool",
                                   "default": False, "constant": True}},
        }
        contract = tmp_path / "extraction.yaml"
        contract.write_text(yaml.safe_dump(policy), encoding="utf-8")
        source = f"from {module_name} import Inputs, System, NAMES\n\n" + program.replace(
            "return 4.0 *", "return system.inputs.demand_read() + 4.0 *",
        )
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="record_selected_field_native", runtime_closure_only=True,
        extraction_contract=contract, progress=lambda _: None, progress_bars=False,
    )
    root = module.functions[symbol]
    parameters = dict(root.metadata["parameter_names"])
    readings = module.sequence_tables[symbol].sequences[int(parameters["values"])]
    field_parts = {
        (arg.accounting["program_abi_field"].split(".")[-1],
         bool(arg.accounting.get("program_abi_optional_presence"))): arg.id
        for arg in root.args
        if (arg.accounting or {}).get("program_abi_parameter") == "system"
    }
    (returned,) = next(ins.args for block in root.blocks.values() for ins in block.instrs
                       if ins.op == "Ret")

    llvm = emit_ssa_function_to_llvm(module, symbol)
    assert llvm.complete, llvm.shortfalls
    compiled = compile_artifact(llvm, directory=tmp_path)
    namespace = {"__name__": "selected_field_reference"}
    exec(compile(source, "<selected-field-reference>", "exec", dont_inherit=True), namespace)

    for present, values in (
        (False, [1.25, -0.5, 8.0]),
        (True, [-7.0, 0.5, -2.0]),
        (True, [2.125, 3.25, 4.5, 1000.0]),
    ):
        # Deliberately keep the same nonzero numeric payload for a missing
        # optional field. Its presence bit alone determines the None arm.
        feeds = {
            readings.column_value_ids[0]: np.array(values, dtype=np.float64),
            readings.length_address_id: np.array([len(values)], dtype=np.int64),
            readings.capacity_value_id: np.array([len(values)], dtype=np.int64),
            readings.status_address_id: np.zeros(1, dtype=np.int32),
            field_parts["demand", False]: np.array([12.5], dtype=np.float64),
            field_parts["held", False]: np.array([False], dtype=np.bool_),
            field_parts["target", False]: np.array([-90.0], dtype=np.float64),
            field_parts["target", True]: np.array([present], dtype=np.bool_),
        }
        result = prepare_artifact_execution(compiled, feeds).run()
        inputs = namespace["Inputs"](12.5, False, -90.0 if present else None)
        system = namespace["System"](inputs) if declared_field else namespace["System"]()
        if not declared_field:
            system.stage(inputs)
        expected = namespace["root"](system, values)
        assert result.buffers[returned.id].item() == expected


@pytest.mark.parametrize("case", [
    "field-types", "field-and-default-values", "constructor-field", "constructor-helper-field",
    "constructor-imported-helper-field", "constructor-computed-helper-field",
    "constructor-imported-record-field", "constructor-guarded-optional-helper-field",
])
def test_native_computed_record_getattr_with_default(tmp_path, monkeypatch, case):
    mixed = case == "field-types"
    computed = case in {"constructor-computed-helper-field", "constructor-imported-record-field"}
    guarded = case == "constructor-guarded-optional-helper-field"
    fields = "    demand: float\n"
    if mixed:
        fields += "    held: bool\n    target: float | None\n"
        keys = ("demand", "held", "missing", "target")
        put = """\
    if isinstance(current, bool):
        return 10.0 + value
    if current is None:
        return 100.0 + value
    return value
"""
    else:
        fields += "    spare: float\n"
        keys = ("demand", "missing", "spare")
        put = "    return current * 3.0 - value\n"
    slots = tuple(name for name in keys if name != "missing")
    declaration = f"class Sim:\n    __slots__ = {slots!r}\n{fields}"
    constructed = case.startswith("constructor-")
    if constructed:
        keys = ("demand", "spare", "demand")
        declaration = """\
from dataclasses import dataclass

@dataclass
class Sim:
    demand: float

    def __post_init__(self):
        self.spare = -4.0
"""
        if case == "constructor-helper-field":
            declaration = declaration.replace("        self.spare = -4.0", """\
        self._build()

    def _build(self):
        self._configure()

    def _configure(self):
        if self.demand >= 0.0:
            self.spare = -4.0
        else:
            self.spare = 5.0""")
        if computed:
            declaration = declaration.replace("@dataclass\nclass Sim:", """\
@dataclass
class Geometry:
    displacement: float
    cylinders: int

@dataclass
class Sim:""").replace("    demand: float\n", """\
    demand: float
    geometry: Geometry
""").replace("        self.spare = -4.0", """\
        self._build()

    def _build(self):
        geometry = self.geometry
        if self.demand >= 0.0:
            self.spare = (geometry.displacement / 1000.0) / max(geometry.cylinders, 1)
        else:
            self.spare = geometry.displacement / min(geometry.cylinders, 4, 8)

    def unrelated(self):
        self.spare = object()
""")
        if guarded:
            declaration = """\
from dataclasses import dataclass

@dataclass
class Settings:
    limit: float | None

@dataclass
class Sim:
    demand: float
    settings: Settings

    def __post_init__(self):
        self._build()

    def _build(self):
        settings = self.settings
        self.spare = settings.limit if settings.limit is not None else self.demand * 0.75
"""
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    bindings = {}
    if case == "constructor-imported-helper-field":
        provider = tmp_path / "record_layout_provider.py"
        provider.write_text("def offset(value: float) -> float:\n    return value + 10.0\n", encoding="utf-8")
        owner = tmp_path / "record_layout_owner.py"
        owner.write_text("from record_layout_provider import offset\n" + declaration.replace(
            "        self.spare = -4.0", """\
        self._build()

    def _build(self):
        self.spare = offset(self.demand) if self.demand >= 0.0 else 2.0""",
        ), encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        policy = yaml.safe_load(contract.read_text(encoding="utf-8"))
        policy["sources"] = [{"name": file.stem, "path": str(file)} for file in (owner, provider)]
        contract = tmp_path / "extraction.yaml"
        contract.write_text(yaml.safe_dump(policy), encoding="utf-8")
        declaration = "from record_layout_owner import Sim"
    if case == "constructor-imported-record-field":
        geometry_module = tmp_path / "record_layout_geometry.py"
        owner = tmp_path / "record_layout_outer.py"
        imports, rest = declaration.split("@dataclass\nclass Geometry:\n", 1)
        geometry, sim = rest.split("@dataclass\nclass Sim:\n", 1)
        geometry_module.write_text(imports + "@dataclass\nclass Geometry:\n" + geometry, encoding="utf-8")
        owner.write_text(
            imports + "from record_layout_geometry import Geometry\n\n@dataclass\nclass Sim:\n" + sim,
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        bindings["Sim"] = import_module(owner.stem).Sim
        policy = yaml.safe_load(contract.read_text(encoding="utf-8"))
        policy["sources"] = [{"name": owner.stem, "path": str(owner)}]
        policy["program_abi"]["records"]["Sim"] = {
            "identity": f"{owner.stem}.Sim",
            "fields": {"demand": {"storage": "scalar", "dtype": "float64"}},
        }
        contract = tmp_path / "extraction.yaml"
        contract.write_text(yaml.safe_dump(policy), encoding="utf-8")
        declaration = f"from {owner.stem} import Sim\nfrom {geometry_module.stem} import Geometry"
    source = f"""\
FIELD_NAMES = {keys!r}

{declaration}
def _put(current, value: float) -> float:
{put}
def root(sim: Sim, values: list[float]) -> float:
    readings = [_put(getattr(sim, name, 0.0), value)
                for name, value in zip(FIELD_NAMES, values)]
    return {" + ".join(f"{2.0 ** i} * readings[{i}]" for i in range(len(keys)))}
"""
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="record_selected_field_default_native",
        runtime_closure_only=True, extraction_contract=contract,
        python_bindings=bindings, progress=lambda _: None, progress_bars=False,
    )
    root = module.functions[symbol]
    field_parts = {
        (arg.accounting["program_abi_field"], bool(arg.accounting.get("program_abi_optional_presence"))): arg.id
        for arg in root.args
        if (arg.accounting or {}).get("program_abi_parameter") == "sim"
    }
    parameters = dict(root.metadata["parameter_names"])
    sequence = module.sequence_tables[symbol].sequences[int(parameters["values"])]
    (returned,) = next(ins.args for block in root.blocks.values() for ins in block.instrs
                       if ins.op == "Ret")
    llvm = emit_ssa_function_to_llvm(module, symbol)
    assert llvm.complete, llvm.shortfalls
    compiled = compile_artifact(llvm, directory=tmp_path)
    namespace = {"__name__": "record_field_default_reference"}
    exec(compile(source, "<record-field-default-reference>", "exec", dont_inherit=True), namespace)
    values = [1.25, -0.5, 8.0, 2.0, 400.0][:len(keys) + 1]
    for present, demand in ((False, 12.5), (True, -7.25)):
        if computed:
            geometry = namespace["Geometry"](4928.0, 8)
            sim = namespace["Sim"](demand, geometry)
        elif guarded:
            sim = namespace["Sim"](demand, namespace["Settings"](0.0 if present else None))
        else:
            sim = namespace["Sim"](demand) if constructed else namespace["Sim"]()
        sim.demand = demand
        feeds = {
            sequence.column_value_ids[0]: np.array(values, dtype=np.float64),
            sequence.length_address_id: np.array([len(values)], dtype=np.int64),
            sequence.capacity_value_id: np.array([len(values)], dtype=np.int64),
            sequence.status_address_id: np.zeros(1, dtype=np.int32),
            field_parts["demand", False]: np.array([demand], dtype=np.float64),
        }
        if mixed:
            sim.held, sim.target = present, 15.0 if present else None
            feeds.update({
                field_parts["held", False]: np.array([sim.held], dtype=np.bool_),
                field_parts["target", False]: np.array([15.0], dtype=np.float64),
                field_parts["target", True]: np.array([present], dtype=np.bool_),
            })
        else:
            if not constructed:
                sim.spare = -4.0
            feeds[field_parts["spare", False]] = np.array([sim.spare], dtype=np.float64)
        native = prepare_artifact_execution(compiled, feeds).run()
        assert native.buffers[returned.id].item() == namespace["root"](sim, values)


@pytest.mark.parametrize("builder_kind", [
    "display", "literal-default-row", "slice-filter", "conditional-slice-filter", "append-slice-filter", "slice-filter-append",
    "compound-slice-filter", "branch-built-slice-filter",
    "append", "captured-append",
    "returned-closure", "separate-factory-activations",
    "forwarded-closure", "forwarded-closure-unused-argument", "forwarded-closure-capture", "keyword-spread",
    "conditional-decoy", "formatted-decoy", "factory-slice-filter",
    "other-key-store", "other-list-append", "borrowed-map-observation", "borrowed-map-used-result",
    "borrowed-map-iteration", "borrowed-map-optional-row-observation", "borrowed-map-copied-scalar-sequence",
    "borrowed-list-intervening-store",
])
def test_native_computed_fields_from_returned_keyed_row(tmp_path, monkeypatch, builder_kind):
    import sys
    from types import ModuleType

    decoy = '{"id": "decoy", "radius": False, "mass": 1, "inertia": "other"}'
    selected = (
        '{"id": "selected", "radius": scale / 3.0, "mass": scale * 2.0, '
        '"inertia": scale + 8.0}'
    )
    if builder_kind == "borrowed-list-intervening-store":
        builder = f'''\
def note_row(row, note: int):
    row["note"] = note

def update_rows(rows, note: int):
    for row in rows:
        note_row(row, note)

def build(scale: float):
    rows = [{decoy}, {selected}]
    update_rows(rows, 11)
    rows[:] = [row for row in rows if row["id"] != "decoy"]
    return {{"rows": rows}}
'''
    elif builder_kind == "captured-append":
        builder = """\
def build(scale: float):
    rows = []

    def add(key: str, **properties):
        rows.append({"id": key, **properties})

    add("decoy", radius=False, mass=1, inertia="other")
    add("selected", radius=scale / 3.0, mass=scale * 2.0, inertia=scale + 8.0)
    return {"rows": rows}
"""
    elif builder_kind in {
        "returned-closure", "separate-factory-activations", "forwarded-closure", "forwarded-closure-unused-argument",
        "forwarded-closure-capture",
        "keyword-spread", "conditional-decoy", "formatted-decoy", "factory-slice-filter",
    }:
        second_activation = """\
    other_rows, other_edges, add_other, connect_other = new_builder()
    add_other("selected", radius=False, mass=13, inertia="decoy from another activation")
""" if builder_kind == "separate-factory-activations" else ""
        selected_call = 'add("selected", radius=scale / 3.0, mass=scale * 2.0, inertia=scale + 8.0)'
        forwarding_helpers = ""
        if builder_kind in {"forwarded-closure", "forwarded-closure-unused-argument"}:
            forwarding_helpers = """\
def seed(writer, scale: float, inertia_offset: float = 8.0):
    writer("selected", radius=scale / 3.0, mass=scale * 2.0, inertia=scale + inertia_offset)

def forward(writer, scale: float):
    seed(writer, scale)

"""
            selected_call = "forward(add, scale)"
            if builder_kind == "forwarded-closure-unused-argument":
                forwarding_helpers = forwarding_helpers.replace("def seed(writer,", "def seed(context, writer,")
                forwarding_helpers = forwarding_helpers.replace("    seed(writer, scale)", "    seed(scale, writer, scale)")
        elif builder_kind == "forwarded-closure-capture":
            forwarding_helpers = """\
def forward(writer, scale: float):
    def seed(identity: str):
        writer(identity, radius=scale / 3.0, mass=scale * 2.0, inertia=scale + 8.0)
    seed("selected")

"""
            selected_call = "forward(add, scale)"
        elif builder_kind == "keyword-spread":
            forwarding_helpers = """\
def forward(writer, **properties):
    writer("selected", **properties)

"""
            selected_call = (
                'properties = {"radius": scale / 3.0, "mass": scale * 2.0}\n'
                '    forward(add, **properties, inertia=scale + 8.0)'
            )
        elif builder_kind in {"conditional-decoy", "formatted-decoy"}:
            forwarding_helpers = """\
def forward(writer, scale: float):
    if scale > 0.0:
        settings = {str(scale): 13.0}
        writer("conditional", **settings)
    writer("selected", radius=scale / 3.0, mass=scale * 2.0, inertia=scale + 8.0)

"""
            if builder_kind == "formatted-decoy":
                forwarding_helpers = forwarding_helpers.replace('"conditional"', 'f"conditional.{scale}"')
            selected_call = "forward(add, scale)"
        filtered = ""
        connect_result = ""
        if builder_kind == "factory-slice-filter":
            filtered = '    if scale > 0.0:\n        rows[:] = [row for row in rows if row["id"] != "decoy"]\n'
            connect_result = " -> list[dict] | None"
        builder = f"""\
def new_builder():
    rows = []
    edges = []

    def add(id: str, **properties):
        rows.append({{"id": id, **properties}})

    def connect(key: str){connect_result}:
        edges.append({{"id": key}})

    return rows, edges, add, connect

{forwarding_helpers}def build(scale: float):
    rows, edges, add, connect = new_builder()
{second_activation}    add("decoy", radius=False, mass=1, inertia="other")
    {selected_call}
    connect("decoy")
{filtered}    return {{"rows": rows, "edges": edges}}
"""
    elif builder_kind in {"slice-filter", "conditional-slice-filter", "append-slice-filter", "slice-filter-append",
                         "compound-slice-filter", "branch-built-slice-filter"}:
        filtered = 'rows[:] = [row for row in rows if row["id"] not in {"decoy"}]'
        if builder_kind == "compound-slice-filter":
            filtered = 'rows[:] = [row for row in rows if "dec" not in row["id"] and row.get("id") not in {"other"}]'
        if builder_kind == "branch-built-slice-filter":
            filtered = (
                'names = ("decoy",)\n'
                '    if scale > 0.0:\n'
                '        names = names + ("removed",)\n'
                '    exclusions = set(names)\n'
                '    rows[:] = [row for row in rows if row["id"] not in exclusions]'
            )
        elif builder_kind != "slice-filter":
            filtered = f"if scale > 0.0:\n        {filtered}"
        earlier, later = f"rows = [{decoy}, {selected}]", ""
        if builder_kind == "append-slice-filter":
            earlier = f"rows = [{decoy}]\n    rows.append({selected})"
        if builder_kind == "slice-filter-append":
            earlier = f"rows = [{decoy}]"
            later = f"    rows.append({selected})\n"
        builder = f"""\
def build(scale: float):
    {earlier}
    {filtered}
{later}    return {{"rows": rows}}
"""
    elif builder_kind == "append":
        builder = f"""\
def build(scale: float):
    rows = []
    rows.append({decoy})
    rows.append({selected})
    return {{"rows": rows}}
"""
    elif builder_kind in {"other-key-store", "other-list-append", "borrowed-map-observation",
                         "borrowed-map-used-result", "borrowed-map-iteration",
                         "borrowed-map-optional-row-observation", "borrowed-map-copied-scalar-sequence"}:
        effects = {
            "other-key-store": 'graph["edges"] = ["routed"]',
            "other-list-append": 'graph.get("edges", ()).append("routed")',
            "borrowed-map-observation": "observe(graph)",
            "borrowed-map-used-result": 'graph["edge_count"] = observe(4, mapping=graph)',
            "borrowed-map-iteration": 'graph["edge_count"] = observe(4, mapping=graph)',
            "borrowed-map-optional-row-observation": (
                'graph["edge_count"] = observe({"selected"}, mapping=graph)'
            ),
            "borrowed-map-copied-scalar-sequence": (
                'graph["edge_count"] = observe(list((offset, offset + 2.0)), mapping=graph)'
            ),
        }
        helper = {
            "borrowed-map-observation": 'def observe(mapping: dict):\n    return len(mapping["rows"])\n\n',
            "borrowed-map-used-result": (
                'def observe(offset: int, *, mapping: dict):\n'
                '    return offset + len(mapping["rows"])\n\n'
            ),
            "borrowed-map-iteration": (
                'def observe(offset: int, *, mapping: dict):\n'
                '    return offset + sum(1 for row in mapping["rows"] if row["id"] == "selected")\n\n'
            ),
            "borrowed-map-optional-row-observation": (
                'def observe(keys: set[str], *, mapping: dict):\n'
                '    return sum(1 for row in mapping.get("rows", ()) '
                'if row.get("active", True) and row.get("id", "") in keys)\n\n'
            ),
            "borrowed-map-copied-scalar-sequence": (
                'def observe(coordinates: list[float], *, mapping: dict):\n'
                '    return len(coordinates) + len(mapping["rows"])\n\n'
            ),
        }.get(builder_kind, "")
        if builder_kind == "borrowed-map-optional-row-observation":
            builder = helper + f"""\
def annotate(graph: dict):
    {effects[builder_kind]}
    return graph

def build(scale: float):
    rows = []

    def add(key: str, **properties):
        rows.append({{"id": key, **properties}})

    add("decoy", radius=False, mass=1, inertia="other")
    add("selected", radius=scale / 3.0, mass=scale * 2.0, inertia=scale + 8.0, active=True)
    return annotate({{"rows": rows, "edges": []}})
"""
        else:
            annotate_parameters = ", offset: float" if builder_kind == "borrowed-map-copied-scalar-sequence" else ""
            annotate_actuals = ", scale" if annotate_parameters else ""
            builder = helper + f"""\
def annotate(graph: dict{annotate_parameters}):
    {effects[builder_kind]}
    return graph

def build(scale: float):
    return annotate({{"rows": [{decoy}, {selected}], "edges": []}}{annotate_actuals})
"""
    else:
        builder = f"""\
def build(scale: float):
    return {{"rows": [{decoy}, {selected}]}}
"""
    directives = "from __future__ import annotations\n" if builder_kind == "factory-slice-filter" else ""
    source = directives + "from dataclasses import dataclass\n\n" + builder + """
FIELD_NAMES = ("radius", "mass", "inertia")

@dataclass
class Model:
    scale: float

    def __post_init__(self):
        self.configure()

    def configure(self):
        graph = build(self.scale)
        row = next(row for row in graph["rows"] if row["id"] == "selected")
        self.radius = row["radius"]
        self.mass = row["mass"]
        self.inertia = row["inertia"]

def _put(current, delta: float) -> float:
    if isinstance(current, float):
        return current * 4.0 + delta
    return -100000.0

def root(model: Model, values: list[float]) -> float:
    updated = [_put(getattr(model, name, 0.0), delta)
               for name, delta in zip(FIELD_NAMES, values)]
    return updated[0] + 2.0 * updated[1] + 4.0 * updated[2]
"""
    if builder_kind == "literal-default-row":
        source = source.replace(
            'next(row for row in graph["rows"] if row["id"] == "selected")',
            'next((row for row in graph["rows"] if row["id"] == "selected"), None)',
        )
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="native_keyed_builder_result_fields", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )
    root = module.functions[symbol]
    slots = {
        argument.accounting["program_abi_field"]: argument.id
        for argument in root.args
        if (argument.accounting or {}).get("program_abi_parameter") == "model"
    }
    parameters = dict(root.metadata["parameter_names"])
    sequence = module.sequence_tables[symbol].sequences[int(parameters["values"])]
    (returned,) = next(ins.args for block in root.blocks.values() for ins in block.instrs if ins.op == "Ret")
    llvm = emit_ssa_function_to_llvm(module, symbol)
    assert llvm.complete, llvm.shortfalls
    native = compile_artifact(llvm, directory=tmp_path)
    reference = ModuleType("keyed_builder_result_reference")
    monkeypatch.setitem(sys.modules, reference.__name__, reference)
    namespace = reference.__dict__
    exec(compile(source, "<keyed-builder-result-reference>", "exec", dont_inherit=True), namespace)

    for scale, values in ((6.0, [1.0, -2.0, 3.5]), (-12.0, [0.125, 3.0, -10.0])):
        model = namespace["Model"](scale)
        feeds = {
            sequence.column_value_ids[0]: np.array(values, dtype=np.float64),
            sequence.length_address_id: np.array([len(values)], dtype=np.int64),
            sequence.capacity_value_id: np.array([len(values)], dtype=np.int64),
            sequence.status_address_id: np.zeros(1, dtype=np.int32),
            **{slots[name]: np.array([getattr(model, name)], dtype=np.float64)
               for name in namespace["FIELD_NAMES"]},
        }
        result = prepare_artifact_execution(native, feeds).run().buffers[returned.id].item()
        assert result == namespace["root"](model, values)


@pytest.mark.parametrize("shared", [False, True])
def test_returned_mapping_proof_requires_disjoint_other_arguments(shared):
    import ast

    from src.common.tensors.topological_reducer import node_identity_cell

    other = "graph" if shared else "{}"
    source = f'''\
def annotate(graph: dict, other: dict):
    other["rows"] = [{{"id": "selected", "reading": 41}}]
    return graph

def root(reading: float):
    graph = {{"rows": [{{"id": "selected", "reading": reading}}]}}
    updated = annotate(graph, {other})
    row = next((row for row in updated["rows"] if row["id"] == "selected"), None)
    return row["reading"]
'''
    graphs = []
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    lower_ast_source_to_ssa(
        source, "root", name="return_argument_alias", extraction_contract=contract,
        resolved_process_graph_sink=graphs.append, stop_after_compilation_unit_plan=True,
        progress=lambda _: None, progress_bars=False,
    )
    (program,) = graphs
    book = program.G.graph["compilation_unit_identity_book"]
    root = next(entry.graph for entry in program.function_table if entry.name == "root")
    read, = (node for node, data in root.G.nodes(data=True)
             if isinstance(data.get("expr_obj"), ast.Subscript)
             and ast.unparse(data["expr_obj"]) == "row['reading']")
    subject = node_identity_cell(root, read, book=book)
    origin = book.latest_ref(SOURCE_AGGREGATE_VALUE_ORIGIN, subject.row)
    if shared:
        assert origin is None
    else:
        (formal,) = [int(node) for node, data in root.G.nodes(data=True)
                     if (data.get("attributes") or {}).get("binding_name") == "reading"
                     and (data.get("attributes") or {}).get("binding_kind") == "parameter"]
        assert book.page(origin.page).cell(origin.row, origin.column) == node_identity_cell(root, formal, book=book)


@pytest.mark.parametrize(("written_key", "selected_write", "coordinate_read"), [
    (None, False, False), ("note", False, False), ("note", True, True),
    ("reading", True, False), ("id", False, False),
])
def test_row_origin_across_intermediate_filter_uses(written_key, selected_write, coordinate_read):
    import ast

    from src.common.tensors.topological_reducer import _operand_position_scope, node_identity_cell
    from src.compiler.concordance_declarations import PROCESS_GRAPH_OPERANDS

    writing = ""
    if selected_write:
        writing = f"\n            observation[{written_key!r}] = 41"
    elif written_key is not None:
        writing = f"\n        for row in rows:\n            row[{written_key!r}] = 41"
    observed = "observation['coords'][0]" if coordinate_read else "observation['reading']"
    source = f'''\
def build(reading: float, filter_enabled: bool):
    rows = [{{"id": "selected", "reading": reading, "mass": reading * 2.0, "inertia": reading + 8.0,
             "coords": list((reading, reading + 2.0))}},
            {{"id": "removed", "reading": -1.0, "mass": -16.0, "inertia": -32.0,
              "coords": list((0.0, 1.0))}}]
    if filter_enabled:
        rows[:] = [row for row in rows if row["id"] != "removed"]
        observation = next((row for row in rows if row["id"] == "selected"), None)
        if observation is not None:
            observed = {observed}{writing}
    return {{"rows": rows}}

def root(reading: float, filter_enabled: bool):
    graph = build(reading, filter_enabled)
    row = next((row for row in graph["rows"] if row["id"] == "selected"), None)
    return row["reading"], row["mass"], row["inertia"]
'''
    graphs = []
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    lower_ast_source_to_ssa(
        source, "root", name="intermediate_filter_uses", extraction_contract=contract,
        resolved_process_graph_sink=graphs.append, stop_after_compilation_unit_plan=True,
        progress=lambda _: None, progress_bars=False,
    )
    (program,) = graphs
    book = program.G.graph["compilation_unit_identity_book"]
    root = next(entry.graph for entry in program.function_table if entry.name == "root")
    build = next(entry.graph for entry in program.function_table if entry.name == "build")
    authored_row, = (node for node, data in build.G.nodes(data=True)
                     if isinstance(data.get("expr_obj"), ast.Dict)
                     and any(isinstance(value, ast.Constant) and value.value == "selected"
                             for value in data["expr_obj"].values))
    operands = book.page(PROCESS_GRAPH_OPERANDS).latest((_operand_position_scope(build), authored_row))
    payloads = dict(zip(("id", "reading", "mass", "inertia", "coords"),
                        (node for node, role in operands if role == "values"), strict=True))
    for field in ("reading", "mass", "inertia"):
        read, = (node for node, data in root.G.nodes(data=True)
                 if isinstance(data.get("expr_obj"), ast.Subscript)
                 and ast.unparse(data["expr_obj"]) == f"row[{field!r}]")
        origin = book.latest_ref(SOURCE_AGGREGATE_VALUE_ORIGIN, node_identity_cell(root, read, book=book).row)
        if written_key in {"id", field}:
            assert origin is None
        else:
            assert origin is not None
            assert book.page(origin.page).cell(origin.row, origin.column) == payloads[field]


@pytest.mark.parametrize(("key", "alias", "removed", "guarded", "expected"), [
    ("note", False, None, False, ("reading", "mass", "inertia")),
    ("reading", False, None, False, ("mass", "inertia")),
    ("id", False, None, False, ()),
    ("reading", True, None, False, ()),
    ("note", False, "decoy", False, ("reading", "mass", "inertia")),
    ("note", False, "decoy", True, ("reading", "mass", "inertia")),
    ("note", False, "selected", False, ()),
    ("id", False, "decoy", False, ()),
])
def test_borrowed_list_effect_preserves_only_unmodified_fields(key, alias, removed, guarded, expected):
    import ast

    from src.common.tensors.topological_reducer import _operand_position_scope, node_identity_cell
    from src.compiler.concordance_declarations import PROCESS_GRAPH_OPERANDS

    other_formal = ", alternate" if alias else ""
    other_argument = ", rows" if alias else ""
    collection = "alternate" if alias else "rows"
    guard = "    if len(rows) == 0:\n        return\n" if alias else ""
    filtered = "" if removed is None else f'    rows[:] = [row for row in rows if row["id"] != {removed!r}]\n'
    if guarded:
        filtered = f"    if note > 0:\n    {filtered}    return len(rows)\n"
    source = f'''\
def write(row, note: int):
    row[{key!r}] = note

def update(rows, note: int{other_formal}):
{guard}    for item in {collection}:
        write(item, note)
{filtered}

def build(reading: float):
    rows = [{{"id": "selected", "reading": reading, "mass": reading * 2.0, "inertia": reading + 8.0}}]
    update(rows, 11{other_argument})
    return {{"rows": rows}}

def root(reading: float):
    graph = build(reading)
    row = next(item for item in graph["rows"] if item["id"] == "selected")
    return row["reading"], row["mass"], row["inertia"]
'''
    graphs = []
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    lower_ast_source_to_ssa(
        source, "root", name="borrowed_list_row_effect", extraction_contract=contract,
        resolved_process_graph_sink=graphs.append, stop_after_compilation_unit_plan=True,
        progress=lambda _: None, progress_bars=False,
    )
    program, = graphs
    book = program.G.graph["compilation_unit_identity_book"]
    root = next(entry.graph for entry in program.function_table if entry.name == "root")
    build = next(entry.graph for entry in program.function_table if entry.name == "build")
    display, = (node for node, data in build.G.nodes(data=True)
                if isinstance((expression := data.get("expr_obj")), ast.Dict) and len(expression.keys) == 4)
    operands = book.page(PROCESS_GRAPH_OPERANDS).latest((_operand_position_scope(build), display))
    payload = dict(zip(("id", "reading", "mass", "inertia"),
                       (value for value, role in operands if role == "values"), strict=True))
    origins = {}
    for field in ("reading", "mass", "inertia"):
        read, = (node for node, data in root.G.nodes(data=True)
                 if isinstance((expression := data.get("expr_obj")), ast.Subscript)
                 and ast.unparse(expression) == f"row[{field!r}]")
        result = node_identity_cell(root, read, book=book)
        origin = book.latest_ref(SOURCE_AGGREGATE_VALUE_ORIGIN, result.row)
        if origin is not None:
            origins[field] = book.page(origin.page).cell(origin.row, origin.column)
    assert origins == {field: payload[field] for field in expected}


@pytest.mark.parametrize("qualified", [False, True], ids=["local", "module_qualified"])
def test_nested_callback_across_source_calls(qualified, tmp_path, monkeypatch):
    import ast

    from src.common.tensors.topological_reducer import _operand_position_scope, node_identity_cell
    from src.compiler.concordance_declarations import CALLABLE_IDENTITY, FUNCTION_ADDRESS, PROCESS_GRAPH_OPERANDS
    from src.compiler.extraction_contract import ExtractionContract
    from src.transmogrifier.function_table import function_address_identity

    source = '''\
def allocate():
    rows = []
    def write(key, **fields):
        rows.append({"key": key, **fields})
    return rows, write

def dress(scale: float, write):
    def make_one(key: str):
        write(key, length=scale / 2.0, radius=scale * 2.0, mass=scale + 8.0)
    make_one("selected")

def build(scale: float):
    rows, write = allocate()
    dress(scale, write)
    return {"rows": rows}

def root(scale: float):
    result = build(scale)
    row = next(item for item in result["rows"] if item["key"] == "selected")
    return row["length"], row["radius"], row["mass"]
'''
    graphs = []
    contract = ExtractionContract(Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml")
    if qualified:
        leading, _, suffix = source.partition("def dress(")
        helper, _, consumers = suffix.partition("def build(")
        module = tmp_path / "nested_effect_writer_source.py"
        module.write_text(f"def dress({helper}", encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        contract = contract.with_sources(((module.stem, module),))
        source = f"import {module.stem}\n\n{leading}def build({consumers}"
        source = source.replace("    dress(scale, write)", f"    {module.stem}.dress(scale, write)")
    lower_ast_source_to_ssa(
        source, "root", name="nested_effect_callback_rows", extraction_contract=contract,
        resolved_process_graph_sink=graphs.append, stop_after_compilation_unit_plan=True,
        progress=lambda _: None, progress_bars=False,
    )
    program, = graphs
    book = program.G.graph["compilation_unit_identity_book"]
    root = next(entry.graph for entry in program.function_table if entry.name == "root")
    if qualified:
        from src.common.tensors.topological_reducer import _source_numeric_scope

        build = next(entry.graph for entry in program.function_table if entry.name == "build")
        target = next(entry for entry in program.function_table if entry.name == "dress")
        call, = (node for node, data in build.G.nodes(data=True)
                 if isinstance((expression := data.get("expr_obj")), ast.Call)
                 and ast.unparse(expression.func) == f"{module.stem}.dress")
        cell = book.latest_ref(CALLABLE_IDENTITY, (_source_numeric_scope(build), call))
        assert cell is not None
        assert book.page(cell.page).cell(cell.row, cell.column) == int(target.reference.address)
        declaration = book.latest_ref(FUNCTION_ADDRESS, (function_address_identity(target),))
        assert declaration in {source for source, _ in book.edges_into(cell)}
        return
    writer = next(entry.graph for entry in program.function_table if entry.name == "make_one")
    write, = (node for node, data in writer.G.nodes(data=True)
              if isinstance((expression := data.get("expr_obj")), ast.Call)
              and isinstance(expression.func, ast.Name) and expression.func.id == "write")
    named = {role: value for value, role in book.page(PROCESS_GRAPH_OPERANDS).latest(
        (_operand_position_scope(writer), write),
    )}
    for field in ("length", "radius", "mass"):
        read, = (node for node, data in root.G.nodes(data=True)
                 if isinstance((expression := data.get("expr_obj")), ast.Subscript)
                 and ast.unparse(expression) == f"row[{field!r}]")
        origin = book.latest_ref(SOURCE_AGGREGATE_VALUE_ORIGIN, node_identity_cell(root, read, book=book).row)
        assert origin is not None
        assert book.page(origin.page).cell(origin.row, origin.column) == named[f"kw:{field}"]
