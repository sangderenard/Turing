from pathlib import Path

import numpy as np
import pytest
import yaml

from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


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
    "constructor-imported-helper-field",
])
def test_native_computed_record_getattr_with_default(tmp_path, monkeypatch, case):
    mixed = case == "field-types"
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
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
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
        progress=lambda _: None, progress_bars=False,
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
