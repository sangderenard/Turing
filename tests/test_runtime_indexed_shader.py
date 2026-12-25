"""Runtime gather/scatter regions use their actual port extents on GPU."""
import json
import shutil
import subprocess

import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable
from src.compiler.shader_deployment import publish_spirv_product, spirv_deployment
from src.compiler.ssa_glsl_compute_backend import emit_ssa_scalar_to_glsl_compute
from src.compiler.ssa_spirv_backend import emit_deployable_compute_shader


@pytest.mark.parametrize("operation", ("gather", "scatter"))
def test_runtime_indexed_regions_publish_both_shader_targets(tmp_path, operation):
    if operation == "gather":
        source = "def root(position, self_rows):\n    return position[self_rows]\n"
        spans = (("position", "float64", 2), ("self_rows", "int64", 2))
    else:
        source = ("def root(force, edge_source, edge_force):\n"
                  "    return AbstractTensor.scatter(force, edge_source, -edge_force, dim=1)\n")
        spans = (("force", "float64", 2), ("edge_source", "int64", 1), ("edge_force", "float64", 2))
    contract = ExtractionContract("extraction_contracts/program_extraction.yaml").with_program_abi({
        "values": [{"function": "root", "parameter": name, "storage": "span", "dtype": dtype,
                    "rank": rank, "python_type": "src.common.tensors.abstraction.AbstractTensor"}
                   for name, dtype, rank in spans], "records": {}, "bindings": [],
    })
    module, _outputs, _exports = lower_ast_source_to_ssa(source, "root", name=f"runtime_shader_{operation}",
        extraction_contract=contract, python_bindings={"AbstractTensor": AbstractTensor},
        progress=lambda _: None, progress_bars=False)
    assert not CorrelationTable.build(module).findings(module)
    products = []
    for function in module.functions.values():
        if not function.metadata.get("source_region_integral"):
            continue
        outputs = tuple(arg for block in function.blocks.values() for instruction in block.instrs
                        if instruction.op == "Ret" for arg in instruction.args)
        shader = emit_deployable_compute_shader(function, outputs=outputs, module=module)
        assert shader.complete, shader.shortfalls
        if shader.indexed_plan is not None:
            products.append((function, shader))
    (function, shader), = products
    plan = shader.indexed_plan
    record = spirv_deployment(shader).to_mapping()
    output_view = record["resources"][-1]["realizes"][0]
    if operation == "gather":
        assert output_view["rank"] == 3 and output_view["extents_from"] == [
            {"slot": plan.selector_slot, "axis": 0}, {"slot": plan.selector_slot, "axis": 1},
            {"slot": plan.source_slot, "axis": 1},
        ]
        assert "OpAtomicOr" in shader.source
    else:
        assert plan.axis == 1
        assert output_view["extents_from"] == [{"slot": plan.source_slot, "axis": 0}, {"slot": plan.source_slot, "axis": 1}]
        updates = record["resources"][plan.updates_slot]["realizes"][0]
        assert updates["extents_from"] == [{"slot": plan.source_slot, "axis": 0}, {"slot": plan.selector_slot, "axis": 0}]
        assert "OpLoopMerge" in shader.source and "OpFAdd" in shader.source
    assert all(resource["realizes"][0]["shape"] is None or resource["realizes"][0]["rank"] == 0
               for resource in record["resources"])
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        product = publish_spirv_product(tmp_path / "product", shader)
        receipt = json.loads(product.manifest_path.read_text(encoding="utf-8"))
        assert receipt["complete"], receipt["shortfalls"]
    glsl = emit_ssa_scalar_to_glsl_compute(function)
    assert "control.source_extent" in glsl and "control.inner_extent" in glsl
    if shutil.which("glslangValidator"):
        text = tmp_path / "runtime_indexed.comp"
        text.write_text(glsl, encoding="utf-8")
        subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.1", "-S", "comp", str(text),
                        "-o", str(tmp_path / "runtime_indexed.spv")], check=True)
