"""Prepare the FluxSpring row request and check products from its retained SSA.

``prepare`` writes the runtime column and extraction contracts. The existing
Nodus row compiler performs the full lowering when the owner launches it.
``cpu`` checks the compiled product and ``gpu`` tests the existing shader
emitters against the exact same retained module. ``gpu-slice`` only lowers
the small gather/scatter source expressions for emission diagnostics.
"""
from pathlib import Path
import argparse
import json
import pickle
import subprocess
import sys

import numpy as np

COMPILER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPILER_ROOT))

from src.compiler.identity_concordance import CorrelationTable
from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm, prepare_artifact_execution
from src.compiler.ssa_glsl_compute_backend import emit_ssa_module_to_glsl_compute


def prepare(directory, nodus):
    import yaml

    spans = (
        ("position", "float64", 2), ("velocity", "float64", 2),
        ("psi", "float64", 1), ("rest", "float64", 1),
        ("base_rest", "float64", 1), ("edge_source", "int64", 1),
        ("edge_target", "int64", 1), ("edge_weight", "float64", 1),
        ("edge_pulse", "float64", 1), ("edge_yank", "float64", 1),
        ("node_weight", "float64", 1), ("input_mask", "float64", 1),
        ("input_phase", "float64", 1), ("neighbors", "int64", 2),
        ("self_rows", "int64", 2), ("neighbor_weight", "float64", 2),
    )
    scalars = (
        "dt", "elapsed", "spring_stiffness", "repulsion_strength", "damping",
        "target_max_velocity", "min_dt_scale", "max_dt_scale", "schedule_contraction",
        "contraction_response", "boundary_radius",
    )
    abi = [{"function": "flux_spring_step", "parameter": name, "storage": "span",
            "dtype": dtype, "rank": rank, "python_type": "src.common.tensors.abstraction.AbstractTensor"}
           for name, dtype, rank in spans]
    abi.extend({"function": "flux_spring_step", "parameter": name, "storage": "scalar",
                "dtype": "float64", "rank": 0, "python_type": "builtins.float"}
               for name in scalars)
    abi.append({"function": "flux_spring_step", "parameter": "node_count", "storage": "scalar",
                "dtype": "int64", "rank": 0, "python_type": "builtins.int"})
    source = nodus / "module_library" / "source" / "tools" / "flux_spring_step.py"
    if not source.is_file():
        raise FileNotFoundError(source)
    sheet = COMPILER_ROOT / "extraction_contracts" / "program_extraction.yaml"
    contract = yaml.safe_load(sheet.read_text(encoding="utf-8"))
    # The row compiler retains this sheet in its product. Preserve the base
    # extraction paths when it moves the contract beside the generated files.
    contract["roots"] = {key: [str((sheet.parent / path).resolve()) for path in paths]
                         for key, paths in contract["roots"].items()}
    contract["program_abi"] = {"values": abi, "records": {}, "bindings": []}
    directory.mkdir(parents=True, exist_ok=True)
    contract_path = directory / "extraction-contract.yaml"
    contract_path.write_text(yaml.safe_dump(contract, sort_keys=False), encoding="utf-8")
    columns = [{"name": name, "role": "input", "dtype": "i64" if dtype == "int64" else "f64",
                "rank": rank, "shape": None} for name, dtype, rank in spans]
    columns.extend({"name": name, "role": "input", "dtype": "f64", "shape": []} for name in scalars)
    columns.append({"name": "node_count", "role": "input", "dtype": "i64", "shape": []})
    columns.extend({"name": name, "role": "output", "dtype": "f64", "rank": rank,
                    "shape": None, "shape_from": source_name}
                   for name, rank, source_name in (("new_position", 2, "position"),
                                                   ("new_velocity", 2, "velocity"),
                                                   ("psi_next", 1, "psi"), ("rest_next", 1, "rest")))
    request = {"source_path": str(source), "row_entry": "flux_spring_step", "columns": columns,
               "backend": "llvm", "turing_root": str(COMPILER_ROOT), "output_dir": str(directory / "llvm"),
               "extraction_contract": str(contract_path), "allow_uncompiled": False}
    path = directory / "row-request.json"
    path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
    print(f'python -u "{nodus / "tools" / "turing_row_tool_compiler.py"}" --request "{path}"', flush=True)


def cpu(module, entry, directory):
    product = directory / "llvm"
    manifest = json.loads((product / "nodus-row-tool-product.json").read_text(encoding="utf-8"))
    assert manifest["loadable"], manifest
    library, = [product / item["path"] for item in manifest["artifacts"] if item["kind"] == "native-library"]
    artifact = emit_ssa_function_to_llvm(module, entry, entry_name=manifest["product_name"])
    assert artifact.complete, artifact.shortfalls
    artifact.library_path = library
    buffers = manifest["buffer_abi"]["buffers"]
    names = {item["column"]: item["ssa_value_id"] for item in buffers if item["column"] is not None}
    for node_count, neighbor_count, edge_count in ((3, 2, 4), (4, 3, 5)):
        position = np.arange(node_count * 3, dtype=np.float64).reshape(node_count, 3) / 20.0
        velocity = np.full_like(position, 0.125)
        psi = np.full(node_count, 0.5)
        rest = np.full(edge_count, 0.25)
        edge_source = np.arange(edge_count, dtype=np.int64) % node_count
        edge_target = (edge_source + 1) % node_count
        self_rows = np.broadcast_to(np.arange(node_count, dtype=np.int64)[:, None], (node_count, neighbor_count)).copy()
        neighbors = (self_rows + np.arange(1, neighbor_count + 1, dtype=np.int64)[None, :]) % node_count
        dt = 0.125
        data = {"position": position,"velocity": velocity,"psi": psi,"rest": rest,
                "base_rest": rest.copy(),"edge_source": edge_source,"edge_target": edge_target,
                "edge_weight": np.ones(edge_count),"edge_pulse": np.zeros(edge_count),
                "edge_yank": np.zeros(edge_count),"node_weight": np.ones(node_count),
                "input_mask": np.zeros(node_count),"input_phase": np.zeros(node_count),
                "neighbors": neighbors,"self_rows": self_rows,"neighbor_weight": np.ones_like(neighbors, dtype=np.float64),
                "dt": dt,"elapsed": 0.0,"spring_stiffness": 0.0,"repulsion_strength": 0.0,
                "damping": 0.0,"target_max_velocity": 1.0,"min_dt_scale": 1.0,"max_dt_scale": 1.0,
                "schedule_contraction": 0.0,"contraction_response": 0.0,"boundary_radius": 100.0,
                "node_count": node_count}
        expected = {"new_position": position + velocity * dt,"new_velocity": velocity,
                    "psi_next": psi * (1.0 - dt * 0.08),"rest_next": rest}
        feeds = {names[name]: np.asarray(value) for name, value in data.items()}
        shapes = {names[name]: value.shape for name, value in expected.items()}
        execution = prepare_artifact_execution(artifact, feeds, shapes=shapes).run()
        for name, reference in expected.items():
            result = np.asarray(execution.buffers[names[name]])
            assert result.shape == reference.shape, (name, result.shape, reference.shape)
            np.testing.assert_array_equal(result, reference)
        print("LLVM spring state", node_count, edge_count, neighbor_count, "PASS", flush=True)


def gpu(module, entry, directory):
    from src.compiler.ssa_spirv_backend import emit_deployable_compute_shader
    from src.compiler.shader_deployment import publish_spirv_product

    root = module.functions[entry]
    outputs = tuple(arg for block in root.blocks.values() for instruction in block.instrs
                    if instruction.op == "Ret" for arg in instruction.args)
    spirv = emit_deployable_compute_shader(root, outputs=outputs, module=module,
                                           name="flux_spring_step")
    if spirv.complete:
        publish_spirv_product(directory / "spirv", spirv)
    else:
        print("SPIR-V refusals", spirv.shortfalls, flush=True)
    artifact = emit_ssa_module_to_glsl_compute(module, entry, entry_name="flux_spring_step")
    if not artifact.complete:
        raise RuntimeError("GLSL refusals: " + repr(artifact.shortfalls))
    target = directory / "glsl"
    artifact.write(target)
    shader, = target.glob("*.comp")
    subprocess.run(["glslangValidator","-V","--target-env","vulkan1.1","-S","comp",str(shader),"-o",
                    str(target / "flux_spring_step.spv")], check=True)
    print("GLSL spring product compiled", flush=True)


def gpu_slice(directory):
    from src.common.tensors.abstraction import AbstractTensor
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_spirv_backend import emit_deployable_compute_shader
    from src.compiler.ssa_glsl_compute_backend import emit_ssa_scalar_to_glsl_compute
    from src.compiler.shader_deployment import publish_spirv_product

    programs = (
        ("flux_gather", "def root(position, edge_source):\n    return position[edge_source]\n",
         (("position", "float64", 2), ("edge_source", "int64", 1))),
        ("flux_neighbor_gather", "def root(position, self_rows):\n    return position[self_rows]\n",
         (("position", "float64", 2), ("self_rows", "int64", 2))),
        ("flux_scatter", "def root(force, edge_source, edge_force):\n"
                         "    return AbstractTensor.scatter(force, edge_source, -edge_force, dim=0)\n",
         (("force", "float64", 2), ("edge_source", "int64", 1), ("edge_force", "float64", 2))),
    )
    for name, source, spans in programs:
        contract = ExtractionContract(COMPILER_ROOT / "extraction_contracts" / "program_extraction.yaml").with_program_abi({
            "values": [{"function": "root", "parameter": parameter, "storage": "span", "dtype": dtype,
                        "rank": rank, "python_type": "src.common.tensors.abstraction.AbstractTensor"}
                       for parameter, dtype, rank in spans],
            "records": {}, "bindings": [],
        })
        # The runtime-sized span shader tests lower through this same public
        # entry without selecting the CPU's C/LLVM tensor repository kernels.
        try:
            module, _outputs, exports = lower_ast_source_to_ssa(source, "root", name=name,
                extraction_contract=contract, python_bindings={"AbstractTensor": AbstractTensor},
                progress=lambda _: None, progress_bars=False)
        except Exception as exc:
            print(name, "SSA refusal", type(exc).__name__, str(exc), flush=True)
            continue
        assert CorrelationTable.build(module).findings(module) == []
        for function in module.functions.values():
            if not function.metadata.get("source_region_integral"):
                continue
            outputs = [arg for block in function.blocks.values() for instruction in block.instrs
                       if instruction.op == "Ret" for arg in instruction.args]
            shader = emit_deployable_compute_shader(function, outputs=outputs, module=module)
            print(function.name, "SPIR-V complete", shader.complete, shader.shortfalls, flush=True)
            if shader.complete and shader.indexed_plan is not None:
                target = directory / "gpu-slices" / name
                target.mkdir(parents=True, exist_ok=True)
                product = publish_spirv_product(target, shader)
                receipt = json.loads(product.manifest_path.read_text(encoding="utf-8"))
                assert receipt["complete"], receipt["shortfalls"]
                print("SPIR-V product", product.module_path, flush=True)
                glsl = target / f"{name}.comp"
                glsl.write_text(emit_ssa_scalar_to_glsl_compute(function), encoding="utf-8")
                subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.1", "-S", "comp", str(glsl),
                                "-o", str(target / f"{name}.direct-glsl.spv")], check=True)
        artifact = emit_ssa_module_to_glsl_compute(module, exports[0])
        print(name, "GLSL complete", artifact.complete, artifact.shortfalls, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("target", choices=("prepare", "cpu", "gpu", "gpu-slice"))
    parser.add_argument("--directory", type=Path,
                        default=COMPILER_ROOT.parent / "nodus" / "artifacts" / "flux-spring-runtime-20261220")
    parser.add_argument("--nodus-root", type=Path, default=COMPILER_ROOT.parent / "nodus")
    arguments = parser.parse_args()
    directory = arguments.directory.resolve()
    if arguments.target == "prepare":
        prepare(directory, arguments.nodus_root.resolve())
    elif arguments.target == "gpu-slice":
        gpu_slice(directory)
    else:
        with (directory / "llvm" / "repository-ssa.pkl").open("rb") as stream:
            module, outputs, exports = pickle.load(stream)
        assert CorrelationTable.build(module).findings(module) == []
        {"cpu": cpu, "gpu": gpu}[arguments.target](module, exports[0], directory)
