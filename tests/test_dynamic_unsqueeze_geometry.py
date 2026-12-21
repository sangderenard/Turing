"""Runtime unsqueeze keeps one exact view geometry across region calls."""

from pathlib import Path
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler.concordance_declarations import (
    TENSOR_ELEMENTWISE_EXTENT_BINDING,
    TENSOR_METADATA_CALL_BINDING,
    TENSOR_RUNTIME_VIEW_GEOMETRY,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable, identity_book
from src.compiler.precompile_to_ssa import SSALoweringIncompleteError
from src.compiler.ssa_record_return_state import function_scope_of, posted_ssa_value_fact


def _lower(source, *, rank=1, shape=None):
    bits = {
        "function": "root", "parameter": "bits", "storage": "span",
        "dtype": "int64", "rank": rank,
        "python_type": "src.common.tensors.abstraction.AbstractTensor",
    }
    if shape is not None:
        bits["shape"] = shape
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1]
        / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [bits],
        "records": {}, "bindings": [],
    })
    return lower_ast_source_to_ssa(
        source, "root", name="unsqueeze_geometry_probe",
        extraction_contract=contract,
        python_bindings={"AbstractTensor": AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )


def test_dynamic_unsqueeze_crosses_call_as_rank_two_view_before_binary():
    module, _outputs, exports = _lower("""def root(bits: AbstractTensor) -> AbstractTensor:
    column = bits.unsqueeze(1)
    return column + 1
""")
    assert not CorrelationTable.build(module).findings(module)
    root = module.functions[exports[0]]
    calls = [instruction for block in root.blocks.values()
             for instruction in block.instrs if instruction.op == "Call"
             and "__planned_region_" in str(instruction.attributes.get("callee"))]
    producer, consumer = calls[:2]
    view_id = int(producer.attributes["output_ids"][0])
    physical_id = int(producer.attributes["callee_output_ids"][0])
    assert view_id != physical_id
    view_region = module.functions[producer.attributes["callee"]]
    view = module.tensor_tables[view_region.name].by_id(view_id)
    assert view.metadata_state == "dynamic"
    assert (view.alias_of, view.data_value_id) == (physical_id, physical_id)
    book = identity_book(module)
    assert book.latest_ref(
        TENSOR_RUNTIME_VIEW_GEOMETRY,
        (function_scope_of(view_region), view_region.name, view_id),
    )

    binary_region = module.functions[consumer.attributes["callee"]]
    source = module.tensor_tables[binary_region.name].by_id(view_id)
    assert source.metadata_state == "dynamic"
    assert (
        source.shape_value_id, source.rank_value_id,
        source.element_count_value_id,
    ) == tuple(int(arg.id) for arg in binary_region.args[1:4])
    assert tuple(int(arg.id) for arg in consumer.args[1:4]) == tuple(
        int(arg.id) for arg in binary_region.args[1:4]
    )
    assert any(row[4] == binary_region.name for row in book.page(
        TENSOR_METADATA_CALL_BINDING
    ).rows())
    result_id = int(consumer.attributes["output_ids"][0])
    result = module.tensor_tables[binary_region.name].by_id(result_id)
    assert result.metadata_state == "dynamic"
    assert (
        result.shape_value_id, result.rank_value_id,
        result.element_count_value_id,
    ) == (
        source.shape_value_id, source.rank_value_id,
        source.element_count_value_id,
    )
    assert book.latest_ref(
        TENSOR_ELEMENTWISE_EXTENT_BINDING,
        (function_scope_of(binary_region), binary_region.name, result_id),
    )
    fact = posted_ssa_value_fact(binary_region, result_id, book=book)
    assert (fact.physical_dtype, fact.storage, fact.rank) == (
        "int64", "span", 2,
    )


def test_out_of_range_dynamic_unsqueeze_axis_refuses_before_geometry_mint():
    with pytest.raises(SSALoweringIncompleteError, match="runtime unsqueeze axis is outside the proven source rank"):
        _lower("""def root(bits: AbstractTensor):
    return bits.unsqueeze(-3)
""")


def test_computed_span_and_folded_view_keep_distinct_extent_triples(tmp_path):
    import numpy as np
    from src.compiler.ssa_c_backend import emit_ssa_module_to_c

    module, _outputs, exports = _lower("""def root(bits: AbstractTensor):
    length = bits + 1
    column = length.unsqueeze(1)
    return (column + 2).sum().item() + length.sum().item()
""")
    assert not CorrelationTable.build(module).findings(module)
    root = module.functions[exports[0]]
    artifact = emit_ssa_module_to_c(module, root.name)
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "computed_span_and_folded_view")
    input_id = int(dict(root.metadata["parameter_names"])["bits"])
    output_id, = [arg.id for block in root.blocks.values()
                  for instruction in block.instrs if instruction.op == "Ret"
                  for arg in instruction.args]
    for data in ((1, 3), (0, 4, 7), ()):
        bits = np.asarray(data, dtype=np.int64)
        result = artifact.prepare_execution({input_id: bits}).run().buffers[output_id]
        assert np.asarray(result).item() == ((bits + 3).sum() + (bits + 1).sum()).item()


def test_flux_spring_length_and_direction_keep_separate_geometry(tmp_path):
    """The length/unsqueeze/divide slice of Nodus flux_spring_step."""
    import numpy as np
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    contract = ExtractionContract("extraction_contracts/program_extraction.yaml").with_program_abi({
        "values": [{"function": "root", "parameter": "displacement", "storage": "span",
                    "dtype": "float64", "rank": 2,
                    "python_type": "src.common.tensors.abstraction.AbstractTensor"}],
        "records": {}, "bindings": [],
    })
    module, _outputs, exports = lower_ast_source_to_ssa(
        "def root(displacement: AbstractTensor):\n"
        "    length = (displacement * displacement).sum(dim=1).sqrt().clamp_min(1.0e-6)\n"
        "    direction = displacement / length.unsqueeze(1)\n"
        "    return direction.sum().item() + length.sum().item()\n",
        "root", name="flux_spring_length_view", extraction_contract=contract,
        python_bindings={"AbstractTensor": AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    assert not CorrelationTable.build(module).findings(module)
    root = module.functions[exports[0]]
    artifact = emit_ssa_function_to_llvm(module, root.name)
    assert artifact.complete, artifact.shortfalls
    artifact = compile_artifact(artifact, directory=tmp_path / "flux_spring_length_view")
    input_id = int(dict(root.metadata["parameter_names"])["displacement"])
    output_id, = [arg.id for block in root.blocks.values()
                  for instruction in block.instrs if instruction.op == "Ret"
                  for arg in instruction.args]
    for data in (((3., 4., 0.), (0., -5., 12.)), ((0., 0., 0.),)):
        displacement = np.asarray(data)
        length = np.maximum((displacement * displacement).sum(axis=1)**0.5, 1.e-6)
        direction = displacement / length[:, None]
        result = prepare_artifact_execution(artifact, {input_id: displacement}).run().buffers[output_id]
        assert np.asarray(result).item() == (direction.sum() + length.sum()).item()


def test_flux_spring_neighbor_repulsion_keeps_runtime_geometry(tmp_path):
    """The rank-three repulsion region of Nodus flux_spring_step."""
    import numpy as np
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    contract = ExtractionContract("extraction_contracts/program_extraction.yaml").with_program_abi({
        "values": [{"function": "root", "parameter": name, "storage": "span", "dtype": dtype,
                    "rank": 2, "python_type": "src.common.tensors.abstraction.AbstractTensor"}
                   for name, dtype in (("position", "float64"), ("self_rows", "int64"),
                                       ("neighbors", "int64"), ("neighbor_weight", "float64"),
                                       ("force", "float64"))]
                  + [{"function": "root", "parameter": "repulsion_strength", "storage": "scalar",
                      "dtype": "float64", "rank": 0, "python_type": "builtins.float"}],
        "records": {}, "bindings": [],
    })
    module, _outputs, exports = lower_ast_source_to_ssa(
        "def root(position, self_rows, neighbors, neighbor_weight, force, repulsion_strength):\n"
        "    apart = position[self_rows] - position[neighbors]\n"
        "    distance2 = (apart * apart).sum(dim=2).clamp_min(1.0e-4)\n"
        "    push = apart * (neighbor_weight / distance2).unsqueeze(2)\n"
        "    force = force + repulsion_strength * push.sum(dim=1)\n"
        "    return (force * position).sum().item()\n",
        "root", name="flux_spring_neighbor_repulsion", extraction_contract=contract,
        python_bindings={"AbstractTensor": AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    assert not CorrelationTable.build(module).findings(module)
    root = module.functions[exports[0]]
    artifact = emit_ssa_function_to_llvm(module, root.name)
    assert artifact.complete, artifact.shortfalls
    artifact = compile_artifact(artifact, directory=tmp_path / "flux_spring_neighbor_repulsion")
    names = dict(root.metadata["parameter_names"])
    output_id, = [arg.id for block in root.blocks.values() for instruction in block.instrs
                  if instruction.op == "Ret" for arg in instruction.args]
    for node_count, neighbor_count in ((3, 2), (4, 3)):
        position = np.arange(node_count * 3, dtype=np.float64).reshape(node_count, 3) * .25
        self_rows = np.broadcast_to(np.arange(node_count, dtype=np.int64)[:, None],
                                    (node_count, neighbor_count)).copy()
        neighbors = (self_rows + np.arange(neighbor_count, dtype=np.int64)[None, :]) % node_count
        neighbor_weight = np.arange(node_count * neighbor_count, dtype=np.float64).reshape(
            node_count, neighbor_count) * .125
        neighbor_weight[:, 0] = 0.
        force = np.full((node_count, 3), .375)
        repulsion_strength = .75
        apart = position[self_rows] - position[neighbors]
        distance2 = np.maximum((apart * apart).sum(axis=2), 1.e-4)
        push = apart * (neighbor_weight / distance2)[:, :, None]
        expected = ((force + repulsion_strength * push.sum(axis=1)) * position).sum()
        feeds = {int(names[name]): value for name, value in (
            ("position", position), ("self_rows", self_rows), ("neighbors", neighbors),
            ("neighbor_weight", neighbor_weight), ("force", force),
            ("repulsion_strength", repulsion_strength),
        )}
        result = prepare_artifact_execution(artifact, feeds).run().buffers[output_id]
        np.testing.assert_allclose(np.asarray(result).item(), expected, rtol=1.e-13, atol=1.e-13)
