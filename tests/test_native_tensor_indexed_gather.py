"""A tensor index span selects every requested element or row in native C."""

from dataclasses import replace

import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable
from src.compiler.ssa_c_backend import emit_ssa_module_to_c
from src.compiler import tensor_ssa_lowering


@pytest.mark.parametrize(
    ("data", "indices", "expected", "data_dtype"),
    (
        ((1, 2, 3, 4), (1, 3), (2, 4), np.int64),
        ((1, 2, 3, 4), (-1, 1), (4, 2), np.int64),
        ((2**53, 2**53 + 1, 2**53 + 2, 2**53 + 3),
         (1, 3), (2**53 + 1, 2**53 + 3), np.int64),
        (((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)),
         (3, 1), ((9, 10, 11), (3, 4, 5)), np.int64),
        ((((-1, 0), (1, 2), (3, 4)),
          ((5, 6), (7, 8), (9, 10))),
         (1, 0),
         (((5, 6), (7, 8), (9, 10)),
          ((-1, 0), (1, 2), (3, 4))), np.int64),
        ((1.25, 2.5, 3.75, 5.0), (1, 3), (2.5, 5.0), np.float64),
    ),
    ids=("elements", "negative-index", "int64-above-float-exactness",
         "rows", "rank3-blocks", "float64-elements"),
)
def test_native_tensor_indexed_gather_writes_entire_result(
    tmp_path, data, indices, expected, data_dtype,
):
    data_array = np.asarray(data, dtype=data_dtype)
    indices_array = np.asarray(indices, dtype=np.int64)
    artifact, root = _compile_direct_gather(tmp_path, data_array, indices_array)
    names = dict(root.metadata["parameter_names"])
    feeds = {
        int(names["data"]): data_array,
        int(names["indices"]): indices_array,
    }
    buffers = artifact.prepare_execution(feeds).run().buffers
    result_ids = [argument.id for block in root.blocks.values()
                  for instruction in block.instrs if instruction.op == "Ret"
                  for argument in instruction.args]
    assert len(result_ids) == 1
    actual = np.asarray(buffers[result_ids[0]])
    assert actual.dtype == data_array.dtype
    np.testing.assert_array_equal(actual, np.asarray(expected, dtype=data_array.dtype))


def _compile_direct_gather(tmp_path, data_array, indices_array):
    contract = ExtractionContract(
        "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [
            {
                "function": "root", "parameter": name, "storage": "span",
                "dtype": str(array.dtype), "rank": array.ndim,
                "shape": list(array.shape),
                "python_type": "src.common.tensors.abstraction.AbstractTensor",
            }
            for name, array in (("data", data_array), ("indices", indices_array))
        ],
        "records": {}, "bindings": [],
    })
    module, _outputs, exports = lower_ast_source_to_ssa(
        "def root(data: AbstractTensor, indices: AbstractTensor) -> AbstractTensor:\n"
        "    return data[indices]\n",
        "root", name="native_tensor_indexed_gather",
        python_bindings={"AbstractTensor": AbstractTensor},
        extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    assert CorrelationTable.build(module).findings(module) == []
    artifact = emit_ssa_module_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "native_tensor_indexed_gather")
    root = module.functions[exports[0]]
    return artifact, root


def test_native_tensor_indexed_gather_rejects_out_of_range_indices(tmp_path):
    data = np.asarray((1, 2, 3, 4), dtype=np.int64)
    artifact, root = _compile_direct_gather(
        tmp_path, data, np.asarray((1, 3), dtype=np.int64),
    )
    names = dict(root.metadata["parameter_names"])
    for invalid in ((4, 1), (-5, 1)):
        feeds = {
            int(names["data"]): data,
            int(names["indices"]): np.asarray(invalid, dtype=np.int64),
        }
        with pytest.raises(IndexError):
            artifact.prepare_execution(feeds).run()


@pytest.mark.parametrize("ranks", ((1, 1), (2, 2)))
def test_private_float_gather_runtime_selector_shape(tmp_path, ranks):
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )
    data_rank, selector_rank = ranks
    contract = ExtractionContract(
        "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [
            {
                "function": "root", "parameter": name, "storage": "span",
                "dtype": dtype, "rank": rank,
                "python_type": "src.common.tensors.abstraction.AbstractTensor",
            }
            for name, dtype, rank in (
                ("data", "float64", data_rank), ("indices", "int64", selector_rank),
            )
        ],
        "records": {}, "bindings": [],
    })
    # A rank-two source indexed by a rank-two selector must keep every
    # selector axis, yielding (selector rows, columns, data row width).
    reduction = "leaves.sum(dim=2).sum().item()" if data_rank == 2 else "leaves.sum().item()"
    gather_source = "data" if data_rank == 2 else "scaled"
    module, _outputs, exports = lower_ast_source_to_ssa(
        "def root(data: AbstractTensor, indices: AbstractTensor) -> float:\n"
        + ("    scaled = data * 2.0\n" if data_rank == 1 else "")
        + f"    leaves = {gather_source}[indices]\n"
        f"    return {reduction}\n",
        "root", name="runtime_float_indexed_gather",
        python_bindings={"AbstractTensor": AbstractTensor},
        extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    assert CorrelationTable.build(module).findings(module) == []
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact = compile_artifact(artifact, directory=tmp_path / "runtime_float_indexed_gather")
    root = module.functions[exports[0]]
    names = dict(root.metadata["parameter_names"])
    result_id, = [arg.id for block in root.blocks.values()
                  for instr in block.instrs if instr.op == "Ret" for arg in instr.args]
    for node_count, width, selector in (
        (4, 3, (-1, 0, 1, 1)), (2, 2, (1, 0)), (3, 4, ()),
    ):
        data = np.arange(node_count * width if data_rank == 2 else node_count,
                         dtype=np.float64) + 0.25
        if data_rank == 2:
            data = data.reshape(node_count, width)
        indices = np.asarray(selector, dtype=np.int64)
        if selector_rank == 2:
            indices = indices.reshape(-1, 2)
        result = prepare_artifact_execution(artifact, {
            int(names["data"]): data, int(names["indices"]): indices,
        }).run().buffers[result_id]
        expected = data[indices] * 2.0 if data_rank == 1 else data[indices]
        assert np.asarray(result).item() == expected.sum().item()
    for invalid in ((4, 0), (-5, 0)):
        data = np.arange(4 if data_rank == 1 else 12, dtype=np.float64)
        if data_rank == 2:
            data = data.reshape(4, 3)
        indices = np.asarray(invalid, dtype=np.int64)
        if selector_rank == 2:
            indices = indices.reshape(1, 2)
        with pytest.raises(IndexError):
            prepare_artifact_execution(artifact, {int(names["data"]): data,
                                        int(names["indices"]): indices}).run()


@pytest.mark.parametrize(
    ("data_shape", "declared_data_shape", "cases"),
    (
        ((4,), True, (((1, 3), 6), ((3,), 4), ((), 0))),
        ((4,), False, (((2, 0, 2), 4), ((-1, -4), 3), ((), 0))),
        ((4, 3), False, (((3, 1), 42), ((3,), 30), ((), 0))),
    ),
    ids=("rank1-fixed-data", "rank1-runtime-data", "rank2-runtime-data"),
)
def test_private_tensor_indexed_gather_uses_runtime_index_count(
    tmp_path, data_shape, declared_data_shape, cases,
):
    data_array = np.arange(1, 5, dtype=np.int64) if declared_data_shape else (
        np.arange(np.prod(data_shape), dtype=np.int64).reshape(data_shape)
    )
    data_abi = {
        "function": "root", "parameter": "data", "storage": "span",
        "dtype": "int64", "rank": len(data_shape),
        "python_type": "src.common.tensors.abstraction.AbstractTensor",
    }
    if declared_data_shape:
        data_abi["shape"] = list(data_shape)
    contract = ExtractionContract(
        "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [
            data_abi,
            {
                "function": "root", "parameter": "indices", "storage": "span",
                "dtype": "int64", "rank": 1,
                "python_type": "src.common.tensors.abstraction.AbstractTensor",
            },
        ],
        "records": {}, "bindings": [],
    })
    module, _outputs, exports = lower_ast_source_to_ssa(
        "def root(data: AbstractTensor, indices: AbstractTensor) -> int:\n"
        "    leaves = data[indices]\n"
        "    return leaves.sum().item()\n",
        "root", name="native_private_tensor_indexed_gather",
        python_bindings={"AbstractTensor": AbstractTensor},
        extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    assert CorrelationTable.build(module).findings(module) == []
    artifact = emit_ssa_module_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "native_private_tensor_indexed_gather")
    root = module.functions[exports[0]]
    names = dict(root.metadata["parameter_names"])
    output_ids = [argument.id for block in root.blocks.values()
                  for instruction in block.instrs if instruction.op == "Ret"
                  for argument in instruction.args]
    assert len(output_ids) == 1
    for index_values, expected in cases:
        feeds = {
            int(names["data"]): data_array,
            int(names["indices"]): np.asarray(index_values, dtype=np.int64),
        }
        execution = artifact.prepare_execution(feeds).run()
        actual = np.asarray(execution.buffers[output_ids[0]])
        assert actual.dtype == np.dtype(np.int64)
        assert actual.item() == expected
    if len(data_shape) == 1 and not declared_data_shape:
        runtime_cases = (
            ((), ()), ((19,), ()), ((19,), (0,)), ((0, 2**53 + 1, 0), (1, 1)),
        )
        for values, picks in runtime_cases:
            data = np.asarray(values, dtype=np.int64)
            indices = np.asarray(picks, dtype=np.int64)
            result = artifact.prepare_execution({
                int(names["data"]): data, int(names["indices"]): indices,
            }).run()
            assert np.asarray(result.buffers[output_ids[0]]).item() == data[indices].sum().item()
        for values, picks in (((19,), (1,)), ((19,), (-2,)), ((), (0,))):
            with pytest.raises(IndexError):
                artifact.prepare_execution({
                    int(names["data"]): np.asarray(values, dtype=np.int64),
                    int(names["indices"]): np.asarray(picks, dtype=np.int64),
                }).run()
    if declared_data_shape:
        int64_max = np.iinfo(np.int64).max
        exact_cases = (
            ((0, 2**53 + 1, 0, 0), (1,), 2**53 + 1),
            ((0, 2**53 + 1, 0, 0), (1, 1), 2**54 + 2),
            ((int64_max, 1, 0, 0), (0, 1), np.iinfo(np.int64).min),
        )
        for data_values, index_values, expected in exact_cases:
            feeds = {
                int(names["data"]): np.asarray(data_values, dtype=np.int64),
                int(names["indices"]): np.asarray(index_values, dtype=np.int64),
            }
            execution = artifact.prepare_execution(feeds).run()
            actual = np.asarray(execution.buffers[output_ids[0]])
            assert actual.dtype == np.dtype(np.int64)
            assert actual.item() == expected


@pytest.mark.parametrize("damage", ["missing_shape", "crossed_shape", "missing_seed", "crossed_feeds"])
def test_runtime_rank_one_indexed_rejects_damaged_geometry(damage, monkeypatch):
    from src.compiler.concordance_declarations import CONTROL_VALUE_BINDING
    from src.compiler.identity_concordance import identity_book
    from src.compiler.ssa_record_return_state import function_scope_of

    contract = ExtractionContract("extraction_contracts/program_extraction.yaml").with_program_abi({
        "values": [{
            "function": "root", "parameter": name, "storage": "span", "dtype": "int64",
            "rank": 1, "python_type": "src.common.tensors.abstraction.AbstractTensor",
        } for name in ("data", "indices")],
        "records": {}, "bindings": [],
    })
    original = tensor_ssa_lowering._dynamic_tensor_geometry_evidence
    lower = tensor_ssa_lowering.lower_tensor_calls_to_repository_ssa
    observed = []

    def damaged_geometry(module, function, value_id, *, pending=(), **options):
        if (damage in {"missing_shape", "crossed_shape"}
                and function.name.endswith("__planned_region_0")
                and len(function.args) == 2 and value_id == function.args[0].id):
            shape_reads = tuple(instruction for instruction in pending
                                if instruction.op == "extent" and instruction.args[0].id == value_id
                                and instruction.attributes["extent_kind"] == "shape")
            if not shape_reads:
                return original(module, function, value_id, pending=pending, **options)
            assert len(shape_reads) == 1
            read, = shape_reads
            observed.append(read.res.id)
            pending = tuple(
                replace(instruction, args=[function.args[1]]) if instruction is read else instruction
                for instruction in pending if instruction is not read or damage == "crossed_shape"
            )
        return original(module, function, value_id, pending=pending, **options)

    def damaged_input_edge(module, reference, **options):
        if damage not in {"missing_seed", "crossed_feeds"}:
            return lower(module, reference, **options)
        root, = (function for function in module.functions.values()
                 if function.name == "rank_one_gather_damage__root")
        region, = (instruction for block in root.blocks.values() for instruction in block.instrs
                   if instruction.op == "Call" and instruction.attributes.get("region_index") == 0)
        with monkeypatch.context() as broken:
            if damage == "missing_seed":
                book = identity_book(module)
                page = book.page(CONTROL_VALUE_BINDING)
                latest = type(page).latest
                seed = (function_scope_of(root), root.args[0].id)
                assert page.latest(seed) is not None

                def without_seed(self, row):
                    if self is page and row == seed:
                        observed.append(seed)
                        return None
                    return latest(self, row)

                broken.setattr(type(page), "latest", without_seed)
            else:
                feed_ids = region.attributes["feed_ids"]
                observed.append(feed_ids)
                broken.setitem(region.attributes, "feed_ids", feed_ids[::-1])
            return lower(module, reference, **options)

    monkeypatch.setattr(tensor_ssa_lowering, "_dynamic_tensor_geometry_evidence", damaged_geometry)
    monkeypatch.setattr(tensor_ssa_lowering, "lower_tensor_calls_to_repository_ssa", damaged_input_edge)
    with pytest.raises(ValueError, match="rank-one Indexed lacks exact source or selector geometry"):
        lower_ast_source_to_ssa(
            "def root(data: AbstractTensor, indices: AbstractTensor) -> int:\n"
            "    leaves = data[indices]\n"
            "    return leaves.sum().item()\n",
            "root", name="rank_one_gather_damage", python_bindings={"AbstractTensor": AbstractTensor},
            extraction_contract=contract, tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=lambda _: None, progress_bars=False,
        )
    assert observed
