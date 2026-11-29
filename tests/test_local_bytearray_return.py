"""The named octet header owns only its local bytearray's terminal bytes view."""
from inspect import getsource
from pathlib import Path

from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.common.tensors.compression.octet_lz import _header
from src.compiler.concordance_declarations import LOCAL_BYTEARRAY_RETURN
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_storage_requirements import public_owned_sequence_returns
from src.compiler.source_sequence_lifetime import validated_sequence_lifetime
from src.compiler.source_local_bytearray_return import validated_public_return


def test_named_header_local_owned_bytes(monkeypatch):
    from src.compiler.concordance_declarations import PUBLIC_OWNED_SEQUENCE_RETURN
    from src.compiler.ssa_fortran_backend import emit_module
    source = getsource(_header)
    contract = ExtractionContract(Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml")
    module, outputs, exports = lower_ast_source_to_ssa(source, "_header", extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(), progress=lambda _: None, progress_bars=False)
    name, = exports
    result, = public_owned_sequence_returns(module, name)
    assert result.source_cell.page == LOCAL_BYTEARRAY_RETURN
    life_cell, lifetime = validated_sequence_lifetime(module, name, result.data_id)
    assert lifetime.kind.value == "local_new"
    book = module.metadata["identity_book"]
    public = book.latest_ref(PUBLIC_OWNED_SEQUENCE_RETURN, (name, result.data_id))
    proof = validated_public_return(module, public)
    assert proof.lifetime_cell == life_cell and proof.writer_cells
    emission = emit_module(module, outputs=outputs, extra_roots=exports)
    assert emission.complete
    sid = dict(module.functions[name].metadata["parameter_names"])["values"]
    assert emission.api.metadata["variadic_spans"][name] == {"parameter": "values", "sequence_id": sid}

    # Losing the source-effect binding on the actual native append must revoke
    # this public ABI even though the correctly typed descriptor still exists.
    call, = (op for block in module.functions[name].blocks.values() for op in block.instrs
             if getattr(op, "attributes", {}).get("ssa_sequence_operation") == "append")
    with monkeypatch.context() as damaged:
        damaged.setitem(call.attributes, "source_effect_node_id", -1)
        assert validated_public_return(module, public) is None
        assert not public_owned_sequence_returns(module, name)
