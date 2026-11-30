"""The actual variadic octet header call must preserve its tuple and heap owner."""
from inspect import getsource
from pathlib import Path

from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.common.tensors.compression.octet_lz import _header
from src.compiler.concordance_declarations import PUBLIC_OWNED_SEQUENCE_RETURN
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.source_forwarded_local_bytes import validated_public_return
from src.compiler.ssa_fortran_backend import emit_module
from src.compiler.ssa_storage_requirements import public_owned_sequence_returns


def test_real_header_call_and_forwarded_frame(monkeypatch):
    source = getsource(_header) + """
def header_caller(n: int, groups: int, commands: bytes) -> bytes:
    return _header(n, groups, len(commands))
"""
    contract = ExtractionContract(Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml")
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "header_caller", extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(), progress=lambda _: None, progress_bars=False,
    )
    name, = exports
    call, = (op for block in module.functions[name].blocks.values() for op in block.instrs
             if op.op == "Call" and op.attributes.get("callee", "").endswith("___header"))
    child = module.functions[call.attributes["callee"]]
    assert "values" in dict(child.metadata["parameter_names"])
    ports, = public_owned_sequence_returns(module, name)
    book = module.metadata["identity_book"]
    public = book.latest_ref(PUBLIC_OWNED_SEQUENCE_RETURN, (name, ports.data_id))
    assert validated_public_return(module, public) is not None
    emission = emit_module(module, outputs=outputs, extra_roots=exports)
    assert emission.complete
    assert emission.api.metadata["sequence_output_surfaces"][name][0]["materialization_identity"] == "builtins.bytes"

    with monkeypatch.context() as broken:
        broken.setitem(call.attributes, "callee_input_ids", call.attributes["callee_input_ids"][:-1])
        assert validated_public_return(module, public) is None
        assert not public_owned_sequence_returns(module, name)
    append, = (op for block in child.blocks.values() for op in block.instrs
               if op.attributes.get("ssa_sequence_operation") == "append")
    with monkeypatch.context() as broken:
        broken.setitem(append.attributes, "source_effect_node_id", -1)
        assert validated_public_return(module, public) is None
        assert not public_owned_sequence_returns(module, name)
