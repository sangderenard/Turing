"""Only the exact fresh SHA-256 receiver is a one-shot native digest."""

import hashlib

import numpy as np

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


SHEET = "extraction_contracts/program_extraction.yaml"
DIGEST = """
from hashlib import sha256 as make_hash

def root(data: bytes):
    result = make_hash(data).digest()
    return len(result), """ + ", ".join(f"result[{i}]" for i in range(32)) + "\n"

SHADOW = """
class sha256:
    def __init__(self, data: int):
        self.data = data

    def digest(self):
        return self.data + 7

def root(data: int):
    return sha256(data).digest()
"""


def _lower(source, policy):
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="hashlib_digest", extraction_contract=policy,
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    audit = concordance_report(module)
    assert audit.splitlines()[0].endswith(", 0 finding(s)"), audit
    entry, = exports
    from src.compiler.concordance_declarations import SOURCE_DIRECT_NATIVE_RECEIVER
    proof = module.metadata["identity_book"].page(SOURCE_DIRECT_NATIVE_RECEIVER)
    receivers = tuple(proof.latest(row) for row in proof.rows())
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots and not artifact.needs_prng_runtime
    param = dict(module.functions[entry].metadata["parameter_names"])["data"]
    return artifact, param, outputs[entry], receivers


def test_sha256_digest_resident_binary_result(tmp_path):
    policy = ExtractionContract(SHEET).with_program_abi({
        "values": [{"function": "root", "parameter": "data", "storage": "span",
                    "dtype": "int64", "rank": 1, "python_type": "builtins.bytes"}],
        "records": {}, "bindings": [],
    })
    artifact, param, outputs, receivers = _lower(DIGEST, policy)
    assert receivers
    for _, factory, method, _ in receivers:
        assert factory.row == ("_hashlib", "openssl_sha256", "")
        assert method.row == ("_hashlib", "HASH.digest", "_hashlib.HASH")
    thunk, = artifact.external_reference_thunks
    assert thunk["identity"] == "_hashlib.HASH.digest"
    assert thunk["native_abi"] == "turing-openssl-v1"
    assert thunk["result_length"] == 32
    assert f'call void @{thunk["symbol"]}(' in artifact.llvm_ir
    native = compile_artifact(artifact, directory=tmp_path / "sha256")
    # SHA-256 standard short-message test vectors. No Python hash oracle.
    for data, expected in (
        (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ):
        run = prepare_artifact_execution(native, {
            param: np.array(list(data), dtype=np.int64),
        }).run()
        length, *octets = (run.buffers[value.id].item() for value in outputs)
        assert length == 32
        assert bytes(octets) == bytes.fromhex(expected)


def test_shadowed_sha256_and_digest_keep_their_authored_body(tmp_path):
    artifact, param, (out,), receivers = _lower(SHADOW, ExtractionContract(SHEET))
    assert not receivers
    assert not artifact.external_reference_thunks
    native = compile_artifact(artifact, directory=tmp_path / "shadow")
    run = prepare_artifact_execution(native, {param: np.array([35], dtype=np.int64)}).run()
    assert run.buffers[out.id].item() == 42


def test_digest_admission_is_specific_to_the_receiver_factory():
    import _hashlib

    policy = ExtractionContract(SHEET)
    method = _hashlib.HASH.digest
    exact = policy.decide(method, receiver_factory=hashlib.sha256)
    assert exact.parameters.get("native_abi") == "turing-openssl-v1"
    for other in (None, hashlib.sha512):
        decision = policy.decide(method, receiver_factory=other)
        assert decision.parameters.get("native_abi") != "turing-openssl-v1"
