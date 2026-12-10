"""The Wasm module lane's fused elementwise lanes (ssa_llvm_backend's, ported).

A batched AbstractTensor law lowers to repository elementwise calls with
constant opcodes. The module lane emits each run of them as one loop. The
fused module must equal the same module emitted as kernel calls bit for bit,
and must not book an arena for intermediates nothing outside the run reads.
"""

import shutil
import subprocess
import json

import numpy as np
import pytest

from src.common.tensors import AbstractTensor
from src.compiler import ssa_wasm_backend
from src.compiler.native_law_kernels import batch_contract
from src.compiler.ssa_wasm_backend import emit_ssa_module_to_wasm_core
from src.compiler.wasm_core_product import core_contract

BATCH = 64
LAW = '''
def mix(a, b, c):
    s = a + b
    d = (a - c) * b / (c + 3.0)
    m = s.abs().sqrt() + d.abs() - (-c).floor()
    q = (a * 2.0) % 1.5 + (b // 0.75) - 2.0 / (c + 4.0)
    e = (d * 0.01).exp() + (c + 5.0).log()
    return m * q + e, s
'''
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node runs the Wasm core")

_NODE = r"""
const fs = require('fs');
const spec = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = {};
for (const [label, file] of Object.entries(spec.modules)) {
  const c = spec.contracts[label];
  const inst = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(file)),
    {math: Object.fromEntries(['pow','exp','log','sin','cos','tan','asin','acos','atan','atan2','sinh','cosh','tanh','asinh','acosh','atanh'].map(n => [n, Math[n]])),
     turing: {turing_validation_error(code) { throw new Error('fault ' + code); }}});
  const mem = inst.exports.memory;
  if (mem.buffer.byteLength < c.memory_bytes) mem.grow(Math.ceil((c.memory_bytes - mem.buffer.byteLength) / 65536));
  for (const p of c.parameters) if (p.role === 'input') new Float64Array(mem.buffer, p.offset, p.count).set(spec.feeds[p.name]);
  inst.exports[c.entrypoint](...c.parameters.map(p => p.offset));
  out[label] = c.parameters.filter(p => p.role === 'output').map(p => Array.from(new Float64Array(mem.buffer, p.offset, p.count)));
}
console.log(JSON.stringify(out));
"""


def _lower():
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    module, _outputs, exports = lower_ast_source_to_ssa(
        LAW, "mix", python_bindings={"AbstractTensor": AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        name="mix_batched", runtime_closure_only=True,
        extraction_contract=batch_contract("mix", ("a", "b", "c"), BATCH),
        progress_bars=False,
    )
    return module, exports[0]


def test_fused_lanes_equal_the_kernel_calls(tmp_path, monkeypatch):
    """The baseline empties the fused tables, which also turns off
    ``emit_span_elementwise`` (it reads the same tables). This law has no
    span-elementwise call, so the baseline is the kernel calls; for a law
    that has one, it would compare fusion against a refusal."""
    module, entry = _lower()
    fused = emit_ssa_module_to_wasm_core(module, entry, entry_name=entry)
    monkeypatch.setattr(ssa_wasm_backend, "_WASM_FUSED_BINARY", {})
    monkeypatch.setattr(ssa_wasm_backend, "_WASM_FUSED_UNARY", {})
    kernel = emit_ssa_module_to_wasm_core(module, entry, entry_name=entry)
    assert fused.complete and kernel.complete, (fused.shortfalls, kernel.shortfalls)
    # Every intermediate of the runs lives in registers, not in an arena.
    assert fused.reserved_bytes < kernel.reserved_bytes
    rng = np.random.default_rng(7)
    feeds = {"a": rng.normal(0, 3, BATCH), "b": rng.normal(0, 3, BATCH), "c": rng.uniform(-2, 2, BATCH)}
    spec = {"modules": {}, "contracts": {}, "feeds": {k: v.tolist() for k, v in feeds.items()}}
    for label, artifact in (("fused", fused), ("kernel", kernel)):
        (tmp_path / f"{label}.wasm").write_bytes(artifact.binary)
        spec["modules"][label] = str(tmp_path / f"{label}.wasm")
        spec["contracts"][label] = core_contract(artifact, module, entry)
    got = json.loads(subprocess.run(["node", "-e", _NODE], input=json.dumps(spec), text=True,
                                    capture_output=True, check=True).stdout)
    assert got["fused"] == got["kernel"]
    assert all(np.isfinite(column).all() for column in map(np.asarray, got["fused"]))
