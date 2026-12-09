"""turing.wasm-law-batch.v1: a scalar law looped in Wasm, driven by the web host.

The same law through the per-row direct lane and through the batch kernel
must agree bit for bit; shared scalars and named columns must bind; a row
count over capacity must be refused.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import sympy as sp

from src.compiler.symbolic_equation_compiler import compile_sympy_equations
from src.compiler.ssa_wasm_backend import emit_ssa_function_to_wasm
from src.compiler.wasm_law_batch import SCHEMA, build_wasm_law_batch
from src.compiler.work_contract import PRESETS, scoped_work_contract

HOST = Path(__file__).resolve().parents[1] / "examples" / "meowdoku" / "web" / "turing-wasm-law-batch.js"


def _law():
    x, y, k, out = sp.symbols("x y k out", real=True)
    return compile_sympy_equations((sp.Eq(out, k * sp.exp(-x * x / 2) * sp.sqrt(1 + y * y) + sp.pi),), name="bell")


def test_manifest_names_columns():
    with scoped_work_contract(PRESETS["deploy"]):
        law = _law()
        binary, manifest = build_wasm_law_batch(law.module, law.function.name, capacity=4096, shared=("k",))
    assert manifest["schema"] == SCHEMA and manifest["bytes"] == len(binary)
    roles = {c["name"]: c["role"] for c in manifest["columns"]}
    assert roles == {"x": "input", "y": "input", "k": "shared", "out": "output"}
    assert ["turing", "turing_validation_error", 1] in manifest["imports"]


_NODE = r"""
const fs = require('fs');
(async () => {
  const spec = JSON.parse(fs.readFileSync(0, 'utf8'));
  const { TuringWasmLawBatch } = await import(spec.host);
  const law = await TuringWasmLawBatch.load(spec.manifest, { bytesOf: async u => fs.readFileSync(u) });
  const x = law.input('x'), y = law.input('y');
  spec.xs.forEach((v, i) => { x[i] = v; y[i] = spec.ys[i]; });
  law.shared.k = spec.k;
  law.run(spec.xs.length);
  const batch = Array.from(law.output('out').slice(0, spec.xs.length));
  const one = new WebAssembly.Instance(new WebAssembly.Module(Buffer.from(spec.direct, 'base64')),
    { turing: { turing_validation_error() {} } });
  const m = new Float64Array(one.exports.memory.buffer), io = 128;
  const direct = spec.xs.map((v, i) => { m[(io + spec.inx) / 8] = v; m[(io + spec.iny) / 8] = spec.ys[i];
    m[(io + spec.ink) / 8] = spec.k; one.exports[spec.entry](io); return m[(io + spec.out) / 8]; });
  let refused = false; try { law.run(law.capacity + 1); } catch { refused = true; }
  console.log(JSON.stringify({ batch, direct, refused }));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_batch_equals_direct_lane(tmp_path):
    import base64
    with scoped_work_contract(PRESETS["deploy"]):
        law = _law()
        binary, manifest = build_wasm_law_batch(law.module, law.function.name, capacity=4096, shared=("k",))
        direct = emit_ssa_function_to_wasm(law.module, law.function.name, work_contract="deploy", trig_solver="continuous")
    assert direct.complete
    (tmp_path / "bell.wasm").write_bytes(binary)
    (tmp_path / "bell.json").write_text(json.dumps(manifest))
    names = list(direct.input_names)
    xs = [-40.0, -3.5, -1.0, -1e-9, 0.0, 0.25, 1.0, 2.0, 7.5, 38.0]
    ys = [0.0, 1.0, -2.0, 3e5, 0.5, -0.5, 9.0, 1e-3, 2.0, -7.0]
    spec = {"host": HOST.as_uri(), "manifest": str(tmp_path / "bell.json"), "xs": xs, "ys": ys, "k": 1.75,
            "direct": base64.b64encode(direct.binary).decode(), "entry": direct.name,
            "inx": direct.input_offsets[names.index("x")], "iny": direct.input_offsets[names.index("y")],
            "ink": direct.input_offsets[names.index("k")], "out": direct.output_offsets[0]}
    got = json.loads(subprocess.run(["node", "-e", _NODE], input=json.dumps(spec), text=True,
                                    capture_output=True, check=True).stdout)
    assert got["batch"] == got["direct"]
    assert got["refused"]
