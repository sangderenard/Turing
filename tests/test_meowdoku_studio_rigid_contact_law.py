"""Actual compiler-produced WebAssembly contact wrench, not a JS force law."""
import json
import shutil
import subprocess

import pytest

from examples.meowdoku.studio_rigid_contact_law import compile_rigid_contact_step
from src.compiler.ssa_wasm_backend import emit_ssa_function_to_wasm


def test_compiled_contact_wrench_material_stiffness_and_reaction(tmp_path):
    if not shutil.which("node"):
        pytest.skip("Node is needed to execute WebAssembly")
    compiled = compile_rigid_contact_step()
    wasm = emit_ssa_function_to_wasm(compiled.module, compiled.function.name)
    assert wasm.complete, wasm.shortfalls
    _, binary = wasm.write(tmp_path)
    base = {name: 0.0 for name in wasm.input_names}
    base.update(inverse_mass=1, normal_y=1, velocity_y=-1,
                inverse_inertia_xx=1, inverse_inertia_yy=1,
                inverse_inertia_zz=1, stiffness=100, penetration=.01,
                dt=.01, contact_active=1)
    cases = [base, {**base, "arm_x": 1},
             {**base, "velocity_x": 1, "friction": .5},
             {**base, "contact_active": 0}]
    payload = {"input_names": wasm.input_names, "input_offsets": wasm.input_offsets,
               "outputs": list(zip(wasm.output_names, wasm.output_offsets)),
               "cases": cases, "entry": compiled.function.name}
    script = """const fs=require('fs');(async()=>{
      const {instance}=await WebAssembly.instantiate(fs.readFileSync(process.argv[1]),
        {turing:{turing_validation_error:code=>{throw Error(`invalid contact input ${code}`);}}});
      const p=JSON.parse(process.argv[2]),v=new DataView(instance.exports.memory.buffer);
      const result=[];for(const c of p.cases){
        p.input_names.forEach((name,i)=>v.setFloat64(p.input_offsets[i],c[name],true));
        instance.exports[p.entry](0);
        result.push(Object.fromEntries(p.outputs.map(([name,offset])=>[name,v.getFloat64(offset,true)])));
      }console.log(JSON.stringify(result));})();"""
    result = subprocess.run(["node", "-e", script, str(binary), json.dumps(payload)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    central, edge, sliding, inactive = json.loads(result.stdout)
    assert central["normal_impulse"] == pytest.approx(1.01)
    assert central["impulse_y"] == pytest.approx(1.01)
    assert central["reaction_y"] == pytest.approx(-1.01)
    assert central["angular_impulse_z"] == pytest.approx(0)
    assert edge["normal_effective_mass"] == pytest.approx(.5)
    assert edge["normal_impulse"] == pytest.approx(.51)
    assert edge["angular_impulse_z"] == pytest.approx(.51)
    assert sliding["tangent_impulse"] == pytest.approx(.505)
    assert sliding["impulse_x"] == pytest.approx(-.505)
    assert all(inactive[name] == 0 for name in
               ("normal_impulse", "tangent_impulse", "impulse_y", "reaction_y"))
