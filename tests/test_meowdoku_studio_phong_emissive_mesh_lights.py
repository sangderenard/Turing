"""Disconnected imported emitters retain separate Phong light centroids."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node runs Studio's light registration")
def test_same_material_on_two_lcd_panels_stays_two_lights():
    script = """
import {studioPhongEmissiveMeshLights} from './examples/meowdoku/web/studio_phong_lights.js';
const quad=y=>[
  [[0,y,0],[1,y,0],[1,y+1,0],0],
  [[0,y,0],[1,y+1,0],[0,y+1,0],0]];
const data=Array(16).fill(0);data[8]=0.1;data[9]=0.4;data[10]=0.2;
console.log(JSON.stringify(studioPhongEmissiveMeshLights([...quad(0),...quad(10)],
  {data,stride:16})));
"""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(["node", "--input-type=module", "-e", script],
                            cwd=root, capture_output=True, text=True, check=True, timeout=10)
    lights = json.loads(result.stdout)
    assert len(lights) == 2
    assert [round(light["pos"][1], 4) for light in lights] == [0.5, 10.5]
    assert [round(light["area"], 4) for light in lights] == [1.0, 1.0]
    assert all(light["color"] == [0.1, 0.4, 0.2] for light in lights)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node runs Studio's light registration")
def test_long_connected_emitter_chain_does_not_recurse():
    script = """
import {studioPhongEmissiveMeshLights} from './examples/meowdoku/web/studio_phong_lights.js';
const isolated=Array.from({length:20000},(_,i)=>[[2*i,0,0],[2*i,1,0],[2*i,0,1],0]);
const bridges=Array.from({length:19999},(_,i)=>[[2*i,0,0],[2*i+2,0,0],[2*i+1,-1,0],0]);
const faces=[...isolated,...bridges];
const data=Array(16).fill(0);data[8]=1;
const lights=studioPhongEmissiveMeshLights(faces,{data,stride:16});
console.log(JSON.stringify({count:lights.length,area:lights[0]?.area}));
"""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(["node", "--input-type=module", "-e", script],
                            cwd=root, capture_output=True, text=True, check=True, timeout=10)
    lights = json.loads(result.stdout)
    assert lights == {"count": 1, "area": 29999}


def _node(script):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(["node", "--input-type=module", "-e", script],
                            cwd=root, capture_output=True, text=True, check=True, timeout=10)
    return json.loads(result.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node runs Studio's light registration")
def test_declared_group_joins_only_when_its_pieces_exceed_the_budget():
    # four separate segments of one material, declared one light group; a
    # fifth segment of the same material declares none
    script = """
import {studioPhongEmissiveMeshLights} from './examples/meowdoku/web/studio_phong_lights.js';
const seg=(x,group)=>{const f=[[[x,0,0],[x+1,0,0],[x+1,1,0],0],[[x,0,0],[x+1,1,0],[x,1,0],0]];
  if(group!==undefined)for(const face of f)face.lightGroup=group;return f;};
const faces=[...seg(0,3),...seg(2,3),...seg(4,3),...seg(6,3),...seg(20)];
const data=Array(16).fill(0);data[8]=1;
const pbr={data,stride:16};
const all=studioPhongEmissiveMeshLights(faces,pbr);
const roomy=studioPhongEmissiveMeshLights(faces,pbr,{budget:5});
const short=studioPhongEmissiveMeshLights(faces,pbr,{budget:4});
console.log(JSON.stringify({all:all.length,roomy:roomy.length,
  short:short.map(l=>[Math.round(l.pos[0]*1000)/1000,l.area])}));
"""
    out = _node(script)
    assert out["all"] == 5 and out["roomy"] == 5          # every segment its own light
    assert sorted(out["short"]) == [[3.5, 4.0], [20.5, 1.0]]   # the group at its centroid


@pytest.mark.skipif(shutil.which("node") is None, reason="Node runs Studio's light registration")
def test_unlit_members_leave_the_group_centroid():
    script = """
import {studioPhongEmissiveMeshLights} from './examples/meowdoku/web/studio_phong_lights.js';
const seg=(x,id)=>[[[x,0,0],[x+1,0,0],[x+1,1,0],id,undefined],[[x,0,0],[x+1,1,0],[x,1,0],id]]
  .map(f=>{f.lightGroup=0;return f;});
// id 0 lit, id 1 edited dark: the group's light sits on the lit pair alone
const faces=[...seg(0,0),...seg(2,0),...seg(4,1),...seg(6,1)];
const data=Array(32).fill(0);data[8]=1;
const lights=studioPhongEmissiveMeshLights(faces,{data,stride:16},{budget:1});
console.log(JSON.stringify(lights.map(l=>[l.pos[0],l.area])));
"""
    assert _node(script) == [[1.5, 2.0]]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node runs Studio's light registration")
def test_reference_shader_is_the_same_source_with_its_light_array_resized():
    script = """
import {studioPhongShaderForLightLimit,STUDIO_PHONG_LIGHT_LIMIT_PATCH} from './examples/meowdoku/web/studio_phong_lights.js';
const src='#version 300 es\\n#define MAX_LIGHTS 100\\nuniform vec3 uLightPos[MAX_LIGHTS];\\n';
const same=studioPhongShaderForLightLimit(src,100)===src;
const big=studioPhongShaderForLightLimit(src,640);
let refused=false;try{studioPhongShaderForLightLimit('no define',200);}catch(e){refused=true;}
console.log(JSON.stringify({same,big,refused,per:STUDIO_PHONG_LIGHT_LIMIT_PATCH.uniformVectorsPerLight}));
"""
    out = _node(script)
    assert out["same"] and out["refused"] and out["per"] == 6
    assert out["big"] == "#version 300 es\n#define MAX_LIGHTS 640\nuniform vec3 uLightPos[MAX_LIGHTS];\n"
