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
