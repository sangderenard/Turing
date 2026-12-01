"""Polar seeds accelerate exact support on a certified convex source mesh."""

from pathlib import Path
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from src.common.tensors import AbstractTensor as T
from src.common.tensors import numpy_backend  # noqa: F401
from meowdoku.studio_mesh_bake import StudioMeshBake
from meowdoku.studio_rigid_support import HullSupportIndex, octahedral_seed_tensor, support_hill_step_tensor


def _tetra():
    points = ((-1, -1, -1), (1, -1, 1), (-1, 1, 1), (1, 1, -1))
    triangles = ((0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2))
    faces = [[*[points[i] for i in triangle], 0] for triangle in triangles]
    mesh = StudioMeshBake.from_faces(faces, source_ids=[f"tetra:{i}" for i in range(4)], frame_id="tetra")
    return mesh.indexed_surface(identity_scale=2)


def _tensor(value):
    return T.get_tensor(np.asarray(value, dtype=np.float32))


def test_polar_seed_walk_reaches_the_exact_source_support():
    index = HullSupportIndex.from_surface(_tetra(), grid=8)
    vertices = np.asarray(index.surface.vertices)
    xyz = tuple(_tensor(vertices[:, k]) for k in range(3))
    neighbors = tuple(_tensor(column) for column in index.neighbors)
    enabled = tuple(_tensor(column) for column in index.enabled)
    for direction in ((1, .2, .3), (-1, .5, .2), (.1, -.6, -.9), (0, 0, 1)):
        axes = tuple(_tensor(value) for value in direction)
        current = octahedral_seed_tensor(axes, _tensor(index.seed), index.grid)
        for _ in range(len(vertices)):
            following, _ = support_hill_step_tensor(axes, xyz, neighbors, enabled, current, len(vertices))
            if int(np.asarray(following.data).item()) == int(np.asarray(current.data).item()):
                break
            current = following
        chosen = int(np.asarray(current.data).item())
        expected = float(np.max(vertices @ np.asarray(direction)))
        assert float(vertices[chosen] @ np.asarray(direction)) == expected


def test_hull_neighbor_step_lowers_to_turing_webgpu():
    from src.common.tensors.accelerator_backends.ssa_backend import SSATensorOperations, SSATensorProgram
    from src.compiler import ssa_webgpu_backend as webgpu
    from src.compiler.work_contract import PRESETS, scoped_work_contract
    from meowdoku.fountain3d_build import WGSL_CONTRACT

    index = HullSupportIndex.from_surface(_tetra(), grid=8)
    with scoped_work_contract(PRESETS[WGSL_CONTRACT]):
        program = SSATensorProgram("studio_hull_support")
        scalar = lambda: SSATensorOperations.input(program, ())
        column = lambda: SSATensorOperations.input(program, (4,))
        direction = tuple(scalar() for _ in range(3))
        vertex = tuple(column() for _ in range(3))
        neighbors = tuple(column() for _ in index.neighbors)
        enabled = tuple(column() for _ in index.enabled)
        current = scalar()
        with program.activate():
            result = support_hill_step_tensor(direction, vertex, neighbors, enabled, current, 4)
        product = webgpu.emit_tensor_program_passes(program.module, "studio_hull_support",
                                                    [value.data.value for value in result], count=4)
    assert product.complete, [shortfall.format() for shortfall in product.shortfalls]


def test_bevelled_d20_source_hull_is_admitted_without_decimation():
    if not shutil.which("node"):
        pytest.skip("Node is required for the authored D20 mesh")
    script = """import {diceSolid} from './examples/meowdoku/web/dice_mesh.js';
      console.log(JSON.stringify(diceSolid('d20',{shellMaterial:0,markMaterial:0,
        subdivisions:12,bevelRadius:.04}).glass.map(face=>face.slice(0,4))));"""
    faces = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT,
                                      check=True, text=True, capture_output=True).stdout)
    mesh = StudioMeshBake.from_faces(faces, source_ids=[f"d20:{i}" for i in range(len(faces))], frame_id="d20")
    surface = mesh.indexed_surface(identity_scale=1)
    index = HullSupportIndex.from_surface(surface, grid=8)
    assert len(index.surface.triangles) == len(faces)
    assert len(index.seed) == 64
