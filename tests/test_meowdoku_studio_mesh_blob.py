"""The preserved deformable mesh blob is separate from Studio rigid motion."""

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from meowdoku.studio_mesh_bake import StudioMeshBake
from meowdoku.studio_mesh_blob import MeshBlobGraph


def test_closed_source_mesh_becomes_paired_blob_columns():
    points = ((0, 0, 0), (.01, 0, 0), (0, .01, 0), (0, 0, .01))
    triangles = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))
    faces = [[*[points[i] for i in triangle], 0] for triangle in triangles]
    mesh = StudioMeshBake.from_faces(faces, source_ids=[f"blob:{i}" for i in range(4)], frame_id="blob")
    surface = mesh.indexed_surface(identity_scale=.01)
    blob = MeshBlobGraph.from_surface(surface)
    slots, columns = blob.fountain_spring_columns(stiffness=1200, damping=.5)
    assert slots == 3
    assert blob.surface.source_ids == tuple(f"blob:{i}" for i in range(4))
    assert columns["spring_intergrain"] == 0
    for i, row in enumerate(blob.neighbors):
        for slot, j in enumerate(row):
            reverse = blob.neighbors[j].index(i)
            assert columns[f"spring_j{slot}"][i] == j
            assert columns[f"spring_on{slot}"][i] == 1
            assert columns[f"spring_rest{slot}"][i] == pytest.approx(
                columns[f"spring_rest{reverse}"][j])
