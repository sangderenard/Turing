"""Optional deformable mesh blob built from an exact indexed surface.

This is deliberately separate from Marble Studio's rigid scene physics.  A
blob assigns a moving mass to each surface vertex and paired spring forces
to its edges; it therefore must never be presented as rigid-body motion.
The generated columns fit fountain3d's optional spring-graph inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from meowdoku.studio_mesh_bake import IndexedMeshSurface


@dataclass(frozen=True)
class MeshBlobGraph:
    surface: IndexedMeshSurface
    neighbors: tuple[tuple[int, ...], ...]
    interior_edges: tuple[tuple[int, int], ...] = ()

    @classmethod
    def from_surface(cls, surface: IndexedMeshSurface):
        if not isinstance(surface, IndexedMeshSurface):
            raise TypeError("mesh blob needs an exact indexed surface")
        neighbors = [set() for _ in surface.vertices]
        for a, b in surface.edges:
            neighbors[a].add(b)
            neighbors[b].add(a)
        return cls(surface, tuple(tuple(sorted(row)) for row in neighbors))

    def with_diametral_struts(self):
        """Pair exactly mirrored exterior vertices across a symmetric blob."""
        points = self.surface.vertices
        center = tuple(sum(point[axis] for point in points) / len(points) for axis in range(3))
        scale = max(math.dist(point, center) for point in points)
        quantum = scale * 1e-9
        lookup = {tuple(round((point[axis] - center[axis]) / quantum) for axis in range(3)): i
                  for i, point in enumerate(points)}
        if len(lookup) != len(points):
            raise ValueError("diametral struts require unique exterior nodes")
        neighbors = [set(row) for row in self.neighbors]
        struts = set(self.interior_edges)
        for i, point in enumerate(points):
            key = tuple(round((center[axis] - point[axis]) / quantum) for axis in range(3))
            j = lookup.get(key)
            if j is None or j == i or math.dist(points[j],
                    tuple(2 * center[axis] - point[axis] for axis in range(3))) > scale * 1e-9:
                raise ValueError("diametral struts require exact mirrored exterior nodes")
            neighbors[i].add(j)
            neighbors[j].add(i)
            struts.add((min(i, j), max(i, j)))
        return MeshBlobGraph(self.surface, tuple(tuple(sorted(row)) for row in neighbors),
                             tuple(sorted(struts)))

    def fountain_spring_columns(self, *, stiffness, damping, group=0):
        """Paired graph columns for the optional compiled fountain spring law."""
        stiffness, damping = float(stiffness), float(damping)
        if not math.isfinite(stiffness) or stiffness <= 0 or not math.isfinite(damping) or damping < 0:
            raise ValueError("finite positive stiffness and nonnegative damping are required")
        if type(group) is not int or group < 0:
            raise ValueError("grain group must be a nonnegative integer")
        count = len(self.surface.vertices)
        if not count or len(self.neighbors) != count:
            raise ValueError("blob needs one neighbor row per vertex")
        slots = max(map(len, self.neighbors))
        if not slots:
            raise ValueError("mesh blob has no spring edges")
        columns = {"spring_group": np.full(count, group, dtype=np.float64),
                   "spring_intergrain": 0.0}
        for slot in range(slots):
            neighbor = np.empty(count, dtype=np.float64)
            rest = np.empty(count, dtype=np.float64)
            enabled = np.zeros(count, dtype=np.float64)
            for i, row in enumerate(self.neighbors):
                j = row[slot] if slot < len(row) else i
                if slot < len(row) and (j < 0 or j >= count or i not in self.neighbors[j]):
                    raise ValueError("blob spring edge must have a reciprocal neighbor")
                neighbor[i] = j
                rest[i] = math.dist(self.surface.vertices[i], self.surface.vertices[j])
                enabled[i] = float(slot < len(row))
                if enabled[i] and rest[i] <= 0:
                    raise ValueError("blob spring edge has zero source length")
            columns.update({f"spring_j{slot}": neighbor,
                            f"spring_rest{slot}": rest,
                            f"spring_k{slot}": np.full(count, stiffness),
                            f"spring_damp{slot}": np.full(count, damping),
                            f"spring_on{slot}": enabled})
        return slots, columns
