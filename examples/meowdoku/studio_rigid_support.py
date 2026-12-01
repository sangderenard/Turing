"""Compiled convex-hull support search with a polar seed table.

The table is a direction-to-vertex hint. A compiled adjacency walk completes
the exact support search at runtime, so table resolution does not simplify the
collision hull. One body owns its pose; hull vertices are immutable geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from meowdoku.studio_mesh_bake import IndexedMeshSurface
from src.common.tensors import AbstractTensor


def _sign(value):
    return AbstractTensor.where(value < 0.0, value * 0.0 - 1.0, value * 0.0 + 1.0)


def octahedral_seed_tensor(direction, seed_table, grid):
    """Compiled direction lookup; its result is only a hill-walk starting ID."""
    if type(grid) is not int or grid < 2:
        raise ValueError("polar support grid must have at least two cells per axis")
    x, y, z = direction
    length = (x.abs() + y.abs() + z.abs()).clamp(1.0e-20, 1.0e30)
    u, v = x / length, y / length
    wrapped_u = (1.0 - v.abs()) * _sign(u)
    wrapped_v = (1.0 - u.abs()) * _sign(v)
    u = AbstractTensor.where(z < 0.0, wrapped_u, u)
    v = AbstractTensor.where(z < 0.0, wrapped_v, v)
    col = (((u + 1.0) * (0.5 * grid)).floor()).clamp(0.0, float(grid - 1))
    row = (((v + 1.0) * (0.5 * grid)).floor()).clamp(0.0, float(grid - 1))
    return seed_table.index_select(0, row * float(grid) + col)


def support_hill_step_tensor(direction, vertex, neighbors, enabled, current, vertex_count):
    """One Turing-compiled strict ascent across authored convex-hull edges."""
    if type(vertex_count) is not int or vertex_count < 4:
        raise ValueError("support walk needs a nonempty certified hull")
    index = current.clamp(0.0, float(vertex_count - 1))
    best = index
    score = sum(direction[k] * vertex[k].index_select(0, index) for k in range(3))
    for neighbor, on in zip(neighbors, enabled, strict=True):
        candidate = neighbor.index_select(0, index).clamp(0.0, float(vertex_count - 1))
        candidate_score = sum(direction[k] * vertex[k].index_select(0, candidate) for k in range(3))
        take = (on.index_select(0, index) > 0.5) & (candidate_score > score)
        score = AbstractTensor.where(take, candidate_score, score)
        best = AbstractTensor.where(take, candidate, best)
    return best, score


@dataclass(frozen=True)
class HullSupportIndex:
    surface: IndexedMeshSurface
    grid: int
    seed: np.ndarray
    neighbors: tuple[np.ndarray, ...]
    enabled: tuple[np.ndarray, ...]

    @classmethod
    def from_surface(cls, surface: IndexedMeshSurface, *, grid=16):
        if not isinstance(surface, IndexedMeshSurface) or type(grid) is not int or not 2 <= grid <= 64:
            raise ValueError("a closed indexed surface and bounded polar grid are required")
        points = np.asarray(surface.vertices, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
            raise ValueError("convex hull needs at least four finite vertices")
        scale = float(np.max(np.linalg.norm(points - points.mean(axis=0), axis=1)))
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("convex hull has no spatial extent")
        # Every authored triangle must bound every source point on its inner
        # halfspace. This refuses concavity rather than calling a proxy hull
        # exact. Chunking avoids a face-by-vertex matrix of the whole scene.
        for triangle in surface.triangles:
            a, b, c = points[list(triangle)]
            normal = np.cross(b - a, c - a)
            length = float(np.linalg.norm(normal))
            if length <= scale * scale * 1e-12:
                raise ValueError("convex hull has a degenerate authored triangle")
            if np.max((points - a) @ normal) > length * scale * 1e-6:
                raise ValueError("authored surface is not convex")
        rows = [set() for _ in points]
        for a, b in surface.edges:
            rows[a].add(b)
            rows[b].add(a)
        degree = max(map(len, rows))
        neighbor_columns = []
        enabled_columns = []
        for slot in range(degree):
            neighbor_columns.append(np.asarray(
                [sorted(row)[slot] if slot < len(row) else i for i, row in enumerate(rows)], dtype=np.float32))
            enabled_columns.append(np.asarray([float(slot < len(row)) for row in rows], dtype=np.float32))
        seeds = []
        for row in range(grid):
            for col in range(grid):
                u, v = 2.0 * (col + .5) / grid - 1.0, 2.0 * (row + .5) / grid - 1.0
                z = 1.0 - abs(u) - abs(v)
                x, y = u, v
                if z < 0:
                    x, y = (1 - abs(v)) * (1 if u >= 0 else -1), (1 - abs(u)) * (1 if v >= 0 else -1)
                direction = np.asarray((x, y, z), dtype=np.float64)
                direction /= np.linalg.norm(direction)
                seeds.append(int(np.argmax(points @ direction)))
        return cls(surface, grid, np.asarray(seeds, dtype=np.float32),
                   tuple(neighbor_columns), tuple(enabled_columns))
