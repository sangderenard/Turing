"""Conservative stackless triangle broadphase for the exact Studio contact law.

The index changes only traversal order. The narrow phase still evaluates the
authored source triangle with ``studio_contacts.closest_triangle``. Each node
stores the index after its subtree, so a compiled per-particle walk needs no
recursion or dynamically sized stack.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from src.common.tensors import AbstractTensor


@dataclass(frozen=True)
class ContactNode:
    low: tuple[float, float, float]
    high: tuple[float, float, float]
    escape: int
    first: int
    count: int


@dataclass(frozen=True)
class ContactTriangleIndex:
    triangles: tuple
    source_ids: tuple[str, ...]
    groups: tuple[str, ...]
    owners: tuple[str, ...]
    bounds: tuple
    nodes: tuple[ContactNode, ...]
    leaf_ids: tuple[int, ...]

    @classmethod
    def from_packet(cls, packet, *, leaf_size=16):
        if type(leaf_size) is not int or not 1 <= leaf_size <= 16:
            raise ValueError("contact leaf size must fit the compiled triangle lane")
        triangles, source_ids, groups, owners = [], [], [], []
        for part in packet.get("parts", ()):
            vertices = part["vertices"]
            group = part.get("contactGroup", "environment")
            owner = part.get("bodyId", part.get("id"))
            if not isinstance(group, str) or not group or not isinstance(owner, str) or not owner:
                raise ValueError("contact source needs a group and stable owner")
            for indices, source in zip(part["triangles"], part["sourceTriangleIds"], strict=True):
                if len(indices) != 3 or any(type(i) is not int or not 0 <= i < len(vertices) for i in indices):
                    raise ValueError("contact index needs exact source triangle indices")
                triangle = tuple(tuple(float(np.float32(value)) for value in vertices[i]) for i in indices)
                if any(len(point) != 3 or not all(math.isfinite(v) for v in point) for point in triangle):
                    raise ValueError("contact index needs finite native-f32 triangles")
                triangles.append(triangle)
                source_ids.append(source)
                groups.append(group)
                owners.append(owner)
        if not triangles or len(set(source_ids)) != len(source_ids):
            raise ValueError("contact index needs distinct nonempty source triangles")
        bounds = []
        for triangle in triangles:
            low = tuple(float(np.nextafter(np.float32(min(point[k] for point in triangle)),
                                           np.float32(-math.inf))) for k in range(3))
            high = tuple(float(np.nextafter(np.float32(max(point[k] for point in triangle)),
                                            np.float32(math.inf))) for k in range(3))
            bounds.append((low, high))
        nodes: list[ContactNode | None] = []
        leaf_ids: list[int] = []

        def build(ids):
            at = len(nodes)
            nodes.append(None)
            low = tuple(min(bounds[i][0][k] for i in ids) for k in range(3))
            high = tuple(max(bounds[i][1][k] for i in ids) for k in range(3))
            if len(ids) <= leaf_size:
                first = len(leaf_ids)
                leaf_ids.extend(ids)
                nodes[at] = ContactNode(low, high, len(nodes), first, len(ids))
            else:
                centers = tuple(tuple((bounds[i][0][k] + bounds[i][1][k]) * .5 for k in range(3)) for i in ids)
                axis = max(range(3), key=lambda k: max(c[k] for c in centers) - min(c[k] for c in centers))
                ids = sorted(ids, key=lambda i: ((bounds[i][0][axis] + bounds[i][1][axis]) * .5, i))
                half = len(ids) // 2
                build(ids[:half])
                build(ids[half:])
                nodes[at] = ContactNode(low, high, len(nodes), 0, 0)

        build(list(range(len(triangles))))
        if sorted(leaf_ids) != list(range(len(triangles))) or nodes[0].escape != len(nodes):
            raise AssertionError("contact index lost an authored triangle")
        if len(nodes) >= 2**24 or len(leaf_ids) >= 2**24:
            raise ValueError("contact index exceeds exact float32 traversal IDs")
        return cls(tuple(triangles), tuple(source_ids), tuple(groups), tuple(owners),
                   tuple(bounds), tuple(nodes), tuple(leaf_ids))

    def candidates(self, point, radius, *, groups=None, exclude_owner=None):
        """Source-order candidate IDs; every triangle within radius is present."""
        if (len(point) != 3 or not all(math.isfinite(float(v)) for v in point)
                or not math.isfinite(radius) or radius < 0):
            raise ValueError("contact query needs a finite point and radius")
        found = []
        if groups is not None:
            if isinstance(groups,str):
                raise ValueError("contact groups must be a collection of group names")
            groups=frozenset(groups)
            if not groups or any(not isinstance(group,str) or not group for group in groups):
                raise ValueError("contact groups must name authored nonempty groups")
        if exclude_owner is not None and (not isinstance(exclude_owner,str) or not exclude_owner):
            raise ValueError("excluded contact owner must be a stable owner name")
        at = 0
        while at < len(self.nodes):
            node = self.nodes[at]
            if any(point[k] < node.low[k] - radius or point[k] > node.high[k] + radius for k in range(3)):
                at = node.escape
                continue
            if node.count:
                for position in range(node.first, node.first + node.count):
                    i = self.leaf_ids[position]
                    low, high = self.bounds[i]
                    if ((groups is None or self.groups[i] in groups)
                            and (exclude_owner is None or self.owners[i] != exclude_owner)
                            and all(low[k] - radius <= point[k] <= high[k] + radius for k in range(3))):
                        found.append(i)
            at += 1
        return tuple(sorted(found))

    def tensor_columns(self, pad):
        """Native-f32 node columns for the AbstractTensor traversal kernel."""
        if type(pad) is not int or pad < len(self.nodes):
            raise ValueError("contact node table exceeds the compiled lane extent")
        values = {name: np.zeros(pad, dtype=np.float32) for name in
                  ("low_x", "low_y", "low_z", "high_x", "high_y", "high_z",
                   "escape", "first", "count")}
        for i, node in enumerate(self.nodes):
            for k, axis in enumerate("xyz"):
                values["low_"+axis][i] = node.low[k]
                values["high_"+axis][i] = node.high[k]
            values["escape"][i] = node.escape
            values["first"][i] = node.first
            values["count"][i] = node.count
        return values

    def tensor_triangle_columns(self, pad):
        """Source triangles and leaf indirection in native-f32 tensor columns."""
        if type(pad) is not int or pad < max(len(self.triangles), len(self.leaf_ids)):
            raise ValueError("contact triangle table exceeds the compiled lane extent")
        values = {f"{corner}_{axis}": np.zeros(pad, dtype=np.float32)
                  for corner in "abc" for axis in "xyz"}
        values["leaf_id"] = np.zeros(pad, dtype=np.float32)
        for i, triangle in enumerate(self.triangles):
            for corner, point in zip("abc", triangle):
                for axis, coordinate in zip("xyz", point):
                    values[f"{corner}_{axis}"][i] = coordinate
        values["leaf_id"][:len(self.leaf_ids)] = self.leaf_ids
        return values

    def source_tables(self):
        """The same BVH/leaf ordering as flat AbstractTensor source operands."""
        nodes = np.asarray([(*node.low, *node.high, node.escape, node.first, node.count)
                            for node in self.nodes], dtype=np.float64).reshape(-1)
        bounds = np.asarray([(*low, *high) for low, high in self.bounds],
                            dtype=np.float64).reshape(-1)
        return nodes, np.asarray(self.leaf_ids, dtype=np.int64), bounds


def contact_candidates_source(queries, nodes, leaf_ids, bounds, candidates, counts,
                              body_count: int, node_count: int, triangle_count: int):
    """Complete nearby-scene traversal, compiled from source control flow.

    AbstractTensor spans hold xyz/radius queries, the existing nine-column BVH,
    six-column triangle bounds, and caller-owned output storage. Each body has
    ``triangle_count`` candidate slots, so a dense scene never truncates contact
    candidates. Counts delimit live entries; stale slots are never consumed.
    All table lookups and loop continuations execute inside the native kernel.
    Group/owner selection is applied when constructing the environment packet.
    """
    body = 0
    while body < body_count:
        x = queries[body * 4]
        y = queries[body * 4 + 1]
        z = queries[body * 4 + 2]
        radius = queries[body * 4 + 3]
        at = 0
        found = 0
        while at < node_count:
            base = at * 9
            within = (x >= nodes[base] - radius and x <= nodes[base + 3] + radius
                      and y >= nodes[base + 1] - radius and y <= nodes[base + 4] + radius
                      and z >= nodes[base + 2] - radius and z <= nodes[base + 5] + radius)
            if within:
                first = int(nodes[base + 7])
                end = first + int(nodes[base + 8])
                slot = first
                while slot < end:
                    triangle = leaf_ids[slot]
                    tri = triangle * 6
                    near = (x >= bounds[tri] - radius and x <= bounds[tri + 3] + radius
                            and y >= bounds[tri + 1] - radius and y <= bounds[tri + 4] + radius
                            and z >= bounds[tri + 2] - radius and z <= bounds[tri + 5] + radius)
                    if near:
                        candidates[body * triangle_count + found] = triangle
                        found += 1
                    slot += 1
                at += 1
            else:
                at = int(nodes[base + 6])
        counts[body] = found
        body += 1
    return candidates, counts


def first_contact_leaf_tensor(point, radius, start, columns, node_count, steps):
    """Compiled stackless BVH walk: one nearby leaf and its continuation.

    All inputs except ``node_count`` and ``steps`` are AbstractTensor spans.
    Repeated calls from the returned continuation enumerate every overlapping
    leaf; a caller must continue while ``next < node_count``. This is broadphase
    only and cannot itself report a completed physics force.
    """
    if type(node_count) is not int or node_count < 1 or type(steps) is not int or steps < 1:
        raise ValueError("compiled contact traversal needs positive fixed bounds")
    at = start
    found = start * 0.0 - 1.0
    for _ in range(steps):
        index = at.clamp(0.0, float(node_count-1))
        low = tuple(columns["low_"+axis].index_select(0,index) for axis in "xyz")
        high = tuple(columns["high_"+axis].index_select(0,index) for axis in "xyz")
        escape = columns["escape"].index_select(0,index)
        leaf_count = columns["count"].index_select(0,index)
        within = at < float(node_count)
        for axis in range(3):
            within = within & (point[axis] >= low[axis] - radius) & (point[axis] <= high[axis] + radius)
        leaf = within & (leaf_count > 0.0)
        new = (found < 0.0) & leaf
        found = AbstractTensor.where(new, at, found)
        advance = AbstractTensor.where(within, at + 1.0, escape)
        at = AbstractTensor.where(found < 0.0, advance, AbstractTensor.where(new, advance, at))
    return found, at


def contact_leaf_step_tensor(point, radius, start, best_distance, best_normal,
                             best_source, nodes, triangles, node_count, steps):
    """One compiled BVH leaf and its exact source-triangle narrow phase.

    The returned continuation must be fed back until every lane reaches
    ``node_count``. Best distance/normal/source carry across those dispatches;
    no Python contact decision or truncated candidate budget is involved.
    """
    from meowdoku.studio_contacts import closest_triangle

    leaf, continuation = first_contact_leaf_tensor(point, radius, start, nodes, node_count, steps)
    safe_leaf = leaf.clamp(0.0, float(node_count - 1))
    first = nodes["first"].index_select(0, safe_leaf)
    count = nodes["count"].index_select(0, safe_leaf)
    distance, normal, source = best_distance, best_normal, best_source
    for slot in range(16):
        position = (first + float(slot)).clamp(0.0, float(triangles["leaf_id"].shape[0] - 1))
        triangle_id = triangles["leaf_id"].index_select(0, position)
        vertices = tuple(tuple(triangles[f"{corner}_{axis}"].index_select(0, triangle_id)
                               for axis in "xyz") for corner in "abc")
        candidate, direction, _, valid = closest_triangle(point, *vertices)
        take = ((leaf >= 0.0) & (float(slot) < count) & (valid > 0.0)
                & ((candidate < distance) | ((candidate == distance) & (triangle_id < source))))
        distance = AbstractTensor.where(take, candidate, distance)
        normal = tuple(AbstractTensor.where(take, direction[axis], normal[axis]) for axis in range(3))
        source = AbstractTensor.where(take, triangle_id, source)
    return continuation, distance, normal, source
