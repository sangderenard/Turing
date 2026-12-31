"""The fountain law's POSE VARIANT: each grain carries an orientation and turns under its own inertia tensor.

Eager AbstractTensor runs only (about a second a step), so the runs are short.  The contacts are the sphere's in this
variant; what is held here is the torque update and the quaternion: the sphere's tensor gives the sphere law, a free
grain with unequal moments keeps its world angular momentum while its spin vector moves, and the default law's
argument lists are the ones it had."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from meowdoku import fountain3d as F  # noqa: E402
from meowdoku.studio_rigid_dynamics import _rotation  # noqa: E402


def test_the_default_and_body_argument_lists_are_unchanged_and_the_pose_lists_extend_them():
    assert F.law_layout() == (F.STATE, F.ARGUMENTS, F.OUTPUTS)
    assert F.law_layout(body=True) == (F.STATE + F.BODY_STATE, F.BODY_ARGUMENTS, F.BODY_OUTPUTS)
    state, arguments, outputs = F.law_layout(pose=True)
    assert state == F.STATE + F.POSE_STATE
    assert arguments == state + F.CONSTANTS + F.UNIFORMS + F.POSE_UNIFORMS
    assert outputs[:len(state)] == tuple(f"{name}_next" for name in state) and outputs[len(state):] == F.OUTPUTS[len(F.STATE):]
    assert len(F.POSE_UNIFORMS) == 9 * len(F.SPECIES) + 2 and F.POSE_UNIFORMS[-2:] == ("settle_spring", "settle_turn")
    assert F.POSE_STATE == F.QUAT_STATE + F.ANCHOR_STATE + F.TWIST_STATE


def test_an_inertia_shape_must_be_a_symmetric_positive_definite_tensor_per_species():
    sphere = F.pose_uniforms()
    assert all(sphere[f"inertia_{i}{j}_{s}"] == (float(np.float32(F.SPHERE_INERTIA)) if i == j else 0.0)
               for s in range(len(F.SPECIES)) for i in range(3) for j in range(3))
    good = np.diag([0.2, 0.45, 0.6])
    with pytest.raises(ValueError, match="one inertia shape per species"):
        F.pose_uniforms([good])
    with pytest.raises(ValueError, match="symmetric and positive definite"):
        F.pose_uniforms([good, good, good, np.array([[0.4, 0.1, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 0.4]])])
    with pytest.raises(ValueError, match="symmetric and positive definite"):
        F.pose_uniforms([good, good, good, np.diag([0.4, 0.4, -0.1])])
    with pytest.raises(ValueError, match="pose variant"):
        F.initial_columns(4, inertia_shapes=[good] * 4)
    with pytest.raises(ValueError, match="spring graph"):
        F.make_law(4, sdf=False, spring_slots=1, pair_contacts=False, pose=True)


CUBE = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64) / np.sqrt(3.0)   # circumradius 1
CUBE_SHAPE = np.eye(3) * (2.0 / 9.0)                                           # a cube's I / (m R^2), R its circumradius


def test_a_hull_per_species_needs_the_pose_and_the_flat_walls():
    hulls = [CUBE, None, CUBE, None]
    table = F.hull_table(hulls)
    assert table[1] is None and table[3] is None and len(table[0]) == 8 and table[0] == table[2]
    with pytest.raises(ValueError, match="per species"):
        F.hull_table([CUBE])
    with pytest.raises(ValueError, match="at least four finite vertices"):
        F.hull_table([CUBE[:3], None, None, None])
    with pytest.raises(ValueError, match="pose=True"):
        F.make_law(4, sdf=False, hulls=hulls)
    with pytest.raises(ValueError, match="flat walls only"):
        F.make_law(4, pose=True, hulls=hulls)                                  # sdf=True: a curved wall is not a plane
    with pytest.raises(ValueError, match="flat walls only"):
        F.make_law(4, sdf=False, body=True, pose=True, hulls=hulls)
    assert F.make_piece(4, pose=True, hulls=hulls).entry != F.make_piece(4, pose=True).entry      # the vertices are constants of the law


def _one_cube_on_the_floor(tilt_degrees: float, hulls, **overrides) -> tuple[dict, float]:
    """One live grain of radius ``r0`` (every species made that size) turned ``tilt_degrees`` about z, its lowest hull vertices just in the floor."""
    columns = dict(F.initial_columns(2, mix=1.0, pose=True, inertia_shapes=[CUBE_SHAPE] * len(F.SPECIES)))
    for s in range(len(F.SPECIES)):
        columns[f"r{s}"], columns[f"irr{s}"] = columns["r0"], np.float64(0.0)
    for name in ("spin_drag", "fl_mu", "fl_rho", "temp", "hertz", "coh"):
        columns[name] = np.float64(0.0)
    columns.update({name: np.float64(value) for name, value in overrides.items()})
    radius = float(columns["r0"])
    half = np.radians(tilt_degrees) / 2.0
    quaternion = (0.0, 0.0, np.sin(half), np.cos(half))
    rotation = np.array([[float(c) for c in row] for row in _rotation(quaternion)])
    depth = float(-columns["grav_y"]) / float(columns["omega"]) ** 2              # where ONE wall's spring (omega^2 m) carries the weight
    height = -min((rotation @ vertex)[1] for vertex in CUBE) * radius - depth
    columns.update(x=np.array([0.0, 0.0]), y=np.array([height, 0.0]), z=np.array([0.0, 0.0]), age=np.array([100.0, 0.0]),
                   qz=np.array([quaternion[2], 0.0]), qw=np.array([quaternion[3], 0.0]), sy=np.array([height, 0.0]))
    return columns, radius


def test_a_hull_on_its_edge_is_turned_by_the_walls_normal_force_and_a_sphere_is_not():
    """A cube tilted 20 degrees about z with its lower edge on the floor: the floor pushes up at the edge, off the line through the centre.
    That NORMAL force is a torque on a hull (friction off here, so nothing else can turn it); on a sphere it passes through the centre."""
    hulls = [CUBE] * len(F.SPECIES)
    frictionless = {f"mu{s}": 0.0 for s in range(len(F.SPECIES))}
    columns, _radius = _one_cube_on_the_floor(20.0, hulls, **frictionless)
    cube = F.run_frames(F.make_piece(2, active=1, pose=True, hulls=hulls), columns, 8)
    assert float(cube["wz"][0]) < -1.0 and abs(float(cube["wx"][0])) < 1.0e-9 and abs(float(cube["wy"][0])) < 1.0e-9
    turned = 2.0 * np.degrees(np.arctan2(float(cube["qz"][0]), float(cube["qw"][0])))
    assert 15.0 < turned < 19.9                                                # it is falling onto its face
    assert abs(float(cube["x"][0])) < 1.0e-12 and float(cube["n_nan"][0]) == 0   # no friction: nothing pushes it sideways
    sphere = F.run_frames(F.make_piece(2, active=1, pose=True), columns, 8)     # the same state under the sphere contact
    assert all(float(sphere[name][0]) == 0.0 for name in ("wx", "wy", "wz"))


def test_a_hull_flat_on_the_floor_rests_as_one_wall_contact():
    """Face down, four corners in the floor.  Each corner's spring is ``omega^2`` x the corner's own effective mass (m / 4 here: the body can
    also turn about its centre), so together they are ONE wall's spring and dashpot: the cube rests at the depth a sphere would, ``g / omega^2``,
    and stays there.  (With the whole mass at every corner the four dashpots pass the explicit step's bound and the cube is thrown off the floor.)"""
    hulls = [CUBE] * len(F.SPECIES)
    columns, radius = _one_cube_on_the_floor(0.0, hulls)
    out = F.run_frames(F.make_piece(2, active=1, pose=True, hulls=hulls), columns, 8)
    assert all(float(out[name][0]) == 0.0 for name in ("wx", "wy", "wz", "qx", "qy", "qz")) and float(out["qw"][0]) == 1.0
    assert abs(float(out["y"][0]) - float(columns["y"][0])) < 1.0e-6 * radius and abs(float(out["vy"][0])) < 1.0e-7


def _row_on_the_floor(columns: dict, n: int) -> dict:
    """``n`` live grains in a staggered row on the floor, overlapping it and each other, each spinning: contacts with friction from step one."""
    columns = dict(columns)
    radius = float(columns["r3"])
    k = np.arange(n, dtype=np.float64)
    columns["x"] = (k - (n - 1) / 2.0) * 0.85 * radius
    columns["y"] = 0.8 * radius + (k % 2) * 1.2 * radius
    columns["z"] = 1.0e-4 * (k - 3.5)
    columns["vx"], columns["vy"], columns["vz"] = 0.05 * np.cos(k), 0.0 * k, 0.01 * np.sin(k)
    columns["wx"], columns["wy"], columns["wz"] = 5.0 * np.sin(1.3 * k), 3.0 * np.cos(0.7 * k), 20.0 * np.cos(k)
    columns["age"] = 100.0 + 0.0 * k
    if "qw" in columns:
        columns["qw"] = 1.0 + 0.0 * k
        columns["settle_spring"] = np.float64(0.0)          # the spring off: the pose law's motion is then the plain law's, exactly
        for s in range(len(F.SPECIES)):                      # the sphere's shape as the EXACT double the sphere law multiplies by
            for i in range(3):
                columns[f"inertia_{i}{i}_{s}"] = np.float64(F.SPHERE_INERTIA)
    return columns


def test_the_spheres_tensor_gives_the_sphere_law_while_the_quaternion_turns():
    n, steps = 8, 12
    start_spin = 20.0 * np.cos(np.arange(n))
    plain = F.run_frames(F.make_piece(n), _row_on_the_floor(F.initial_columns(n, mix=1.0), n), steps)
    posed = F.run_frames(F.make_piece(n, pose=True), _row_on_the_floor(F.initial_columns(n, mix=1.0, pose=True), n), steps)
    assert plain["n_live"][0] == posed["n_live"][0] == n and posed["n_nan"][0] == 0
    assert np.max(np.abs(plain["wz"] - start_spin)) > 1.0                    # the contacts did turn the grains
    for name in F.STATE:                                                      # ... and the pose law's motion is the sphere law's
        scale = float(np.max(np.abs(plain[name]))) + 1.0e-30
        assert float(np.max(np.abs(plain[name] - posed[name]))) <= 1.0e-12 * scale, name
    assert abs(float(plain["ke"][0]) - float(posed["ke"][0])) <= 1.0e-12 * float(plain["ke"][0])
    length = np.sqrt(sum(posed[name] ** 2 for name in F.QUAT_STATE))
    assert np.max(np.abs(length - 1.0)) < 1.0e-14                            # unit quaternions
    assert np.max(posed["qw"]) < 0.9999                                      # every grain has turned from (0, 0, 0, 1)


def test_a_free_grain_with_unequal_moments_keeps_its_world_angular_momentum_while_its_spin_moves():
    shape = F._f32(np.diag([0.2, 0.45, 0.6]))
    columns = F.initial_columns(2, mix=1.0, pose=True, inertia_shapes=[shape] * len(F.SPECIES))
    for name in ("grav_x", "grav_y", "grav_z", "spin_drag", "fl_mu", "fl_rho", "temp"):
        columns[name] = np.float64(0.0)                                       # nothing acts on it: no weight, no drag, no noise
    height = 0.5 * float(columns["rows"]) * float(columns["cell"])
    columns.update(x=np.array([0.0, 0.0]), y=np.array([height, 0.0]), z=np.array([0.0, 0.0]),
                   wx=np.array([3.0, 0.0]), wy=np.array([40.0, 0.0]), wz=np.array([1.0, 0.0]),
                   age=np.array([100.0, 0.0]), qw=np.array([1.0, 0.0]))
    piece = F.make_piece(2, active=1, pose=True)

    def momentum(state):
        rotation = np.array([[float(c) for c in row] for row in _rotation(tuple(state[name][0] for name in F.QUAT_STATE))])
        spin = np.array([float(state[name][0]) for name in ("wx", "wy", "wz")])
        return rotation @ shape @ rotation.T @ spin, spin

    before, spin_before = momentum(columns)
    out = F.run_frames(piece, columns, 16)
    after, spin_after = momentum(out)
    assert np.linalg.norm(after - before) <= 1.0e-13 * np.linalg.norm(before)
    assert np.linalg.norm(spin_after - spin_before) > 1.0                    # the spin vector precesses: it is not held fixed
    assert abs(np.sqrt(sum(float(out[name][0]) ** 2 for name in F.QUAT_STATE)) - 1.0) < 1.0e-14
    assert float(out["x"][0]) == 0.0 and float(out["y"][0]) == height and float(out["vy"][0]) == 0.0      # it touched nothing
    parked = tuple(name for name in F.STATE if name != "age") + F.POSE_STATE                              # (every id's age advances)
    assert all(float(out[name][1]) == 0.0 for name in parked), {name: float(out[name][1]) for name in parked}   # the parked id stays the zero state


# ---------------------------------------------------------------- grain pairs with hulls
def test_the_pair_table_holds_each_hulls_vertices_and_face_planes_padded_to_one_count():
    vertices, planes, carries = F.hull_pair_table(F.hull_table([CUBE, None, CUBE, None]))
    assert carries == (1.0, 0.0, 1.0, 0.0)
    assert [len(v) for v in vertices] == [8] * 4 and [len(p) for p in planes] == [6] * 4     # 12 triangles are 6 planes
    assert vertices[1] == (F._NO_VERTEX,) * 8 and planes[1] == (F._NO_PLANE,) * 6
    for nx, ny, nz, offset, real in planes[0]:
        assert real == 1.0 and abs(np.hypot(np.hypot(nx, ny), nz) - 1.0) < 1e-6
        assert abs(offset - 1.0 / np.sqrt(3.0)) < 1e-6
    with pytest.raises(ValueError, match="beyond the grain radius"):
        F.hull_pair_table(F.hull_table([CUBE * 1.5, None, None, None]))


def _two_cubes(placements, gravity=True):
    """Two live cube grains (every species a cube of radius ``r0``, density 1), at ``placements``: ((centre, velocity, spin, quaternion), x2)."""
    columns = dict(F.initial_columns(2, mix=1.0, pose=True, inertia_shapes=[CUBE_SHAPE] * len(F.SPECIES)))
    for s in range(len(F.SPECIES)):
        columns[f"r{s}"], columns[f"irr{s}"], columns[f"rho{s}"] = columns["r0"], np.float64(0.0), np.float64(1.0)
    for name in ("spin_drag", "fl_mu", "fl_rho", "temp", "hertz", "coh") + (() if gravity else ("grav_x", "grav_y", "grav_z")):
        columns[name] = np.float64(0.0)
    for k, name in enumerate(("x", "y", "z")):
        columns[name] = np.array([p[0][k] for p in placements])
    for k, name in enumerate(("vx", "vy", "vz")):
        columns[name] = np.array([p[1][k] for p in placements])
    for k, name in enumerate(("wx", "wy", "wz")):
        columns[name] = np.array([p[2][k] for p in placements])
    for k, name in enumerate(F.QUAT_STATE):
        columns[name] = np.array([p[3][k] for p in placements])
    for k, name in enumerate(F.ANCHOR_STATE):                 # each anchor where its grain is placed
        columns[name] = np.array([p[0][k] for p in placements])
    columns["age"] = np.array([100.0, 100.0])
    return columns, float(columns["r0"])


def _turn(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return tuple(axis * np.sin(angle / 2)) + (np.cos(angle / 2),)


def test_two_hulls_colliding_in_free_space_keep_their_momentum_and_lose_energy():
    """Two turned, spinning cubes meet in mid-air with no gravity and no fluid.  Each lane writes only the forces on its own grain, so the
    pair's linear and angular momentum are kept only if the two lanes' contacts are equal and opposite; the contact damps, so no energy is gained."""
    probe = dict(F.initial_columns(2, mix=1.0, pose=True, inertia_shapes=[CUBE_SHAPE] * len(F.SPECIES)))
    mid = 0.5 * float(probe["rows"]) * float(probe["cell"])
    columns, radius = _two_cubes((((-0.0088, mid + 0.003, 0.0), (0.15, 0.0, 0.0), (0.0, 3.0, 1.0), _turn((1, 1, 0), 0.4)),
                                  ((0.0088, mid - 0.002, 0.001), (-0.15, 0.02, 0.0), (-2.0, 0.0, 4.0), _turn((0, 1, 1), -0.7))), gravity=False)
    shape = F._f32(CUBE_SHAPE)                                               # the tensor the law holds
    mass = 4.0 / 3.0 * np.pi * radius ** 3

    def momentum(state):
        linear, angular = np.zeros(3), np.zeros(3)
        for i in range(2):
            p = np.array([float(state[k][i]) for k in ("x", "y", "z")]); v = np.array([float(state[k][i]) for k in ("vx", "vy", "vz")])
            w = np.array([float(state[k][i]) for k in ("wx", "wy", "wz")])
            rotation = np.array([[float(c) for c in row] for row in _rotation(tuple(float(state[k][i]) for k in F.QUAT_STATE))])
            linear += mass * v
            angular += mass * np.cross(p, v) + mass * radius ** 2 * (rotation @ shape @ rotation.T) @ w
        return linear, angular

    def energy(state):
        return sum(0.5 * mass * sum(float(state[k][i]) ** 2 for k in ("vx", "vy", "vz"))
                   + 0.5 * mass * radius ** 2 * float(shape[0, 0]) * sum(float(state[k][i]) ** 2 for k in ("wx", "wy", "wz")) for i in range(2))

    piece = F.make_piece(2, active=2, pose=True, hulls=[CUBE] * len(F.SPECIES))
    linear0, angular0 = momentum(columns)
    out = F.run_frames(piece, columns, 10)
    linear, angular = momentum(out)
    assert float(np.max(np.abs([float(out["vx"][i]) - float(columns["vx"][i]) for i in range(2)]))) > 0.01      # they did collide
    assert np.linalg.norm(linear - linear0) <= 1e-13 * np.linalg.norm(linear0)
    assert np.linalg.norm(angular - angular0) <= 1e-12 * np.linalg.norm(angular0)
    assert energy(out) < energy(columns)
    assert float(out["n_nan"][0]) == 0.0


def test_a_hull_set_flush_on_another_is_carried_by_it():
    """A cube resting flush on a cube.  Its corners lie on the lower cube's side planes: the first form of the pair contact (each vertex leaving
    by its nearest face) gave them no overlap at any depth and the upper cube fell through.  Here it is held: the gap between the centres
    closes by the pair contact's compression under one cube's weight (2 g / omega^2: the pair's effective mass is the reduced mass, as the sphere
    pair's is) and no more, where in these 12 steps a fall-through closes it by about 0.5 mm."""
    columns, radius = _two_cubes((((0.0, radius_half() - 1e-5, 0.0), (0, 0, 0), (0, 0, 0), (0, 0, 0, 1.0)),
                                  ((0.0005, 3 * radius_half() - 2e-5, 0.0), (0, 0, 0), (0, 0, 0), (0, 0, 0, 1.0))))
    out = F.run_frames(F.make_piece(2, active=2, pose=True, hulls=[CUBE] * len(F.SPECIES)), columns, 12)
    compression = 2.0 * float(-columns["grav_y"]) / float(columns["omega"]) ** 2
    gap = float(out["y"][1]) - float(out["y"][0])
    assert gap > 2.0 * radius_half() - 3.0 * compression, (gap, 2.0 * radius_half(), compression)
    assert float(out["n_nan"][0]) == 0.0


def radius_half():
    """Half the edge of the test cube (its circumradius is the grain radius ``r0``)."""
    return float(F.initial_columns(2, mix=1.0)["r0"]) / np.sqrt(3.0)


@pytest.mark.parametrize("sphere", [0, 1])
@pytest.mark.parametrize("offset", [(.76, .74, 0), (.9, 0, 0), (.72, .54, 0), (.3, .6, .6)],
                         ids=["gap", "face", "edge", "corner"])
def test_sphere_against_rotated_finite_cube(sphere, offset):
    """The plane foot can miss the face. Check both lanes and the point's effective mass."""
    a = 1.0 / np.sqrt(3.0)
    turn = _turn((0, 0, 1), np.arctan2(4, 3))
    rotation = np.array([[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]])
    rest = ((0., 0., 0.),) * 3 + (turn,)
    columns, radius = _two_cubes((rest, rest), gravity=False)
    # Hashes for ids 0 and 1 fall on opposite sides of the equal weight split.
    ids = F.AbstractTensor.get_tensor(np.arange(2, dtype=np.float64))
    draws = F._mix(ids, 1237.0, 5.0).numpy()
    assert float(draws[0]) < .5 < float(draws[1])
    for s in range(len(F.SPECIES)):
        columns[f"wt{s}"] = np.float64(s < 2)
    hulls = [CUBE, CUBE, None, None]
    hulls[sphere] = None
    piece = F.make_piece(2, active=2, pose=True, hulls=hulls)
    mid = .5 * float(columns["rows"]) * float(columns["cell"])
    centre = np.where(np.array(offset) > 0, a, 0.) + offset
    for name, component in zip(("x", "y", "z"), rotation @ centre, strict=True):
        columns[name][:] = mid if name == "y" else 0.
        columns[name][sphere] += radius * component
    out = F.run_frames(piece, columns, 1)
    velocity = np.array([out[k] for k in ("vx", "vy", "vz")]).T
    assert float(out["n_nan"][0]) == 0.0
    np.testing.assert_allclose(velocity.sum(axis=0), 0., atol=1e-12)

    def sphere_velocity(closest):
        # Linear law at rest, equal masses. Only the cube has a moment arm.
        delta = centre - closest
        distance = np.linalg.norm(delta)
        normal = delta / distance
        lever = np.cross(closest, normal)
        inverse = 2.0 + lever @ lever / CUBE_SHAPE[0, 0]
        speed = F.DT * float(columns["omega"])**2 * radius * max(0., 1. - distance) / inverse
        return speed * (rotation @ normal)

    expected = sphere_velocity(np.clip(centre, -a, a))
    # Until 89ffe282 lands, accept only the known infinite-plane result as an
    # expected failure. Either tied plane can win at the corner.
    if not np.allclose(velocity[sphere], expected, rtol=2e-5, atol=1e-7):
        for axis in np.flatnonzero(np.array(offset) == max(offset)):
            foot = centre.copy()
            foot[axis] = a
            if np.allclose(velocity[sphere], sphere_velocity(foot), rtol=2e-5, atol=1e-7):
                pytest.xfail("89ffe282: sphere projected beyond the finite face")
    np.testing.assert_allclose(velocity[sphere], expected, rtol=2e-5, atol=1e-7)
