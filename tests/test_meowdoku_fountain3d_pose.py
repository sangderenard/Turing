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
    assert len(F.POSE_UNIFORMS) == 9 * len(F.SPECIES)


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
                   qz=np.array([quaternion[2], 0.0]), qw=np.array([quaternion[3], 0.0]))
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
    length = np.sqrt(sum(posed[name] ** 2 for name in F.POSE_STATE))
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
        rotation = np.array([[float(c) for c in row] for row in _rotation(tuple(state[name][0] for name in F.POSE_STATE))])
        spin = np.array([float(state[name][0]) for name in ("wx", "wy", "wz")])
        return rotation @ shape @ rotation.T @ spin, spin

    before, spin_before = momentum(columns)
    out = F.run_frames(piece, columns, 16)
    after, spin_after = momentum(out)
    assert np.linalg.norm(after - before) <= 1.0e-13 * np.linalg.norm(before)
    assert np.linalg.norm(spin_after - spin_before) > 1.0                    # the spin vector precesses: it is not held fixed
    assert abs(np.sqrt(sum(float(out[name][0]) ** 2 for name in F.POSE_STATE)) - 1.0) < 1.0e-14
    assert float(out["x"][0]) == 0.0 and float(out["y"][0]) == height and float(out["vy"][0]) == 0.0      # it touched nothing
    parked = tuple(name for name in F.STATE if name != "age") + F.POSE_STATE                              # (every id's age advances)
    assert all(float(out[name][1]) == 0.0 for name in parked), {name: float(out[name][1]) for name in parked}   # the parked id stays the zero state
