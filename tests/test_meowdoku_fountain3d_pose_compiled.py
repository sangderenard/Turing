"""The fountain3d pose law (hull grains, settle spring) run as its NATIVE product only.

The owner, 2026-12-30: only compiled AbstractTensor runs; the law is never stepped eagerly.  Every case below steps
``LawPiece``'s compiled product (the lane ``MEOWDOKU_LAW`` names, eigen by default) and skips if no native product can
be made: the NumPy fallback is refused, never used.  One product per law configuration (about 45 s each to build).

Codex's conditions (review d590bb8e, comments 2687 and 2689; ticket 9c41ecb1): a conservation check passes trivially when
no contact fires, and ordinary collision forces change both velocities even with the settle spring disconnected.  So the
unequal pair asserts an impulse on EACH grain, a tangential velocity that differs between spring on and off, and kept
momentum in both runs.

Measured first at turing 16084143 plus this file's law change (the settle spring on the contact point's slip), eigen.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from meowdoku import fountain3d as F  # noqa: E402

NATIVE = ("eigen", "fast", "develop", "prove", "deploy")
CUBE = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64) / np.sqrt(3.0)
SHAPE = np.eye(3) * (2.0 / 9.0)
LAW_SHAPE = F._f32(SHAPE)


def _quat(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.append(axis * np.sin(angle / 2), np.cos(angle / 2))


def _rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class _Whole(np.ndarray):
    """Whole-number arithmetic with ``.floor()``: the law's own species hash, evaluated on two ids (no law step)."""

    def floor(self):
        return np.floor(np.asarray(self)).view(_Whole)


def _columns(hulls):
    cols = dict(F.initial_columns(2, mix=1.0, pose=True, inertia_shapes=[SHAPE] * 4))
    for s in range(4):
        cols[f"r{s}"], cols[f"irr{s}"], cols[f"rho{s}"] = cols["r0"], np.float64(0.0), np.float64(1.0)
    for name in ("spin_drag", "fl_mu", "fl_rho", "temp", "hertz", "coh"):
        cols[name] = np.float64(0.0)
    cols["age"] = np.array([100.0, 100.0])
    return cols


def _place(cols, p, v, w, q):
    for k, name in enumerate(("x", "y", "z")):
        cols[name] = np.array([p[0][k], p[1][k]])
        cols[F.ANCHOR_STATE[k]] = cols[name].copy()
    for k, name in enumerate(("vx", "vy", "vz")):
        cols[name] = np.array([v[0][k], v[1][k]])
    for k, name in enumerate(("wx", "wy", "wz")):
        cols[name] = np.array([w[0][k], w[1][k]])
    for k, name in enumerate(F.QUAT_STATE):
        cols[name] = np.array([q[0][k], q[1][k]])


_PRODUCTS = {}


def _compiled(hulls_key, hulls, cols):
    """The native product of the pose law with ``hulls`` (built once per configuration), or a skip."""
    if hulls_key not in _PRODUCTS:
        piece = F.make_piece(2, active=2, pose=True, hulls=hulls)
        try:
            piece.compile(cols)
        except Exception as exc:  # no toolchain: skip with the reason, never fall back
            pytest.skip(f"no native fountain3d product: {type(exc).__name__}: {exc}")
        if getattr(piece, "lane", None) not in NATIVE:
            pytest.skip(f"fountain3d law not compiled natively (lane {getattr(piece, 'lane', None)}); the NumPy fallback is refused")
        _PRODUCTS[hulls_key] = piece
    return _PRODUCTS[hulls_key]


def _run(piece, cols, steps):
    names = F.STATE + F.POSE_STATE + ("rs",)
    state = {k: np.array(v, dtype=np.float64) for k, v in cols.items()}
    history = []
    for _ in range(steps):
        out = F.run_frames(piece, {**cols, **{k: state[k] for k in names}}, 1)
        for k in names:
            state[k] = np.asarray(out[k], dtype=np.float64)
        history.append({k: state[k].copy() for k in names})
    return history


def _momenta(state, masses, radius):
    P, L = np.zeros(3), np.zeros(3)
    for i in range(2):
        p = np.array([state[k][i] for k in ("x", "y", "z")])
        v = np.array([state[k][i] for k in ("vx", "vy", "vz")])
        w = np.array([state[k][i] for k in ("wx", "wy", "wz")])
        R = _rot([state[k][i] for k in F.QUAT_STATE])
        P += masses[i] * v
        L += masses[i] * np.cross(p, v) + masses[i] * radius * radius * (R @ LAW_SHAPE @ R.T) @ w
    return P, L


def test_the_compiled_law_is_this_checkouts():
    """``examples/meowdoku`` puts its own repository root first on ``sys.path``: the compiler that builds the product is this one."""
    import src.compiler.ssa_llvm_backend as backend
    assert Path(backend.__file__).resolve().is_relative_to(ROOT)
    assert Path(F.__file__).resolve().is_relative_to(ROOT)


def _unequal_pair(spring, turn=1.0):
    """Two cubes, masses 1:2 through the species densities, colliding in mid-air with gravity off: the collision is
    isolated over its 25-step window, and their contact slides at a tangential speed below the grip."""
    cols = _columns([CUBE] * 4)
    for name in ("grav_x", "grav_y", "grav_z"):
        cols[name] = np.float64(0.0)
    u = np.asarray(F._mix(np.array([0.0, 1.0]).view(_Whole), 1237.0, 5.0), dtype=float)
    split = 0.5 * (u[0] + u[1])
    cols["wt0"], cols["wt1"], cols["wt2"], cols["wt3"] = np.float64(split), np.float64(1.0 - split), np.float64(0.0), np.float64(0.0)
    cols["rho0"], cols["rho1"] = np.float64(1.0), np.float64(2.0)
    rho = np.where(np.arange(2) == int(np.argmin(u)), 1.0, 2.0)
    radius = float(cols["r0"])
    masses = rho * 4.0 / 3.0 * np.pi * radius ** 3
    mid = 0.5 * float(cols["rows"]) * float(cols["cell"])
    _place(cols, ((-0.0088, mid + 0.003, 0.0), (0.0088, mid - 0.002, 0.001)),
           ((0.15, 0.0, 0.0), (-0.15, 0.02, 0.0)), ((0.0, 3.0, 1.0), (-2.0, 0.0, 4.0)),
           (_quat([1, 1, 0], 0.4), _quat([0, 1, 1], -0.7)))
    cols["settle_spring"] = np.float64(spring)
    cols["settle_turn"] = np.float64(turn)
    return cols, masses, radius


def test_unequal_pair_impulse_spring_effect_and_momentum():
    """Momentum kept with the settle spring and the held turn on (the default), and with both off."""
    runs = {}
    for spring in (1.0, 0.0):
        cols, masses, radius = _unequal_pair(spring, turn=spring)
        piece = _compiled("cubes", [CUBE] * 4, cols)
        history = _run(piece, cols, 25)
        P0, L0 = _momenta(cols, masses, radius)
        for state in history:
            P, L = _momenta(state, masses, radius)
            assert np.linalg.norm(P - P0) <= 1e-12 * np.linalg.norm(P0), (spring, P - P0)
            assert np.linalg.norm(L - L0) <= 1e-10 * np.linalg.norm(L0), (spring, L - L0)
        for i in range(2):                      # an impulse on EACH grain: its own velocity changed (the sum cancels)
            dv = max(abs(state["vx"][i] - cols["vx"][i]) for state in history)
            assert dv > 1e-3, (spring, i, dv)
        runs[spring] = history
    # the settle spring is connected: some intermediate tangential (y, z) velocity differs between spring on and off
    difference = max(float(np.max(np.abs(on[k] - off[k]))) for on, off in zip(runs[1.0], runs[0.0]) for k in ("vy", "vz"))
    assert difference > 1e-9, difference


def test_flush_cube_stack_is_held_at_rest():
    cols = _columns([CUBE] * 4)
    radius = float(cols["r0"])
    h = radius / np.sqrt(3.0)
    q0 = _quat([0, 0, 1], 0.0)
    _place(cols, ((0.0, h - 1e-5, 0.0), (0.0005, 3 * h - 2e-5, 0.0)), (np.zeros(3), np.zeros(3)), (np.zeros(3), np.zeros(3)), (q0, q0))
    history = _run(_compiled("cubes", [CUBE] * 4, cols), cols, 96)
    last = history[-1]
    assert all(np.all(np.isfinite(last[k])) for k in last)
    assert abs(last["y"][1] - cols["y"][1]) < 2.0 * h * 0.05     # resting on the lower cube (a contact holds it), not fallen through
    for k in ("vx", "vy", "vz"):
        assert np.max(np.abs(last[k])) < 1e-4, (k, last[k])


def _sphere_on_cube(turn):
    hulls = [CUBE, None, None, None]
    cols = _columns(hulls)
    for s, share in enumerate((0.5, 0.5, 0.0, 0.0)):
        cols[f"wt{s}"] = np.float64(share)
    radius = float(cols["r0"])
    h = radius / np.sqrt(3.0)
    q0 = _quat([0, 0, 1], 0.0)
    _place(cols, ((0.0, h - 1e-5, 0.0), (0.001, 2 * h + radius + 0.0003, 0.0)), (np.zeros(3), np.zeros(3)), (np.zeros(3), np.zeros(3)), (q0, q0))
    cols["settle_turn"] = np.float64(turn)
    # every SPECIES has rolling resistance 0, and the held turn holds up to the rolling resistance: give both grains some (the slope torque
    # of the cube's 0.14 degree tilt is 0.0024 m g r)
    cols["roll0"] = cols["roll1"] = np.float64(0.02)
    return hulls, cols, radius


def test_sphere_resting_on_cube_comes_to_rest_spin_included():
    """The sphere lands off-centre on a cube.  With the settle spring on the centre's motion instead of the contact point's slip, it held its
    centre still but spun on at -0.2 rad/s (eigen, 2026-12-30).  With the contact point's slip and no held turn, it rolled off the cube's
    0.14 degree tilt (2.2 mm/s by step 480, growing).  With the held turn it stays."""
    hulls, cols, radius = _sphere_on_cube(1.0)
    history = _run(_compiled("cube_sphere", hulls, cols), cols, 480)
    last = history[-1]
    assert all(np.all(np.isfinite(last[k])) for k in last)
    for k in ("vx", "vy", "vz"):
        assert np.max(np.abs(last[k])) < 1e-4, (k, last[k])
    spin = max(float(np.max(np.abs(last[k]))) for k in ("wx", "wy", "wz"))
    assert spin * radius < 1e-4, spin                              # neither sliding nor rolling
    assert abs(last["x"][1] - cols["x"][1]) < 0.1 * radius         # still where it landed


def test_held_turn_is_a_switch():
    """``settle_turn`` 0 is the law without the held turn: the same sphere then rolls (the switch is connected and exactly off)."""
    hulls, cols, radius = _sphere_on_cube(0.0)
    last = _run(_compiled("cube_sphere", hulls, cols), cols, 480)[-1]
    assert max(float(np.max(np.abs(last[k]))) for k in ("vx", "vz")) > 1e-4
