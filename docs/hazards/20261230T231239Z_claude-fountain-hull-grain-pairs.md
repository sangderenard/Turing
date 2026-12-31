# 2026-12-30 23:12Z — fountain3d settle spring follows the contact point's slip; the compiled pose test

Follows 20261230T220738Z, which left a sphere resting on a cube spinning in place.

## Cause of the resting spin

The settle spring damped, and anchored, the grain's CENTRE velocity relative to its support. Two places did this:

- `_contact` tallied `vr`;
- `pair_point` passed the centres' relative velocity as `tally_velocity`.

But the spring pushes at the contact point, and the friction it shares the grip with acts on the contact point's slip
(`vr - spin_slip`).

For a sphere spinning in place, the centre is still while the contact point slides. Friction opposes the slide. The spring then
holds the centre against that friction with an equal force at the same point, so the two torques cancel and the spin never
decays. Measured compiled (eigen, 96 steps): the centre stayed still, the spin stayed at -0.2 rad/s, and the contact point slid
at 1.8 mm/s.

## Change (examples/meowdoku/fountain3d.py)

The tally's velocity is the contact point's relative velocity:

- `_contact` tallies `vr - spin_slip`;
- `point_contact` defaults `tally_velocity` to its `point_velocity` (centre plus spin times arm);
- `pair_point` no longer overrides it.

In a pair, both lanes evaluate the same contact point, so the two springs stay equal and opposite. The spring now holds what
static friction holds, the contact point. A rolling grain's anchor rides along, and a slipping contact is held.

## Compiled receipts (eigen, LawPiece's default; this branch with 36c3bfb3)

| case | result |
|---|---|
| unequal pair 1:2, 25 steps, spring on | momentum kept to 2.3e-16 linear, 2.9e-16 angular |
| unequal pair 1:2, 25 steps, spring off | momentum kept to 3.4e-16 linear, 1.5e-16 angular; vx at step 25 differs from spring on by 0.03 m/s |
| two spinning cubes colliding in mid-air, 96 steps | momentum kept to 3.1e-16 linear, 1.1e-13 angular |
| flush cube stack, 96 steps | settles: kinetic energy 1.7e-14 |
| sphere on cube | spin in place gone, but the sphere ROLLS (below) |

`tests/test_meowdoku_fountain3d_pose_compiled.py` is new. It runs native products only and skips if none can be made; the NumPy
fallback is refused. It covers:

- the checkout's own compiler is the one used;
- the unequal pair: an impulse on each grain, a tangential velocity that differs between spring on and off, and momentum kept
  in both runs (codex, d590bb8e comments 2687 and 2689);
- the flush stack.

Result: 3 passed, 1 xfailed (strict, the sphere case below). It runs in about 5 s with the products cached, or about 45 s per
product to build.

## Open: rolling resistance has no static hold (owner's decision)

The cube's corners are springs, so the off-centre sphere tilts the cube 0.14 degrees toward itself. Measured at step 300: cube
qz -0.0012; the sphere has moved from x 0.0010 to 0.0015 and rolls at 1.3 mm/s with w_z = -v/r.

The sphere rolls down that slope, and the further it rolls off-centre the more it loads the cube. Rolling resistance is
`roll N reff tanh(w / WREF)`: below `WREF` it is proportional to the spin. Like the friction before the settle spring, it slows
rolling but never holds a grain on a slope.

The old centre-anchored spring hid this, by holding the centre still as a side effect. A held rolling counterpart (a stored
twist, capped at `roll N reff`) is the analogue of the settle spring. It is not built: whether the settle spring should hold turn
is the owner's call.
