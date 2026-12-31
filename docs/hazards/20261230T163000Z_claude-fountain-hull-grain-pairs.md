# 2026-12-30 16:30Z — the settle spring: a confined-Brownian anchor per grain (claude/fountain-hull-grain-pairs)

The owner, 2026-12-30, on a resting cube that crept 0.2 mm/s ("do we have damping why is it glassy"): "let's do a
brownean+settle spring like a confined brownean", and, on the design read back to them (one anchor per grain, its pull capped
at the grain's grip, the anchor sliding after the grain past it): "Yes I think that's perfect, we can bullshit handwave the
confinement as static pressure".

## Why it was glassy

The contact law's friction opposes slip SPEED, never slip DISTANCE: the regularised `tanh(|slip| / VREF)` curve and the
per-step limit (`FRICTION_SHARE` of the slip per step) both answer a steady sideways load with a steady slow slide.  The
measured 0.2 mm/s agrees with the per-step limit's `F dt / (0.15 m)` (arithmetic, not observed in the law).

## What was built (pose variant only)

- `POSE_STATE = QUAT_STATE + ANCHOR_STATE`, the anchor `sx sy sz` per grain; `POSE_UNIFORMS` gains `settle_spring` (1 on, the
  default of `pose_uniforms`; 0 exactly off, so the pose law with a sphere's tensor is still the plain law bit for bit).
- Each contact adds to a per-grain `tally` (`_contact(..., tally, tally_velocity, tally_arm)`; `point_contact` passes it
  through): mu N, N n, |friction applied|, N x relative velocity, N, N x contact arm.
- The spring: stiffness `omega^2 m`, dashpot `2 zeta omega m`, on the stretch from the anchor with its part along the summed
  contact push removed; the pull capped at `sum mu N - sum |friction|` (so a sliding grain feels its kinetic friction, not
  twice it).  Past the cap the anchor slides after the grain, kept at the stretch the grip holds.  A placed grain's anchor is
  its placement; a parked grain's is unchanged.
- Two faults found by the tests and removed before commit:
  1. The anchor was fixed in the world: in a mid-air collision of two cubes each spring braked its cube against the world
     (linear momentum lost 2.7%).  Now the anchor RIDES WITH THE SUPPORTS (each step it moves by the grain's velocity less its
     normal-force-weighted mean velocity relative to its contacts), and the dashpot damps that relative velocity.  A pair's
     relative velocity is taken between CENTRES, so the two lanes' springs are equal and opposite.
  2. The spring pushed at the centre: two equal and opposite pushes at two centres made a twist (angular momentum lost 7.7%).
     Now it acts at the contacts' normal-force-weighted mean point (torque `arm x pull`), the same point seen from both grains.

## Receipts (eager NumPy, this commit)

- `tests/test_meowdoku_fountain3d_pose.py` + `tests/test_meowdoku_studio_rigid_dynamics.py`: 21 passed, 1 skipped (774 s),
  the mid-air collision keeping linear momentum to 1e-13 and angular to 1e-12 relative, energy falling.
- Flush cube on cube set 0.5 mm off centre, 96 steps (scratch probe `pair_probe.py stack 96`):
  - without the spring (previous commit): upper cube at x 0.540191 mm, sliding 0.155 mm/s; KE 3.7e-14.
  - with it: upper cube at x 0.499987 mm (13 nm from where it was set), 2.5e-5 mm/s; anchor at 0.499930 mm; KE 4.2e-18.

## Not measured

- `temp` > 0 (the confined jitter itself); a pile; a moving support; spheres in the pose variant beyond the identity test.
- The law lowered with the spring (it adds 12 sums per contact to the walk; the walk is already 60 MB at 256 grains: the
  compiler lane has the brief for one module per pass and the split of oversized passes).
- It holds position, not turn: a grain can still roll or twist slowly under a steady torque.
