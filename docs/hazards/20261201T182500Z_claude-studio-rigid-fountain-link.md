# 2026-12-01 18:25Z — fountain3d: a hull per species meets the flat walls through `_contact` (claude/studio-rigid-fountain-link)

Owner, relayed 2026-12-01: "One hull per species"; response is the fountain's `_contact`,
forces at lever arms, summed, integrated only by the fountain's integrator.

## Built

`fountain3d.make_law(..., pose=True, hulls=...)` and `hull_table`: per species `None` (a
sphere) or its convex hull's vertices in body coordinates divided by the body's radius.
The vertices are constants of the traced law. In `wall(...)`, each vertex of a hull species
is a `_contact` against the wall's plane: overlap `dl - radius - n . arm`, the vertex's own
velocity (`v + w x arm`), torque `arm x force` plus the law's rolling couple. Grain pairs
are still spheres. Refused by name: `hulls` with `sdf=True`, `body=True` or an environment
(a curved SDF, a scene triangle's finite extent and the paddles are not planes).

## A fault found and removed

First form: every vertex used the whole grain's mass as the contact's `m_eff`. Measured,
one cube grain (radius 0.009, omega 150, zeta 0.7, mu 0.35), eager:

- face down at rest, the vertical speed grew from 1.7e-7 to 1.7e-3 in 25 steps;
- tilted 20 degrees on an edge, it fell to 2.6 degrees by step 30 and was then thrown off
  the floor: kinetic energy 2.99e-9 at step 30, 2.48e-8 at step 40, spin +33 rad/s by step
  140, still tumbling at step 200.

Cause: four corners on a face were four full springs and four full dashpots,
`2 zeta omega dt x 4 = 2.33 > 2`. The law defines its spring as `omega^2 m_eff` with `m_eff`
the mass the contact moves. For a point on a rigid body that is
`1 / (1/m + (arm x n) . inverse(I_world) (arm x n))` (Studio's `normal_mass`). Now used: the
four corners of a cube on a face are `m / 4` each and together one wall.

## Receipts (after the repair)

- `tests/test_meowdoku_fountain3d_pose.py`: 7 passed in 71.45 s.
- Cube face down at depth `g / omega^2`: vertical speed 3.6e-9 at step 5, 6.1e-14 at step
  30; spin and tilt exactly zero.
- Cube tilted 20 degrees on an edge, 300 steps: tilt 17.8, 11.8, 2.6 degrees at steps 10,
  20, 30; 0.14 at step 40; 0.00 from step 110. Kinetic energy 3.02e-9 at step 30, 1.57e-10
  at step 40, 1.39e-20 at step 300. It rests at y 0.005152, the flat rest height. No NaN.
- Frictionless: the cube on its edge still turns (the normal force's torque); a sphere in
  the same state has spin exactly zero.

## The pose law compiled natively (the receipt the previous entry lacked; no hulls)

The build left running at the owner's word finished. 64 ids, lane `eigen`, commit
`3e611971c`'s law: `[law] fountain_step_64_64_pose: compiled natively (eigen) in 13506.0s`
(3 h 45 min; Turing's trace and LLVM IR took 54 s of it, `zig cc` the rest, on the single
260,809-instruction block of `fountain_step_64_64_pose_eigen`). The stall in the backend
compiler is the compiler lane's to investigate, by the owner's assignment.

- Compiled against eager, 3 steps from a state with contacts and spin, tensor
  [[0.30, 0.02, 0], [0.02, 0.45, 0.01], [0, 0.01, 0.60]]: largest difference over all 15
  state columns and `ke` is 6.7e-16 (on `wy`, scale 3.1); ten columns are equal exactly.
- Compiled fountain, 64 ids, 3000 steps in 20.7 s: `n_live` 64, `n_nan` 0, `n_out` 0,
  `n_parked` 0, `n_drop` 0, `ke` 1.298e-05; every placed grain's `|q|` is 1.000000000;
  63 of 64 grains have turned more than 0.1 rad.

## Not measured

- The hull law lowered to WGSL or compiled natively (a native build costs hours, above).
- More than one grain; a pile; hull species beside sphere species in one run.
- `tests/test_meowdoku_studio_rigid_dynamics.py` was not rerun after this step (this step
  does not touch `studio_rigid_dynamics.py`).

## Open

- Friction and rolling resistance at a vertex use the same effective mass as the normal
  direction; the tangential effective mass differs. Not written anywhere.
- Studio's step moved to forces (owner: "Move it to forces"): nothing edited. The lanes it
  would use and its current receipts are in the shared notes file
  `rigid-lane-step3-fountain-link-inventory.md`.
