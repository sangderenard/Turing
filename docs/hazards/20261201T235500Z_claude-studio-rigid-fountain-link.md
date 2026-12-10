# 2026-12-01 23:55Z — Studio's rigid step moved to forces; one contact writer for Studio and the fountain; optional physics scale (claude/studio-rigid-fountain-link)

Owner, 2026-12-01: "Move it to forces" (Studio's rigid-body step: contacts write forces that
the integrator integrates, the same route as the fountain's hull grains); "studio should
have all scaling constants in use required"; and "the subject should scale physics
optionally we need to be able to make a big world in a small space for the lights and
camera".

## What changed

- `fountain3d._contact` takes its scaling constants as `scales`, a `ContactScales` (slip
  speed, spin reference, Hertz reference, cohesion range, friction share, cohesion gravity).
  The fountain passes `FOUNTAIN_SCALES`, its own module constants, so its arithmetic is the
  same.
- `fountain3d.point_contact`: the contact law at a lever arm on a rigid body (the point's
  own velocity, the point's effective mass, torque `arm x force`). The fountain's hull
  vertices and Studio's manifold points both call it. One writer.
- `studio_rigid_dynamics.rigid_force_step` replaces `rigid_contact_step` (sequential
  impulses, removed). Each of the up-to-8 manifold contacts is a `point_contact`; forces and
  torques sum; then the integrator, in the fountain's order: velocity, position, spin
  through the world inverse inertia, `advance_orientation`. No contact changes state on the
  spot. The detection half of Studio's law (lanes are scene triangles,
  `convex_triangle_contacts`, the 8-slot reduction) is unchanged.
- Studio's rigid law has every column the contact law reads as a named uniform
  (`studio_rigid_dynamics.CONTACT_NAMES`): its spring `contact_frequency`, `body_radius`,
  the two blends, and all six scaling constants. Their values are
  `studio_mesh_environment.STUDIO_CONTACT`: the fountain's numbers read in metres and
  seconds, cohesion gravity 9.81, both blends 0. They are a starting point, not a measured
  calibration for Studio.
- `contact_frequency` is held in the law to the explicit step's bound, the fountain's
  `OMEGA_MAX` at its `DT`, scaled to the law's `dt` (400 rad/s at dt 1/720).
- OPTIONAL PHYSICS SCALE: `physics_scale` s, a uniform of the rigid law (1 = none), from the
  subject's `mechanics.physicsScale` (`studio_scene_prepare`), which the page's new "Physics
  scale" input sends. The physical world is s times Studio's lengths. In Studio's
  coordinates the contact law per unit mass does not change; gravity, the slip speed and
  the cohesion gravity divide by s. The lights, camera and `unitM` are untouched.

## Receipts

- `tests/test_meowdoku_studio_rigid_dynamics.py`: 11 passed, 1 skipped (`wgpu`), 39.29 s.
  It holds the cube, drop and tolerances the impulse step was held to (20 mm cube, 0.6 rad
  tilt, 720 steps at 1/720, friction 0.6, restitution 0.1), now at contact frequency 300.
- `tests/test_meowdoku_studio_scene_prepare.py`, `tests/test_meowdoku_studio_rigid_collision.py`
  and `tests/test_meowdoku_fountain3d_pose.py` in one run: 35 passed, 3 skipped (`wgpu`),
  206.85 s. It includes `test_studio_request_builds_rigid_die_product_in_existing_pipeline`
  for both scenes (`studio-room-table`, `finite-triangle`): the whole Studio rigid law with
  the force step, built through the existing product pipeline.
- That cube, eager float32: peak spin 26.3 rad/s; on its face by step 120; rest height
  0.009891 (0.000109 below 0.01, which is `g / omega^2`: its four corners carry it as one
  wall); at step 720 `|v|` 2.8e-14 and `|w|` 4.8e-14; total energy 0.343800 at the start
  and never above it (0.097031 at rest).
- Physics scale 3, eager float64, 90 steps through the first impact: positions and
  velocities x 3 and orientation and spin equal those of a cube three times the size in an
  unscaled run, to 1e-9.
- The fountain's default law and its waterwheel variant against main `a8439118f`, eager,
  8 grains in contact, 6 steps, Hertz, cohesion and thermostat on: all 27 and 32 output
  columns bit-identical.
- `RigidContactProgram` and the force step lower to WGSL complete (two tests in the file).

## Studio's earlier receipts, for comparison (operator-codex, browser WebGPU; not rerun)

D4 after 20 s rest: omega about 1e-5 rad/s, KE 8.5e-13 J, 232 frames. D6 at step 6,012:
omega about 7e-7 rad/s. I cannot rerun these: this Python has no `wgpu`, and they are page
runs on the GPU.

## Status: work in progress, committed and NOT submitted for review

The owner paused every lane but one on 2026-12-01 ("focus on finishing runs in motion and
writing a continuation report"). This commit is on the branch only. It is not in a review,
so it does not land by silence: Studio's live rigid product still runs the impulse step of
main until this is run on the page and submitted.

## Not measured

- The Studio rigid law RUN on the page with the force step: tetrahedron tip-and-settle,
  D6, D20 (the product build is covered by the scene-prepare test above; its motion is not).
- (Measured after the commit, on `971067e4f`: `tests/test_meowdoku_studio_mesh_environment.py`,
  the non-rigid Studio scenes that use the fountain law's `_contact` with its own scales,
  8 passed in 39.27 s.)
- The page change (one input in `marble_studio.html`, one field in `marble_studio.js`) in
  a browser.
- Single precision on the GPU for the settle (the eager float32 run above is the nearest).

## Open

- Studio's own values for the six scaling constants. The law requires all of them; the
  numbers in `STUDIO_CONTACT` are the fountain's.
- `physical_step` (the step size and the sphere route's stiffness) still reads the
  displayed radius and 9.81; it does not take the physics scale.
- Friction and rolling at a point use the normal direction's effective mass.
