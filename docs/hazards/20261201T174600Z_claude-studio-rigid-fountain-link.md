# 2026-12-01 17:46Z — fountain3d pose variant: each grain's orientation and inertia tensor (claude/studio-rigid-fountain-link)

Owner's decision, relayed 2026-12-01: "Every grain is a hull" — each grain is a hull-shaped
body with its own orientation and inertia tensor. This entry is the first step of that: the
orientation and the tensor. Hull contact is NOT in it; contacts are still the sphere's.

## What was built

- `examples/meowdoku/fountain3d.py`: `make_law(..., pose=True)`, the POSE VARIANT, after the
  pattern of the hinged-body variant (its own argument list; the default law's lists are
  unchanged). State adds `qx qy qz qw` (`POSE_STATE`). Uniforms add, per species, a 3x3
  inertia tensor in body coordinates as a shape `I / (m r^2)` (`POSE_UNIFORMS`, 36 values;
  `pose_uniforms(shapes)` validates and rounds them). The sphere law's
  `0.4 * mass * radius * radius` is that shape with `SPHERE_INERTIA = 0.4` on the diagonal.
  `law_layout(body, pose)` gives the (state, arguments, outputs) of a variant; `make_piece`,
  `run_frames` and `initial_columns` take the variant.
- Torque update in the variant: `w += R inverse(I_body) R^T torque dt`, then the quaternion
  step. The rotational energy diagnostic is `w . (R I_body R^T) w / 2`.
- `examples/meowdoku/studio_rigid_dynamics.py`: the quaternion step and the retention of
  world angular momentum were the last lines of `rigid_contact_step`. They are now
  `advance_orientation`, which `rigid_contact_step` calls and the fountain variant calls:
  one writer. Same operations in the same order. `_inverse3` is new (cofactors over the
  determinant).
- `tests/test_meowdoku_fountain3d_pose.py`: 4 tests, eager.

## A fault found and removed while building it

First form: the tensor and its inverse were two uniform sets, each rounded to float32
separately (as Studio supplies `inverse_inertia_ij` beside a baked `inertiaKgM2`). Observed in
the eager probe: a free grain's world angular momentum grew by 2.1e-8 of itself every step,
linearly (4.2e-8 after two, 1.27e-7 after six). Cause: float32(0.4) times float32(2.5) is
1.0000000149, and the momentum retention multiplies by one and then the other. Now only the
tensor is supplied and the law takes the inverse from it (`_inverse3`); the same grain keeps
its momentum to 2.2e-15 over 24 steps. Studio's own law still takes its inverse as a
separate uniform; not measured there, not changed.

## Receipts

- `tests/test_meowdoku_fountain3d_pose.py`: 4 passed in 35.33 s.
- `tests/test_meowdoku_studio_rigid_dynamics.py` (the refactor's gate): 8 passed, 1 skipped
  (`wgpu` not installed), in the same run as the pose file: 123.99 s.
- Sphere tensor against the sphere law, 8 grains in contact with the floor and each other,
  12 eager steps, the tensor given as the exact double 0.4: worst relative difference over
  all state columns 1.44e-15; kinetic energy equal to the last digit printed. With the
  float32-rounded 0.4 the difference is 1.1e-8, which is float32(0.4) against 0.4.
- Free grain, shape diag(0.2, 0.45, 0.6), spin (3, 40, 1) rad/s, nothing acting: after 24
  steps `|L - L0| / |L0|` = 2.2e-15, `|q|` = 1 to the last digit, spin (-0.62, 40.20, -0.64).
- WGSL lowering at 256 ids (`webgpu.emit_tensor_program_passes`, the build's own call):
  sphere law complete, 46 dispatches, 63 arena slots, 4,792,903 bytes, 23.3 s; pose law
  complete, no shortfalls, 46 dispatches, 71 slots, 4,838,504 bytes, 31.7 s.

## Measured and left as it is

- The quaternion step is first order. For the free grain above the rotational energy rises
  1.6e-5 of itself per step (8.934214e-08 to 8.938888e-08 in 24 steps) while the momentum is
  exact. This is Studio's step used as it is. With the default `spin_drag` 3.0 the spin
  loses 0.8% per step, so it does not show in a pile; a drag-free fast tumble would gain.

## Not measured

- The pose law compiled natively and run against the eager law, and a long compiled fountain
  run. Attempted (64 ids, lane `eigen`): Turing traced and lowered it to LLVM IR in 54 s
  (20,794,058 bytes, 262,797 lines, 7 functions); `zig cc -shared -O3 -march=native` on that
  IR was still working after 54 minutes and 3,220 CPU-seconds on one core. The sphere law's
  native build was not timed for comparison.
- GPU execution (no `wgpu`). The page: no product, manifest or renderer reads the pose yet.

## Consequence for the next build

`fountain3d_build._sources()` includes `fountain3d.py`'s text in every product's source
digest, so every fountain3d page product is rebuilt at the next `build` after this lands,
though the default law's arguments and arithmetic are unchanged.

## Open (not decided by anything written)

- The response law for a hull grain. `SAVED_OBJECT_PARTICLE_GAPS.md` requires the existing
  `fountain3d._contact` law at lever arms from the hull. `studio_rigid_dynamics.py` opens
  "shared by Studio subjects and fountain grains" and holds sequential impulses for one body
  against a fixed scene. Asked of the owner.
- Which hull each grain carries; the length scale between a saved hull (metres) and the law
  (board units); the orientation a grain is placed with (unrotated here); a per-axis spin
  thermostat for unequal moments (the variant uses the mean moment, exact for a sphere, cube
  or regular tetrahedron).
- Grain-to-grain hull contact waits on the SAT kernel compiled from source (the loop-carried
  tuple repair, review `fc5772a53d7f49f792edc28aa2689de5`, is the compiler lane's).
