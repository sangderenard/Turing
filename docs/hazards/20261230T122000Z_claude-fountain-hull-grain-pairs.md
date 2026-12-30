# 2026-12-30 12:20Z — friction and rolling at a rigid point use their own directions' masses; a WebGPU compile check page (claude/fountain-hull-grain-pairs)

Item 3 of the light-table plan's §9.6 (open since 2026-12-01): `point_contact` gave `_contact` the NORMAL direction's
effective mass for everything, so the friction stick limit used `m_n / 3.5` (a sphere's tangential factor) and the rolling
limit `0.4 m_n r^2` (a sphere's moment) for a point on a hull.

## What changed

- `_contact(..., tangent_mass=None, roll_inertia=None)`: left out, the sphere pair's figures exactly as before (the sphere
  law is the same expression); given, the stick limit is `share / dt * tangent_mass * |slip|` and the rolling limit
  `share / dt * roll_inertia * |w_t|`.
- `point_contact` computes, at the point: the slip direction `t` and `1 / (1/m + (arm x t) . I^-1 (arm x t))`; the relative
  spin's tangential axis `a` and `1 / (a . I^-1 a)`.  In a pair both bodies' inverses add.  The pair argument is now
  `other = (1/m_j, arm_j, I_j^-1)` in place of the scalar `other_inverse_mass`, so the other body's terms exist along every
  direction (equal and opposite in each lane, as before).
- Zero slip / zero spin give `t = a = 0`: full mass and a moment of `1 / 1e-30`, each multiplied by a zero slip.

## Receipts (eager NumPy, this commit)

- `tests/test_meowdoku_fountain3d_pose.py`: 10 passed in 990 s.
- `tests/test_meowdoku_studio_rigid_dynamics.py` (Studio's step uses the same `point_contact`): 11 passed, 1 skipped, 45 s.
- Flush cube on cube, 96 steps (scratch probe): held, KE 3.7e-14 at the end, the upper cube still slides at 0.2 mm/s.
  The creep is NOT the friction mass: it is unchanged.  Inferred cause (numbers match, not observed directly): the
  regularised friction `tanh(|slip| / VREF)` gives a slip speed proportional to the sideways load share.

## WebGPU lowering of the hull-pair law (before this friction change)

`make_law(256, pose=True, hulls=[cube, None, None, None], sdf=False)` traced in 224 s and emitted in 216 s by
`emit_tensor_program_passes` ("fast" contract): 46 dispatches, 60.4 MB of WGSL, 1,286,913 lines, arena 288 B/id.  The flat
fountain product at the same size is 4.8 MB.  One dispatch, the neighbour walk, is 1,281,365 lines: 9 runs x 12 slots, all
unrolled, each running the full hull-hull and hull-sphere test.

`examples/meowdoku/web/fountain3d-pose-compile/index.html` (exported by `web_export.py`) asks a device's WebGPU to compile
that shader, module then each pipeline, timed; the last step reached survives a crashed tab.  The shader is a build product,
not committed; at the owner's word (2026-12-30) the page and shader were copied into the running release's stable and dev
web folders (`release-20261229-220218-abca842a/web/{stable,dev}/fountain3d-pose-compile/`, 60 MB each) for the owner's phone.
Those two copies are to be removed with the owner's OK once the device result is in.

## Not measured

- Any device's result on that page (the owner is running it).
- The law after this friction change lowered (it adds a little to each slot).
- More than two grains; non-cube hulls; hulls with the SDF walls, the waterwheel or scene triangles (§9.6 item 2).
- Studio's own ContactScales values (§9.6 item 4, the owner's answer needed).
