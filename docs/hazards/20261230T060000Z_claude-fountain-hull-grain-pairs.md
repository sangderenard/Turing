# 2026-12-30 06:00Z — fountain3d: grain pairs with hulls (hull-hull, hull-sphere) through `point_contact` (claude/fountain-hull-grain-pairs)

Owner, 2026-12-29, relayed by the light-table session: "we should get the foundain 3d working for the hull and moment case, because that
unlocks a lot of fun"; work sent to this lane. Earlier decisions held: every grain is a hull, one hull per species, contacts write forces
the integrator integrates, and light-table collision "very very dumb".

## What was built (`examples/meowdoku/fountain3d.py`)

- `hull_pair_table`: per species its convex hull's vertices and outward face planes (`scipy.spatial.ConvexHull`, exact coplanar merge by
  `studio_rigid_collision.convex_contact_features`), padded to one vertex count and one plane count across the species. A hull vertex beyond
  the grain radius is refused (the neighbour grid's cell is the largest grain diameter).
- In the neighbour walk, for each slot and branch-free (every case evaluated, weighted by the two species' hull flags):
  - hull-hull: the contact normal is the separating-axis test's over both hulls' face normals (no edge-edge axes), visited lower id's faces
    first so the two lanes of a pair choose the same axis. Every vertex of either hull inside the other (skin `HULL_CONTACT_SKIN` = 1e-3 mean
    radii) is a contact, pushing along the face it presses (the other hull's face best aligned with the axis), overlap under that face.
  - hull-sphere: the sphere's centre against the hull's planes (nearest face), the radius as the offset.
  - sphere-sphere: the existing contact, unchanged.
- `point_contact` takes `other_inverse_mass` and `other_spin`: the other body's inverse effective mass at the point is added (the pair's
  reduced mass, as the sphere pair's `m_eff`), and its spin is subtracted for rolling. Left out they are a wall's; the walls and Studio's
  `rigid_force_step` call it unchanged.
- `own_pose_values`: the pose variant's own tensor is derived once, for the walk and after it.

## Two faults found and removed while building it (eager probes, receipts below)

1. Each vertex leaving by its own nearest face: a cube set flush on a cube FELL THROUGH it (upper cube at y 0.0156 reached the floor by
   step 57, accelerating freely). Its corners lie exactly on the lower cube's side planes, so their overlap was 0 at every depth.
2. Every contact pushing along the separating axis itself: the upper cube tilted 0.59 degrees, the axis became its own tilted bottom face,
   and its corners on the lower cube's flat top were pushed sideways at 0.0103 of their load (sin 0.59 degrees); it crept at 1 mm/s with
   spin jitter about 0.1 rad/s, and kinetic energy rose from 8e-13 to 2e-12. Observed by reading the saved state's contacts in numpy.

## Receipts (eager AbstractTensor, NumPy backend; about 12 s a step for two grains)

- `tests/test_meowdoku_fountain3d_pose.py`: 10 passed. One run: 9 passed and the flush-stack test failed on my bound (it allowed 0.03 mm;
  the stack settles 0.19 mm, the floor carrying both cubes and the pair contact carrying one at the reduced mass); restated as the gap
  between the centres, it passed alone (214.56 s).
- Free-space collision of two turned, spinning cubes (no gravity, no fluid), 30 steps: linear momentum kept to 6.1e-16, angular to 7.6e-14
  relative (measured with the law's own float32-rounded tensor; with the exact 2/9 the probe showed 1e-8, which is that rounding);
  kinetic energy 7.01e-8 before, 4.71e-8 after.
- Flush stack, 96 steps, final form: held, upper cube tilt 0.10 degrees, kinetic energy 3.6e-14, but the upper cube still creeps sideways
  at 0.15 mm/s. Its own tilted bottom face pressed by the lower cube's corner gives a sideways push 0.0014 of its load. Inferred, not
  shown: the creep is the contact law's regularised friction (friction ~ tanh(slip / VREF)) answering that push: VREF x 0.0018 / mu =
  1.0e-4, the size measured.
- A sphere dropped 0.3 mm onto a cube, 72 steps: lands and rests on the face (centre 0.019210), kinetic energy 1.8e-13, drifting 0.3 mm/s
  and rolling at 0.04 rad/s on the cube's 0.05 degree tilt.
- Pictures (owner's request): scratch `stack_before_after.png`, the two rules' resting states side by side.

## Not measured

- The hull law lowered to WGSL or compiled natively. The trace is much larger than the walls-only law's (two cubes: 8 + 8 vertex contacts
  and 12 axes per neighbour slot, 108 slots); not lowered, because a lowering of this size is a multi-minute compile needing the owner's word.
- More than two grains; a pile; a hull falling on a corner onto another hull; non-cube hulls (Studio's dice).
- Hull against SDF walls, the hinged body and a Studio environment (still refused by name).

## Still open

- Friction and rolling at a point use the normal direction's effective mass, not the tangent's.
- Studio's own values for the six `ContactScales`.
- Two edges crossing with no vertex inside give no contact (no edge-edge axes or contacts, per "very very dumb").
