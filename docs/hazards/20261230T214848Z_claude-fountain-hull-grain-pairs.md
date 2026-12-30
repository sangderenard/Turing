# 2026-12-30 21:48Z — fountain3d pose law: the slot and corner axes; the settle spring's contact mass; four native-lane faults

Owner, 2026-12-30, on the pose law's walk (108 neighbour slots and every hull corner unrolled in Python): "use abstract tensor and
use tensors and vectorize it", and "I don't want you running it unless you compiled it". Every measurement below is a COMPILED
native product (`LawPiece.compile`, NumPy fallback refused). Nothing was run eagerly.

## What changed (examples/meowdoku/fountain3d.py)

- **The slot axis.** The pose law walks its nine runs x `K_RUN_MAX` candidates as one leading axis, shape (108, n). Each grain's
  own values, shape (n,), broadcast against it, so `slot_contacts` is written and traced once. Every accumulation is one sum over
  the axis (`_over_axis`). The flat law keeps one slot per WGSL invocation, because its web product is lowered from it and the
  WGSL lane caps a lane at 16 components.
- **The corner axis.** A hull grain's corners against the walls are one leading axis (every corner of every hull species), so
  each wall is one `point_contact`, not one per corner.
- **No array literals in the law.** The axes are computed (`_axis_index`: arange; `_axis_values`: scalar x exact one-hot).
  See the native faults below.
- **The settle spring uses the CONTACTS' mass** (codex, review 14dc6d8e, comments 2676 and 2684): the stiffness `omega^2 m_eff` and
  the damping `2 zeta omega m_eff` are each contact's, weighted by its normal force (tally entries 12 and 13). They used the grain's
  own mass, so two touching grains of different mass pulled unequally.
- **The anchor is set from the grain's NEW position**, so the stretch advances by exactly the contacts' relative velocity x dt.
  Advanced by the start-of-step velocity, it lagged by (v_next - v) dt = a dt^2, which differs between unequal grains. Measured
  compiled: an isolated 1:2 pair leaked 1e-4 of its momentum before this change, 1e-16 after it.

## Size (2 grains, hulls = cube x 4, traced instructions)

| form | instructions | trace | native compile |
|---|---|---|---|
| unrolled (7f967c39) | 4,911,969 | 305 s | not finished (the 12-01 pose law at 318k took 3 h 45 min) |
| slot axis | 445,213 | 23 s | not tried |
| slot + corner axes | 109,997 | 6 s | 42-46 s (develop) |

The sphere pose law with the slot axis compiles in 18 s.

## Compiled receipts (MEOWDOKU_LAW=develop)

- Two turned, spinning cubes colliding in mid-air, 48 steps in 313 ms (6.5 ms per step; eager was 12-20 s per step): linear
  momentum kept to 3e-15, angular to 8e-14; kinetic energy 7.0e-8 to 1.9e-8. It rose 0.1% once (steps 25 to 31), most likely the
  settle spring returning stored energy that this kinetic count leaves out (not confirmed).
- Codex's unequal pair (masses 1:2 through the species' densities), 25 steps: spring on, linear 1.3e-16 and angular 1.1e-15;
  spring off, 3.4e-16 and 1.5e-16. After step 25 the lighter cube leaves; by step 48 the pair is most likely no longer isolated
  (probably a wall contact, not confirmed), so later steps are not a conservation test.
- The flush cube-on-cube stack, 96 steps in 1 s: both at rest (speeds below 1e-4 m/s), kinetic energy falling to 8.6e-16.

## Native-lane faults found (reported to the compiler lane, not touched here)

1. A view (`unsqueeze`) of a literal constant reads as zeros.
2. Literal constants longer than ~17 elements lose their data (32: 21 rows survive; 64 and 108: none). A 108-row slot column
   read as zeros, so the walk silently found no neighbour. Probably the same fault as 1.
3. Under `PRESETS["eigen"]` (LawPiece's DEFAULT lane), inside this law `radius (n,) + rj (108, n) - dist` comes out as `-dist`, so
   no pair contact ever fires. `prove` and `develop` are correct; the same expression in a small program is correct under eigen.
   **Every Meowdoku native law runs on the eigen lane by default.**
4. Under `develop` and `prove`, the mixed-species law (`hulls=[CUBE, None, None, None]`) gives NaN spin after one step. The same
   program with its contact torques published as extra outputs is finite. Publishing a value should change nothing, so this looks
   like storage planning reusing a live buffer. **Sphere-on-cube is therefore not usable compiled yet.**

Repros are in the session scratchpad named in the messages to the compiler lane (axis_probe3/4/10/11/12, slot_debug.py,
soc_preset.py vs soc_spy.py).

## Not done / not measured

- tests/test_meowdoku_fountain3d_pose.py is not run: it steps the law eagerly, which the owner's rule now forbids. It needs a
  compiled form, one product per law configuration (about 45 s each), which is not written yet.
- The pair code's hull corners (16 per slot) and the SAT axes are still Python loops over the hull structure (not over slots).
- More than two grains; a pile; non-cube hulls; a free cluster of three or more (one anchor per grain: momentum kept only within
  the grip there, by design).
- The WGSL lowering of the pose law: the slot axis is native only.
