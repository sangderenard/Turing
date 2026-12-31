# 2026-12-31 00:45Z: fountain3d pose law, the held turn (claude/fountain-hull-grain-pairs)

Owner, 2026-12-30: "Yes, hold turn", then "maybe make that a configurable though".

## What changed

- Each grain carries a TWIST state `twx twy twz` (`TWIST_STATE`, part of `POSE_STATE`). It is the turn the grain has rolled relative to
  what it is pressed against, across the summed contact push.
- A couple of the contacts' rolling stiffness (`omega^2 I_roll`, damping `2 zeta omega I_roll`, each contact's rolling moment weighted
  by its normal force) turns the grain back. The couple is capped at the rolling resistance the contacts are not already spending
  (`roll N reff` less the rolling couple applied). Past the cap the twist is kept at the cap's, so the grain rolls.
- `_contact`'s tally grows from 14 sums to 21 (the rolling limit, the applied rolling couple, N x relative spin across n, N x rolling
  moment, N x zeta x rolling moment).
- The switch is the uniform `settle_turn` (`POSE_UNIFORMS`, default 1; 0 is exactly off).
- It is a pure couple, and a pair's two twists are equal and opposite, so a pair keeps its angular momentum.

## The held turn holds only up to the rolling resistance, and every SPECIES has `roll` = 0

With the fountain's species as they are, the held turn holds nothing: measured compiled (eigen), the sphere on the cube rolled exactly
as with the switch off. The compiled test gives both grains `roll` 0.02 (the cube's 0.14 degree tilt needs 0.0024). The species'
rolling resistance values are the owner's to set; none were changed.

## Measured, compiled (eigen, 2 grains, cube + sphere, roll 0.02)

| step | held turn: sphere x, vx | switch off: sphere x, vx |
|---|---|---|
| 60 | 1.04 mm, -3.0e-4 | 1.03 mm, 2.8e-4 |
| 240 | 1.04 mm, -8.4e-6 | 1.31 mm, 8.0e-4 |
| 480 | 1.04 mm, 7.9e-7 | 2.08 mm, 1.6e-3 (rolling, growing) |

`tests/test_meowdoku_fountain3d_pose_compiled.py`: 5 passed. Changes: the sphere test runs 480 steps and asserts it stays where it
landed (the xfail is removed); `test_held_turn_is_a_switch` (0 rolls); the unequal pair runs with both springs on and both off, momentum
kept to 1e-12 linear and 1e-10 angular.
`tests/test_meowdoku_fountain3d_pose.py` (eager, not run): its layout assertions are updated to the new state and uniform.

## Merged main 5afc93fc (review 3e74a4f0 was held on a conflict)

- In `tests/test_meowdoku_fountain3d_pose_compiled.py` the merge keeps codex's `_compiled`, which fails on a NumPy product instead of
  skipping. It drops `_StillRolling` and its xfail, because the sphere now rests. It keeps main's speed check as an assertion.
- Codex, comment 2720, said each effect needs its own test, because the pair has no rolling resistance:
  - The spring pair test now runs with the held turn fixed off.
  - A new `test_unequal_pair_held_turn_effect_and_momentum` gives both grains rolling resistance 0.05, keeps the spring on and
    toggles the turn. Momentum is kept in both runs (1e-12 linear, 1e-10 angular), and some intermediate spin differs by more than 1e-6.
- Result, compiled on eigen: 6 passed.
