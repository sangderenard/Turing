# 2026-12-31 03:00Z: fountain3d species roll from the material database; the held turn's dashpot is limited (claude/fountain-hull-grain-pairs)

Owner, 2026-12-31: "use material roughness and yeild I guess", "You propose them", then "Import at build".

## The species' rolling resistance comes from engine_toy's material database

`SPECIES` now names a material where it held a typed rolling resistance of 0. The material is a surface of `material_physics.SURFACES`,
which landed in workspace review fbd0d914:

| species | material | rolling resistance |
|---|---|---|
| grain | `quartz-grain` (natural quartz sand grain) | 0.0085 |
| bead | `soda-lime-glass` | 0.00028 |
| dust | `plaster` | 0.031 |
| pearl | `porcelain` | 0.0078 |

- `species_rolling()` imports `material_physics` when the module builds `PARAMS`. It finds it on the path, or in engine_toy beside the
  repository (`parents[3] / "engine_toy"`, `entity_motion`'s rule).
- Each value is `rolling_breakaway` for two grains of the same material resting under their own weight. The law's lengths are read as
  metres, and the load uses the material's density and standard gravity.
- The page's control is now "rolling resistance", with a step of 0.001.
- Friction, density and restitution are still the species' typed values. Only rolling comes from the database.
- In a checkout without engine_toy beside it, the import needs `PYTHONPATH` to an engine_toy. The tests here used the workspace checkout's.

## The held turn's dashpot removes at most `friction_share` of the relative spin per step

With the database's rolling resistance, `test_flush_cube_stack_is_held_at_rest` failed, measured compiled on eigen. The lower cube's spin
flipped by +-0.19 rad/s every step while its tilt stayed still. The amplitude grew with rolling resistance (+-0.69 at 0.03), and with
`settle_turn` 0 the spin decayed instead.

The cause is the damping per step on that spin:
- the held turn's dashpot at 2 zeta omega dt: 0.78;
- the four corners' rolling dampers: 0.6;
- the settle spring's dashpot on the contact point a turning hull slides: about 1.2.

That is over 2, so the explicit step reversed the spin each step instead of damping it. The held turn's dashpot is now capped at
`friction_share / dt` times the rolling moment, as the rolling damper's stick limit already is. After the fix the spin decays: 1.3e-4 by
step 198, for rolling resistance from the database's values up to 0.03.

A cap on the couple at what stops the rolling within one step was tried first. It changed nothing: it never bound.

## Tests (compiled, eigen)

`tests/test_meowdoku_fountain3d_pose_compiled.py`: 7 passed. The new `test_species_rolling_comes_from_the_material_database` checks that
each default `roll{s}` is its material's breakaway value, and that the rough grain holds over 10x the polished bead.
