# Source pursuit for effects on returned storage

Audit 6747 admitted `fluid_routing` and `dyno_sizing` in its scratch
extraction contract. It still omitted `_obstacles` and `size_dyno` from
the function table. The constructor layout demand followed lexical
return values. It did not see a call receiving a returned map for
inspection, or a call supplying a row writer coupled to the returned
list by a factory's tuple of results.

Source pursuit now follows possible storage links for a layout provider,
including an exact callable supplied alongside its collection. It queues
the value dependencies of calls that may touch this storage. The
extraction policy still decides admission and the added functions remain
inactive unless separately reached by normal execution. The lexical
slice supplies source candidates. Exact formal, capture and storage
identities remain necessary before claiming any effect in the concordance.

The focused regression resolves the provider called inside a borrowed-map
helper and the supplier of a captured writer's input. It checks that both
have exact authored call-parent links and remain inactive, and that an
unrelated call stays outside the closure. With the new effect slice
disabled, the regression fails at the missing measuring function.

Audit 6748 recovered both real call links. Its function count increased from
198 to 220. Record planning still recovered 59 of 63 fields, and the
effect proof still stopped when `annotate_fluid_routes` passed the whole
map to `_obstacles`. The source discovery fix establishes which body
runs. It does not establish which parts of the map that body can change.
The same audit's concordance records the exact `size_dyno` return class
and all three sizing reads as `builtins.float` in `build_drivetrain_graph`
(canonical values 2387, 2388 and 2389). The float types reach the builder.
The remaining gap is the storage path from those writes to the selected
row and through the routing call.

The full chip request remains pending. This audit stopped at record
planning, and its two extra module declarations were local to the audit.

## Read-only calls in a return proof

The projection proof can now follow an exact single-argument call whose
result is unused and whose body preserves the borrowed map. It joins the
callable declaration, ordered formal and argument operand. A builtin
`len` observation on an exact builtin display does not expose its
contents. The proof keeps the observed keys across calls, so an indexed
store replacing one of those keys invalidates the evidence.

With this step disabled, the native regression refuses `_put.current`
because the selected fields have no layout. With it enabled, the LLVM
consumer receives all three fields. The same proof refuses when the
borrowed helper replaces the key or a member under it. This exercise
uses a smaller helper whose return is unused. The real routing helper
takes several arguments and has a consumed result.
All 19 tests in the focused record-field and mapping suites passed after
both changes.

The unchanged fitted model's Python constructor never called
`_obstacles` in the reference run. Annotation received 104 nodes and 92
edges, 50 of them fluid edges. None of the fluid edges had a
`fluid_route_class` or `obstacle_aware_route` key before annotation.
The same observation also confirmed
that `_intake_source_temp_k` is absent immediately after construction.
It gives expected behavior for a future source proof of the routing
guard and field presence. The native proof does not assume these
observations as inputs.

## Recovered generator closure

Audit 6749 also recovered the generator entry helpers from `4a83fcc2`
in the scratch overlay used for the fitted model. Source pursuit then
reached the intake field's actual writer, `_step_air_and_emissions`.
The concordance rejected the scratch contract before record planning
because it admitted two versions of `generator_engine_chip` with
different declarations of `_SIMS`. Audit 6750 uses a scratch contract
with a single declared source per replaced module. The original chip
request and the shared checkout still use their original files. The
submitted chip source retained its SHA-256 hash in both audits.

6750 reached record planning with 368 functions and 27,555 reduced
source nodes. The real writer was present, and the selector remained
at 59 of 63 fields. The archive contains both writes to the intake field
and their merged state. It has no class receipt for the `source.temp_k`
read at value 263, and it lacks the `AirVolume.temp_k` declaration that
states `float`. The source path runs through `_ensure_air_stack` and
`AirStack.build`. The field also needs presence-aware storage at reads
before its first write. For the
dyno fields, the real call still needs either a proved routing guard
or an effect proof that crosses the routing helper and the mutable row
construction. Neither was claimed from the Python reference.

In the 6750 policy, `AirVolume`, `AirStack`, and `AirStack.build` are
each rejected with `provenance_not_declared`. The reduced intake program
uses the real `AirStack.bay` and `AirStack.outside` declarations and
tests the resulting optional receiver before reading `temp_k`.
With the audit policy it stops while typing the argument to `score`.
With the exact `air_volumes.py` entry added in scratch, it reaches linked
SSA and stops when the merge of the two air sources takes value 6 for
the `outside` result without a producer. The `source.temp_k` read is
then incorrectly exposed as a formal with no caller binding. The
admission change isolates the missing optional-record result linkage.
The 67 mm chip remains pending.
