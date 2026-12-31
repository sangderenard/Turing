# Borrowed mutable lists and keyed row origins

Measured in the engine compiler continuation checkout at
`81e21cacbdeaaa900ffd053d6d77ec2a5a346ef0`, with the earlier compiler
changes still in the working tree. The probe logs are under
`F:/scratch/engine67-compiler`.

`borrowed-list-row-origin-before.log` shows a helper that writes a fourth
key through a borrowed list causing the caller to lose all three original
field producers. Inlining the same edit kept them. The unchanged
`emit_universal_parts(engine, layout, rows, edges, node, edge)` in the
reduced source audit reproduced the same refusal at argument 2 in
`universal-parts-list-effect-before.log`. The sequence observer handled
local iteration and comprehensions, and had no call case for a borrowed
sequence.

The sequence observer now follows the exact callable and argument cells
in the concordance. It tracks writes through borrowed rows, and accounts
for full-slice filters over those same rows and joins of versions of the
same sequence. A write invalidates the corresponding prior field origin.
A filter that may remove a row invalidates its guaranteed presence.
Unknown effects, potentially aliased arguments, and escaped storage
remain proof boundaries. `borrowed-list-row-origin-after.log` records all
three original field producers through the reduced helper call.

The reduced audit of the authored `emit_universal_parts` in
`universal-parts-list-effect-after.log` now resolves the callable and
binds the list parameter. The next refusal is the disjoint-storage check
on the `engine` argument, which is an opaque input in that probe.

The fitted source audit from the 67 mm manifest completed compilation-unit
planning with no proved row on either list. `BUILDER_OUTPUT` reports no
class evidence for `row['drum_radius_m']`, `row['inertia_kg_m2']`, and
`row['mass_kg']` in `engine-builder-transitive-list-effects-audit.log`.
That probe used an isolated extraction contract declaring the existing
`duct_routing` source module. It captured the plan before SSA and did not
run the Fabricator chip.

`borrowed-list-row-filter-final.log` has 16 passing regressions. The LLVM
consumer regression executes all three typed writes with a
reference-populated fixture. Two separate reductions that import the
authored `_put` stop before LLVM emission. Generator selection fails to
settle the `item` input dtype. Positional selection fails to establish the
resident child-row layout for a dictionary originally in the list. See
`borrowed-numeric-row-to-authored-put.log` and
`borrowed-positional-row-to-authored-put.log`.

Engine Sim Python was left untouched. The 67 mm Fabricator chip remains
pending native proof of all three fitted dyno fields reaching `_put`.
