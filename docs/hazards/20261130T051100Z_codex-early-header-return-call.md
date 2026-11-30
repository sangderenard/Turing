# 2026-11-30 — Live early return lost during loop evaporation

The full encoder's source return slot and variadic argument prove the early
header call 165, but its planned graph lacks the node. An isolated real
function with a parameter-dependent early call and an unrelated finite loop
reproduced the loss at the loop evaporation ancestry sweep. The live slot
still named call 6 after its removal. Its argument and call had no route to
the final result root.

The sweep now seeds the existing liveness walk with return-slot operands
validated against the receiving graph's canonical value and copy ancestry.
A forked positive case preserves the call and edges. Missing, sibling-copy,
and explicitly unreachable evidence each leave the call pruned. These four
cases and the pre-existing unrolled call binding control passed in 2.75 s
with service Python on Windows. This measures the graph sweep. Full
encoder integration and native output verification are separate.
