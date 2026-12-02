# 2026-12-01 — APPENDED PAIR COMPREHENSION SELECTORS

YoungMan's midpoint comprehension selects vertex offsets with two scalar
indices from active_edges. Base dd6c1ccc34ab8480aea6156d55a6991a96c73805
already has vertex_offsets formal 16 settled as float64 (4,3). Its two
index descriptors were missing, so Indexed and Div lost their interior
extent, and the resident midpoint row was recorded as scalar.

The eager planner now uses the exact authored single-generator tuple
binding and current ordered process operands to apply the existing
append-backed resident pair layout to the two canonical target Names.
It withdraws an obsolete owner row layout only when the current descriptor
that directly authored it is itself invalidated by the new selector state.
The subsequent zip planner reads the committed pair inventory after this pass.

The author-base focused gate passed 16 of 16 in 78.16 seconds. The controls
include crossed, duplicate and sibling targets, a wrong generator tuple,
mixed writes, multiple generators, foreign layout preservation, invariant
scalar layout preservation, and comprehension followed by zip over the same
list. An earlier run exposed stale scalar layout publication, and a later
15-of-16 run used a literal whose descriptor did not exist at the observed
phase. The final invariant control uses the settled int(n) descriptor and
checks the exact retained layout reference. The reduced terminal still
reports scalar mean geometry on both the baseline and this patch.

The unchanged YoungMan entry, run through lower_ast_source_to_ssa on CPU
float64 tetrahedron with unroll limit 11, settles scalar int64 targets 12/14,
rederives Indexed 109/110 and Div 113 as (3,), and commits float64 row (3,)
for ListComp 324 and LoopResult 354 in _build_triangle_map shape scope 6.
It still refuses the unsettled _edge_lookup edge input before repository SSA.
The E:/SpeakToMe/temp/youngman-1130-comprehension/authentic-final packet
has the frozen diff and the terminal identity archive. Archive SHA256 is
1B15983738F30C6B92BE118BD1F9079A478C3725711C3B5AEEDFDD3BF1CB866B.
The focused output is focused-final-green.out in the parent directory.

Stack 325 still settles a false static (1,) from materialized value 354
and Mean 326 then settles scalar. For a later repair, the static Stack
law needs complete element extents. A runtime-leading resident Stack
needs actual ordered row layout, current live length and capacity, and
the existing span ownership/read-phase proof. Preserve copy semantics, or
prove a read-only nonescaping borrow, and retain the empty-input behavior.
Any YoungMan nonempty proof must establish the existing len(active_edges)
guard dominates the call and that the midpoint sequence has one element
per active edge. The conditional angle join, nested sort payload, and
_edge_lookup tuple argument remain downstream gates.
