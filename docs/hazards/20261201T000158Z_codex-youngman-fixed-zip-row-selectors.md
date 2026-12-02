# 2026-12-01 — FIXED ZIP SELECTORS READ THE LIVE RESIDENT COLUMNS

Development base bcbb760979ccb1cdd2a57cc1bba00abb6ab227c1 included the
resident pair-layout producer that landed as Turing PR 1654. Windows service
Python 3.11.18. A range-fed source retaining YoungMan's pair append and zip
pattern previously emitted a whole-target load from column zero, then used
that scalar as the pointer for separate nested reads. Settling the selector
dtypes alone allowed that incorrect SSA pattern.

The current pair proof admits only fixed authored ordinal reads in the same
loop body. The control rewrite requires the live bound, an unrepeated
induction, the exact zip minimum extent, and complete membership for the
isolated selector regions it retires. The incumbent row loader reads both
ordinals from the current resident descriptor's scalar arenas. In the
nonuniform fixture their GEPs have distinct arena bases and the same Phi
index. That Phi feeds the header's Lt and the true edge enters the read block.

The final focused suite passed 13/13 in 62.44 s. C, LLVM, and the Fortran
typed library matched Python at zero, one, and three rows, and with four
source rows truncated by a three-row zip peer. The outputs were 0, -10, -33,
and -33. Five controls refused an out-of-range ordinal, a post-loop read,
whole-row escape, append during selection, and a forged shaped physical
column. Typed Fortran used the existing explicit workspace ABI with the
column capacities three and four. The generic Fortran C shell separately
stopped at its append capacity guard in the earlier bounded comparison.

The unchanged whole-source YoungMan replay used youngman_entry, tetrahedron,
CPU float64, and unroll limit 11. It published pair layouts for active_edges
103 in _build_triangle_map shape scopes 0 and 6. It still refused edge value
0 in _edge_lookup before repository SSA. Source emission and a whole native
result remain unproved. Receipt at
E:/SpeakToMe/temp/youngman-1130-zip-row/authentic-selector-final/receipt.json.
Frozen production diff SHA256
15A0E78FE818FFD49A95D27D5C83BFE70374355AB27444AAE4E73E51E1485ED4.
Compressed identity archive SHA256
1E7ACE9DA250EF26F5ADB850A35BC9862E46025281087202BB0B798A1844DF41.

The replay records source vertex_offsets16 already settled to (4, 3) when
Indexed109/110 are described. Their current index inputs12/14 lack a scalar
shape proof. This leaves the comprehension rows rank one with unknown
extent and a later writer can mistake empty extents for a scalar row.
Recovering the ordered comprehension selectors, preserving the verified
interior vector extent, and the whole tuple's nested append and sort path
are distinct outstanding gates.
