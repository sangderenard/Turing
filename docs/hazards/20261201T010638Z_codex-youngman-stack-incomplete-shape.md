# 2026-12-01 — STACK NEEDS STATED STATIC MEMBER EXTENTS

The structural Stack folder treated a single resident sequence capture as
one tensor member. The YoungMan-derived public entry observed ListComp 29
and then LoopResult 32 with dynamic rank two and no stated extents. Both
made Stack 30 publish static shape (1,), and the reduced baseline reached
SSA with a false scalar mean.

The static fold now calls the incumbent descriptor_states_a_shape
predicate for every collected member before using shape agreement and
the member count. This retains static scalar and shaped authored members
and introduces no new runtime geometry.

The focused gate passed 5 of 5 in 17.12s on the frozen candidate over
ea0c7a27e94090551101df2ba52a069584b1c79a. It observes both resident
producer identities through lower_ast_source_to_ssa, verifies the
missing static Stack descriptor, and observes explicit scalar and vector
lists yielding (2,) and (2,3). Incumbent append Stack and dynamic cat
controls also passed. The reduced candidate refuses the unsettled Stack
at region lowering. The first observer attempt had a template-node
selection error. Its receipt is retained separately.

The exact test packets sit under
E:/SpeakToMe/temp/youngman-stack-incomplete-shape. An initial whole-source
launch was discarded when its retained runner path pointed to the prior
comprehension checkout. The corrected runner verifies the imported
compiler path. It uses original YoungMan, public entry, tetrahedron,
CPU float64, unroll limit 11, and an independent main base that excludes
the pending comprehension producer. It still refuses
_edge_lookup edge input dtype before SSA. Stack 325 and Mean 326 retain
their loop-rewiring invalidation in shape scopes 0 and 6. The previous
false static Stack (1,) and scalar Mean are absent from those current
states. The corrected archive SHA256 is
A98B1E85DB0DF0182CE838F7ABE40EF0B915BF12C1E17DECC2362C787C9B3345.

The next resident Stack lane needs one exact dense current materialized
row owner, live row length, a capacity proof, checked element count,
shape and rank evidence, and independent output storage. Stack allocates
and rejects empty input. The planned collection capture preserves the
distinct Stack producer when it replaces observed leaves with the exact
resident owner input. Current fixed shaped row arenas may lack heap
ownership, so do not pass their addresses as owned operands to heap_copy.
Consider an existing same-geometry broadcast copy only after proving its
typed input and output geometry and owner. Plain capacity is never the
leading extent.

