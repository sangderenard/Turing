# 67 mm source audit after effectful-return and guarded-field fixes

The unchanged request from 6726 reached record planning in source audit
6745. The compiler derived layouts for 59 of the 63 fields selected by
`getattr(sim, name, 0.0)` in `engine_state.py:515`. Audit 6743 had 58.
The newly resolved field is `_pneumatic_idle_assist_trip_rpm`. Both audits
stopped before deployment. The source and extraction sheet in 6745 match
the previous chip attempt 6737 byte for byte.

## Concordance evidence

- A mapping returned after an indexed write carries the mapping's new
  storage version in its return slot. Following that version back to the
  formal ties the return to its exact actual argument. A selected key
  carried through that call can use the original member's evidence when
  no write replaces it and every exposed sibling storage region is proved
  disjoint. The indexed write and sibling effects stay in the graph.
- A conditional selecting a field tested with `is None` or `is not None`
  has the scalar class of the present value when the selected field read
  and the test refer to the same field version, its authored optional
  payload has that class, and the fallback has the same class. That class
  belongs to the conditional result.

The focused LLVM-native tests passed all 17 cases. They cover returning
the original mapping after a sibling write or list append, and retaining
a present optional value of zero across the guard. Additional negative
probes refused the put call's stale field type when the callee overwrote
the selected key or when its sibling key referred to the same list.

## Retry gate

The three dyno fields still lack layouts at the actual caller. The
original extraction sheet rejected the exact imported routing annotator
under its source policy. Audit 6746 admitted the annotator and dyno sizing
module in a scratch contract. The result stayed at 59 of 63. The sizing
call supplies arguments to the row-appending closure in the builder,
outside the current lexical return-value slice.

Audit 6747 traced the exact stop with those same audit-only declarations.
The dictionary display at value 4119 provides `nodes` and the return
through the annotator at value 4120 reaches that display. The proof stops
at the annotator's use of the whole incoming dictionary as argument zero
to `_obstacles`. The extraction contained no function graph for
`_obstacles` or `size_dyno`. Admitting a module under the contract did
not schedule pursuit of calls that were reachable only through effects.

The fourth unresolved field, `_intake_source_temp_k`, is first assigned in
`_step_air_and_emissions`. The caller in `engine_state.py` can observe the
field before its first write and requests a different default from the
reader in `engine_cycle_sim.py:4334`. Reduced probes reproduced the failure
with a directly constructed receiver and literal field name, and with a
record parameter and loop-selected name. A declared private scalar
field with a literal name passed a separate LLVM-native check.

The legacy constant-name `getattr` rewrite drops the fallback based on a
global set of names written anywhere in the source. Preserving the fallback
in a scratch probe let LLVM emit, but structural folding chose the fallback
even after the method initialized the field. Native returned 2931.5 for
the supplied-value case, where Python returned 3231.5. The default must
follow presence at each use through source state and call-completion
receipts. The scratch rewrite was discarded.

The current workspace's `engine_builder` does not export the symbol
`engine_workshop` imports. The saved worktree revision `4a83fcc2` has the
fitted builder and its model definitions. Loading those two exact files
from a scratch overlay let the unchanged `EngineCycleSim` construct the
engine from the chip's original 67 mm work order. The simulator supplied
23.205097566493045 kg, 0.33 kg·m², and 0.13770022150403954 m to the
LLVM consumer, which ran the unchanged `_put` body and matched Python in
four cases. The builder itself ran in Python for that check. No workspace
file or branch was changed to make the overlay.

The current `generator_engine_chip` also lacks the two helpers imported
by the submitted chip entry. Both names exist in `4a83fcc2`. Track that
source dependency before an eventual Fabricator retry.

Keep the original chip request pending until the actual producer and
consumer evidence is complete. No engine Python was changed.
