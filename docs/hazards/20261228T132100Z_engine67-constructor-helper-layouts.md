# 67 mm constructor-helper field layouts

Trial 6735 left 11 real fields out of the selector's physical ABI. A
scalar assigned by `__post_init__` was admitted. Moving that assignment
into a same-receiver helper called there reproduced the missing layout
at `_put.current`.

Source schema ingestion now follows exact authored same-receiver methods
from the initializer. The method declaration, call source span, field
write and value-type evidence are causes of the existing record-layout
row. It joins equal layouts from both sides of conditionals and does not
publish fields initialized on only one possible path. The implementation
uses the source declarations without executing application constructors.

With the native entry fed by a real EngineCycleSim of the installed 420
OHV block's catalogue family, the exact two tested `_build_drivetrain`
fields (`_charge_energy_factor`, `_flashback_accum`) reach the exact
authored `_put` body. The LLVM outputs 37.25 and -12.125 matched Python
for two storage snapshots. The separate field-layout harness uses the
catalogue family because the workspace workshop import currently refers
to a `build_from_block` symbol absent from its `engine_builder` module.
No Engine Sim source was edited.

Trial 6736 ran the original request and original authored chip source
and extraction sheet. A compilation-unit audit of the same request
found that `_flashback_accum` was present in the native
layout, while `_charge_energy_factor` lacked its imported return type.
The audit confirmed `fuel_network` was loaded by source pursuit after
the first schema survey. The follow-up candidate reconciles exact
constructor field receipts at the post-pursuit ABI reattachment.

The nested native regression also exposed that a signed float literal
is an AST unary expression. The follow-up reads signed literals through
the existing source literal evaluator before joining the branches.


The post-pursuit schema audit on the unchanged chip request moved from
53 to 56 out of 63 selector names. Both test fields are now in the exact
chip caller's ABI, as are `_fuel_rack_frac` and `_map_frac_na`. The native
donor-model probe and all eight focused regressions passed on the same
compiler source used for trial 6737. This includes two transitive helper
calls, matching conditional-arm layouts, and a signed initializer value.

The running 6736 compiler was superseded after the audit isolated the
late declaration. Its source and partial compiler log are retained with
a supersession receipt. Trial 6737 uses the same request, authored
source and extraction sheet and is pinned by
`record-field-selection-6737.patch`. No Nodus instance was started.

A separate LLVM regression imports the helper's return declaration from
a second module. It fails on the exact 6736 compiler and passes with the
post-pursuit schema reconciliation. A separate reduction also verified
that a potentially skipped helper does not publish a definite field
layout.

Trial 6737 reached SSA lowering and refused `_put.current` again at
`engine_state.py:515`. The exact caller audit resolves 56 names. The
first remaining field is `_cylinder_volume_m3`, assigned in
`_recompute_firing_angles` (`engine_cycle_sim.py:2534`). The proof for the
assignment now follows the constructor's helper, but the compound value
still lacks a physical layout. A reduced example with an annotated
geometry record and the same division and `max` expression reproduces
that remaining gap. The other unresolved fields include filter-selected
dyno node attributes, conditional pneumatic calculations, and one field
first written after construction. The 6737 native backend was not reached.

Trial 6737 exited with code 1 after 32 minutes 44 seconds. The saved
failure checkpoint is `engine_core.20261228T074553.failed.log.xz`.
