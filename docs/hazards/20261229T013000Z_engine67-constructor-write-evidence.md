# Computed constructor fields in the 67 mm Fabricator request

Trial 6737 stopped in SSA at `engine_state.py:515`. The `sim` selector
had 56 of its 63 field layouts, and `_put.current` could not take a
native argument for the remaining alternatives. The first one was the
cylinder volume written in `engine_cycle_sim.py:2534`.

The reduced failure used a dataclass constructor calling a helper that
divided a nested record field by the result of `max`. The compiler had
exact classes for the operands of the builtin call and no class for its
result. The shared scalar class settlement now derives the result class
for homogeneous positional `min` and `max` calls from their exact
builtin identities and argument classes. Mixed or unproved arguments
stay unresolved.

The record schema now consumes a receiver write's canonical value class
and operand evidence. For a helper, the assignment must match the exact
field declaration and authored target span, and the initializer's
definite call and assignment proof must reach that site. An unrelated
method's write cannot supply the initializer's layout. This uses the
same reducer type evidence for direct writes and helper writes.

The first audit of the unchanged Fabricator request revealed that the
discovered dataclass's source surface omitted its generated
initializer's authored `__post_init__` and its same-receiver helpers.
The source filter now retains those bodies for evidence. Executable
reachability is still determined separately. With the bodies present,
the compiler found the nested fields' declarations but did not use
them to type the reads. Field reads can now follow an exact annotation
declaration in the declaring module, including a referenced class's
schema without its executable implementation.

The computed helper regression passed natively on both branches. The
imported-record variant passed natively and refused in `_put` with the
field declaration lookup disabled. All 11 focused field and dictionary
regressions passed together.

The source-only audit at
`F:/scratch/engine67-compiler/record-selection-6741-annotation-read-audit.log`
found 58 of the 63 selector layouts in the unchanged request. The
cylinder volume and pneumatic port area now have native float slots.
The remaining three dyno values depend on a row selected by identity
from the builder's returned graph. A smaller case at
`F:/scratch/engine67-compiler/constructor-keyed-row-selection-repro.py`
reproduces the failure even with the builder and its list-appending
closure in the function table. Its call result has no class proof in
the reducer, before either the keyed read or generator selection. The
pneumatic trip-speed assignment
needs the present arm of an optional field read proved; intake
temperature is assigned outside construction.

No full Fabricator retry was started. The engine source and extraction
request were left unchanged. No Nodus instance was launched.

An isolated native-consumer probe with the entire live EngineCycleSim
class explicitly bound passed SSA lowering. Its final validator refused
the missing `self` formal evidence for the `stalled` and
`expander_drain_cocks_open` property setters admitted by that binding.
That validation did not run the native consumer. Its log is
`F:/scratch/engine67-compiler/engine67-native-computed-field-typed.log`.

A separate LLVM consumer test loaded the scalar layouts from the actual
request audit's concordance receipt. The selected fields
`_charge_energy_factor`, `_flashback_accum` and `_cylinder_volume_m3`
reached the unchanged Engine Sim `_put`. Using an EngineCycleSim of
the catalogue 420 OHV block family, native and Python agreed at
33.25168 and -14.62332. The test verified the consumer with those audit
slots. It used a catalogue model and did not run the fitted chip.
Its log is `F:/scratch/engine67-compiler/engine67-native-audited-field-probe.log`.
