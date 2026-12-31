# 67 mm computed getattr with a default

Trial 6734 failed at `engine_state.py:515` when `_sim_scalars.write`
passed `getattr(sim, name, 0.0)` to `_put`. Adding a default argument to
the passing two-argument reduction reproduced the missing `current` ABI.

The same structural rule now resolves each name in the concorded zip
column against the exact receiver class and field declaration. The rule
uses a literal default for a proven absent member of a closed attribute
namespace. It leaves fields that lack an ABI receipt unresolved. The
closed namespace is derived from a plain source class with explicit
literal slots and no custom lookup. A runtime union presence test returns
one bool and does not request an element dtype from the payload.

The physical record completion reads exact constructor field evidence
before declaring a field unresolved. For a dataclass with a generated
initializer, its unconditional scalar assignments in `__post_init__`
use the existing initializer schema builder. Explicit ABI fields stay
authoritative. An audit of the 6734 diagnostic record found 11 of the
63 `_sim_scalars` field names had storage. Direct constructor evidence
and declarations increase coverage to 52 in the same reduced schema
audit. Other EngineCycleSim fields still need evidence from source
calls, method writes or presence tracking.

Three new LLVM cases passed. They cover mixed float, bool and optional
fields, a present float payload and a missing name using 0.0 in the same
loop, and an unannotated field initialized in `__post_init__`. The
payload test varies the original storage and uses it in `_put` arithmetic.
The combined suite passed nine tests. A separate baseline run on the
prior field-selection compiler refused the three new cases.

Trial 6735 started after the native gate, using the same original
Fabricator request, authored engine source and extraction sheet. The
compiler source is pinned by `record-field-selection-6735.patch`. No
Nodus instance was started. Chip emission remains pending.

A source-and-ABI inspection stopped at the actual chip's compilation-unit
boundary and confirmed the same coverage at `_sim_scalars.write`: 52 of
63 exact names have physical fields. The first unresolved declaration is
`EngineCycleSim._charge_energy_factor`, written in `_build_drivetrain`.
The same audit recorded two further fields whose nominal float class was
already on the concordance without a physical field entry. This was a
source diagnostic against the same request, not a second chip build.

The test that exercises the production `_put` text separately proceeded
past selector and argument settlement, then failed final SSA verification:
its `if_merge#0` conditional branch uses operand 14 with no definition.
The native test above verifies the computed selector through a consumer
that observes field types and a consumer that computes with the float
payload. An additional scratch probe that constructs the receiver inside
the compiled function fails to settle the dtype of the caller's field
payload in `_put` arithmetic. The verified constructor field path receives
the record through its native ABI.

Trial 6735 reached SSA lowering after all 169 structural shells. It
still refused `_put.current` in `_sim_scalars.write` at
`engine_state.py:515`. The selector's closed list contains declared
fields with no layout in this caller. The default cannot substitute for
those fields. The first is `_charge_energy_factor`, written by
`EngineCycleSim._build_drivetrain` at `engine_cycle_sim.py:1084`.
Native engine emission was not reached.

A final reduction verified the constructor-effect boundary. An
unannotated scalar assigned directly by `__post_init__` reaches
`_put.current` and passes SSA lowering. Moving the same assignment into
an ordinary helper called by `__post_init__` reproduces the actual 6735
refusal. That separates the missing field-layout transfer from selection
with the default argument.

Trial 6735 exited with code 1 after 31 minutes 32 seconds. The archived
failure checkpoint is `engine_core.20261228T064836.failed.log.xz`.
