# Engine 67 mm optional record selection

Base `81e21cacb`. These are compiler checks against unchanged Engine Sim
sources. The Fabricator chip retry is still gated on native field proofs.

## Selected air source

The native reduction of `AirStack.outside` named a getter result without a
producer. The getter's exact admitted body reads `self.garage` with ordinary
attribute dispatch. Ingestion now records a projection from the property read
and the getter's return expression to the declared receiver field. The caller
keeps the original field's storage and its optionality. A getter that computes
its result keeps its call.

The merge then exposed two distinct defects. The field-demand survey skipped
both record inputs to the merge, so `temp_k` appeared as an unbound scalar
formal. Once the field demand reached both records, the compiler could select
the payload. But the control planner resolved `source is not None` using the
older `garage` binding. With a selected bay and no garage, that made the native
test return 295.65 instead of 316.5. The concordance now carries the field
demands to both inputs and binds the presence test to the same selector and
record arms as the payload.

LLVM with the real `AirStack` source matched Python for these five combinations
in `air-intake-merge-real-native-control.log` in the compiler scratch folder.

| Selected side | Garage payload | Native and Python |
| --- | --- | ---: |
| Bay | Absent | 316.5 |
| Garage | Absent | 295.65 |
| Bay | 0.0 | 316.5 |
| Garage | 304.5 | 307.0 |
| Garage | 0.0 | 2.5 |

The 23 native record and mapping cases passed. The control file had 11 passes
and three failures. All three failures reproduced in a tracked-source export
of `81e21cacb`, which also rejected their unscoped synthetic graphs. See
`air-control-native-suite.log` and `air-control-head-baseline.log`.

A case with both arms optional exposed a second control classification issue.
The inserted inverse of the selector was tagged as coordinator metadata even
though an elementwise operation consumed it. Keeping that generated negation
as a Boolean producer made the native tests pass for both `is None` and both
arms optional. See `air-both-presence-numeric.log`.

Source-only audit 6751 admitted `air_volumes.py` and reached 374 function
graphs with 27,674 nodes. It resolved 59 of the 63 fields used by the engine's
selector. The actual intake assignment received value 263, `source.temp_k`,
whose input was value 258, the unresolved source-record merge. Its first arm
was `air.bay` from `_ensure_air_stack()` at value 6, which had no class fact.
The real helper returns `self._air`. Its admitted factory's written
annotation is quoted under postponed annotations, so interpreting the
annotation once left a string. Source pursuit now joins the exact factory
annotation, the owning field, and the helper's authored return. It identifies
the actual class `air_volumes.AirStack` in
`air-cache-method-source-quoted-return.log`.

The reduced unannotated method returning a held record exposed a separate
frame problem. A caller's field demand now reaches the callee's held input
path. That settled the callee's return to a real `float64`, but the caller's
record descriptor still pointed to a proposed result slot when the native call
returned its input frame slot. Binding the record descriptor to the same
concorded frame selected by the call removed the orphan `output.value`
formal. Native evaluation returned 11.0, 9.5, and -123.375 for the three
reference inputs. See `air-cache-native-call-link.log` and
`air-cache-native-frame-result.log`.

Source audit 6753 retained the getter projection on the real local `air`
binding. The write in `_step_air_and_emissions` still has no scalar class
for `source.temp_k`. At values 110 and 114 the audit knows the bay class
and the garage's declared `AirVolume | None` respectively. The merged
record at 262 still had no source class contract in that audit. The reduced
case with an `AirStack` returned by `borrowed_air()` then isolated separate
type and storage failures. The source analysis now reads the exact
presence test and both receiver arms to establish the class of a field
read in the present branch. Demand for the scalar slot reaches through
the record selection and the method return. In native linking, nested
optional records carry a Boolean member and the record Phi selects that
member under the same predecessors as the payload. The return audit walks
the complete nested descriptor to confirm the leaves were supplied.

The real `AirStack` fixture with a borrowed receiver matched Python for
all five rows above. The original method that creates or updates the
engine's air stack and the engine field's lifetime remain separate checks.
See `air-cache-local-property-source.log`,
`record-selection-6753-intake-local-property-audit.log`, and
`air-borrowed-record-presence-native.log`.

Audit 6754 checked the unchanged chip's source closure with the guarded
record read proof enabled. Value 267, `source.temp_k` at line 2095, now has
exact source class `builtins.float`. Both writers of
`_intake_source_temp_k` reach the receiver write survey as `float64`.
The separate `_put` field layout remains at 59 of 63 names. The late
intake storage and all three dyno fields are still open in that layout.
See `record-selection-6754-guarded-intake-source-audit.log`.

The field's lifetime is a distinct demand. The engine can read
`_intake_source_temp_k` with a default before the first tick. A standalone
reduction of a class whose subsequent method first writes a float reproduces
the gap on both versions. In `late-field-after-write-preserved-default.log`,
the root lacks typed `linked_method_receiver_storage`, and both specialized
`score` calls have empty `Ret` operands. A declared field with the same spelling
passed native testing with initial values 12.0, 0.0, and -4.25. That checks the
ordinary record read and does not prove the late field's lifetime.
An explicitly declared nullable field also survived the guarded write and
two calls with different fallbacks. LLVM matched Python on the absent,
present, and present-zero paths (21.0, 31.0, and 25.0). That test proves
the available nullable storage representation. The actual field is absent
at construction, which still requires a source presence contract that can
distinguish missing attributes from attributes explicitly set to `None`.
See `declared-optional-field-after-write-native.log`.

A plain class with an annotation and no initializer assignment gives
the compiler a payload type but still fails frame linking. The callee's
`score` asks for `Sim._stored`, which the constructed instance has no
slot for. An annotation does not establish attribute presence.
See `late-annotated-but-unassigned-native.log`.

## Builder return

The reduced graph factory returns two lists and their two writer closures.
The graph builder selects the closure declarations, but the lexical capture
receipts only identify the lists inside the factory. The caller uses have no
operands connecting them to the lists from their particular factory call.
Numeric ABI slot enumeration also treated an absent numeric slot as a value
ID and threw `TypeError` converting `None` to `int`. It now treats that slot
as absent numeric evidence. The reduced program consequently reaches the
unresolved `_put.current` type demand, rather than crashing. See
`dyno-row-factory-source-trace.log` and `dyno-row-factory-slots-native.log`.

The route guard depends on the keys of the edges before annotation. It reads
`"fluid_route_class" in edge` before annotation writes that key and uses the
old result only if `obstacle_aware_route` is absent. Runtime observations of
the fitted engine give expected test cases. They cannot supply compiler facts
for the guard. The builder uses keyword spreads and can clone and replace
edge rows. The compiler must follow the original list through the writer
closures and their consumers to prove which keys can reach that guard.

The source reducer now redirects nested function occurrences to their exact
function values before removing the occurrences. `new_builder` retains all
four authored tuple positions. For direct calls, the source aggregate pass
joins the callback and its captured list to sibling slots of the same factory
call. It reads the callback's lexical capture and append effect without
matching list names across scopes. The reduced builder now supplies all three
row fields to `_put` in LLVM. The test's records enter through the native
consumer ABI. The real builder also passes its callbacks into helpers such as
`_vehicle_powertrain_graph`; the direct-call proof stops at that boundary.
See `dyno-row-factory-retained-slots.log`,
`dyno-factory-capture-proof-trace.log`, and
`dyno-row-factory-capture-native.log`.

The reduced callback proof now follows exact actual-to-formal links
through two helpers and has a separate test with competing factory
activations. The source-only engine audit still cannot prove preservation
of the builder row through the routing call. The real helper chain includes
conditional callback invocations and different keyword sources.

The local route-guard reduction now proves membership for the original
dictionary and its version after `setitem`. The control planner previously
folded a constant-valued conditional expression without retiring the
rejected arm. The native product ran a required lookup from that arm and
raised `KeyError` for a miss on `get`. Expression specialization now uses
the selected operand's identity even when that operand is a literal, so
the rejected arm is retired. All four LLVM cases passed, including
the explicit required lookup that still raises. The key domains of the
real builder's edge collection remain open. See
`dyno-route-key-version-native-regression.log`.

A Python reference of the fitted model contains 50 distinct dictionaries
among its 50 fluid edges. Both routing keys are absent at annotation entry,
and the obstacle helper is called zero times. The compiler's source proof
also needs to establish that iteration cannot visit one dictionary twice.
It must account for the builder's copies, filtering, and keyword forwarding
before the first annotation writes `fluid_route_class`. See
`fitted-engine67-route-object-identity.log`.

The staged mapping tests also exposed a write-order defect. The native
prologue emitted an indexed assignment before the source dictionary
display ran its clear and initial stores. LLVM then raised `KeyError`
for the overwritten table. The lexical scheduler now owns that indexed
effect, and the prologue verifies that ownership before emitting stores.
The table keeps a common tagged layout for all writer types, while a
literal-key read can use the proven physical arm of its exact version.
LLVM read back both values for the mixed table and preserved the old
float across an overwrite of the same key by an integer. See
`dyno-route-lexical-map-store-native.log` and
`dyno-route-overwrite-key-version-native.log`.

The mixed table's numeric result initially hid an out-of-bounds store. Its
key column had capacity two, while the generated type-tag and float columns
had no extent and the host allocated one element each. The compiler now
records each physical companion under the same resident sequence descriptor.
The shared storage requirements apply the sequence's proven capacity to
these columns before passing their addresses to the store and lookup
helpers. The focused regression checks capacity before executing the
native artifact. See `dyno-route-column-storage-bounds-audit.log` and
`table-column-storage-focus.log`. The broader run had 87 passes and five
type-union failures reproduced with the same diagnostics on the unchanged
compiler base. See `table-column-storage-broad.log` and
`tagged-union-five-head-baseline.log`.

The real intake path also writes to the selected `AirVolume`. The first
LLVM repro returned 25.0 where Python returned 35.0. The selected field
had a proven source class, but the scalar planner had not read it and
lost the augmented assignment. When the assignment was retained, the
field merge needed the selected original slot as its destination. The
concordance now connects that slot selection to the original record
members. The write follows the same predecessor as the record. Values
read before a store retain their own loads. In particular, the SetAttr's
activity binding is at the target evaluation, so its store completes
after evaluating the right-hand operand.

The real `AirStack` repro compares both selected branches, garage
presence and absence, and reads before, between and after two writes.
All four comparisons passed in LLVM. See
`air-selected-record-reference-snapshot-native.log`. This proves a
borrowed stack's field access. The 67 mm source still has to materialize
its lazy stack and the intake-temperature field that appears on the
first tick.

A separate regression exercised the same record write and read lifetime
contract in LLVM, C and Fortran. It checked both physical input slots and
the return value for each selected branch, with positive and negative
increments. All three backends passed. The reduced builder with a
closed keyword spread forwarded through a second function also passed
the native three-field consumer test. This is still a reduced builder
and does not establish the key domain of the full routing pipeline.

The later source audit of the unchanged 67 mm submission reached the
compilation-unit boundary with 376 functions and 27,980 graph nodes.
It resolved 59 of the 63 names in `engine_state._sim_scalars.write`.
The unresolved receiver fields were `_dyno_drum_radius_m`,
`_dyno_inertia_kg_m2`, `_dyno_mass_kg`, and `_intake_source_temp_k`.
Both authored intake-temperature writes carried `float64`. That evidence
describes the payload. It does not establish attribute existence before
the first tick or when a zero-period or stopped advance skips `step`.

`build_drivetrain_graph` returns the mapping that it hands to
`annotate_fluid_routes`. The source proof reaches the exact original `nodes`
member and the caller's reads. It cannot certify the callee's preservation
of that member at the reached `_obstacles` call. The original node and
edge members also name versions joined after conditional full-slice
filtering. See `record-selection-6756-publisher-audit.log`. This was a
source audit stopped at the compilation-unit boundary, before native
chip lowering.

The read-only call proof now follows the borrowed mapping through the
authored call frame, including keyword arguments and a consumed result.
It requires a source proof that each other operand is independent and
rejects escapes of the borrowed mapping or unproved mutable members.
Native reduced tests covered old and new call shapes. A row whose key is
a formatted string can be excluded by an incompatible authored prefix
or suffix. Ambiguous formatted keys remain possible matches.

A reduced `dict.get` reported 35.5 instead of 45.25 when the missing
key's default was `span * 3.0`. The native helper had received defaults
only if they were literals. The exact fallback argument now survives
through the lexical lookup and is supplied to the existing native
lookup helper. Native checks covered hit, miss, read-before-write, and
an eager argument that mutates the same mapping before lookup. The
latter exposed a second failure in SSA geometry after source call-frame
expansion. The geometry now reads the exact caller-qualified argument
and linked-member cells for that call. It previously saw only the
unchanged identities of the storage values.

`engine-source-concordance-regression.log` records 60 passing tests
for the combined mapping and record suite before adding the later
filter and eager self-mutation regressions. The initial conditional and
unconditional full-slice filter cases also passed natively. The filter
proof retains the original row identities and distinguishes possible
from guaranteed membership. Append positions must have an exact order
relative to the filter before its predicate can be applied to those rows.

The second source audit (`record-selection-6758-deferred-field-audit.log`)
still found 59 of 63 at the compilation-unit boundary. In contrast, a small
native case admitted the same kind of late scalar write. It reserved an
independent presence bit and used the authored default before the write.
A stored zero had the presence bit set and passed zero to the caller. The
test covered literal and computed attribute names. A separate imported
class test with an explicit record ABI matched Python on skipped, positive,
zero, and negative writes (`deferred-cross-source-explicit.log`). These
checks establish the reduced behavior and leave the engine's missing field
open.

The mapping proof now distinguishes a key whose absence is established from
a key that a dynamic argument pack might supply. Read-only callers can
observe scalar fields across an existing row list, including an optional
field with an immutable default. The proof checks the original row's other
uses before trusting the display it came from. A fresh set of primitive
values is independent of the borrowed mapping. A sibling dictionary with
an unproved key object cannot serve as an independence proof because the
callee can receive references through keys as well as values.

Audit 6759 located the actual intake mismatch. The authored method placed
the outer `if` at body slot 33. Destructuring earlier in the method expanded
one statement into four and put the same `if` at slot 36. Both normalized
stores had exact `float64` payload evidence, but the separately parsed class
still named the authored target spans at slot 33. The typed writes now carry
their authored target cell from ingestion across normalization. The class
view and the write survey join on that cell. The activity graph keeps the
normalized locations for scheduling.

Audit 6760 confirmed both writes reached that original slot, but their
definition identity still differed between the full class and the method
snippet. `textwrap.dedent` changed the method's multiline docstring. Parsing
an indented snippet in a temporary parser block retains its actual string
contents and original columns. The selected definition then matches the
class declaration, including its two exact authored store cells at lines
2095 and 2098 (`engine-intake-authored-store-identity.log`).
Audit 6761 reached 60 of 63 layouts in `engine_state._sim_scalars.write`.
`_intake_source_temp_k` has a `float64` payload and its own presence slot.
The three dyno fields remain open. The submitted source matched audit 6759
byte for byte. Neither audit passed the compilation-unit source boundary.

The imported-class regression reproduces this with an ordinary tuple
unpack before the two field writes. With the authored target link disabled,
the computed `getattr` failed to deliver a layout to the native consumer.
With the link enabled, LLVM agreed with Python on the skipped, positive,
zero, and negative cases. See `deferred-cross-source-moved-baseline.log`,
`deferred-cross-source-moved-proof.log`, and `engine-authored-store-regression.log`.

The wider native suite exposed a first-write regression in dictionary
unpacking. Once a string key's column was typed, the scalar key writer
installed the correct word. The first store into a new mapping could arrive
with the column still untyped. It then passed the original glyph-backed
value into the keyed store. The first store now creates the same scalar
word from its exact authored literal when it establishes an integer key
column. This keeps copied keys, overwritten keys, and required lookups in
the same native representation.
All ten focused LLVM mapping checks passed after the repair
(`engine-keyed-word-regression.log`). The computed in-place fallback also
matched Python in C and Fortran (`engine-keyed-word-c-fortran.log`). The
broader run before this fix reported 74 passes, this regression, and the
same three control-fixture failures seen on the untouched base in
`air-control-head-baseline.log`.

The list-filter proof tracks literal tuple concatenation, either arm of a
conditional tuple, and copying the joined iterable into a set. It checks
for storage edits or escapes before treating a constructed set as a closed
domain. The native reduced filter passed with both arms and three selected
record slots (`engine-pattern-membership-typed-operands.log`). The actual
builder's source probe can now read the purge set built from the engine kind.
It advanced to the earlier transverse-installation filters, where each
slice update also has uses inside the taken branch before the list rejoins
its original storage (`engine-builder-domain-storage-audit.log`). Those
uses and the routing helper's effects still need proofs.

In the reduced native constructor test, all three builder projections have
`builtins.float` source evidence and the declared record contains all three
fields. A `getattr` on an object created in the same function had lacked the
caller's record view. Structural lowering now joins the exact constructor
declaration to its existing record schema before selecting an attribute.

That exposed a separate constructor execution gap. The record literal had
only copied the constructor arguments into the record. Its `__post_init__`
never ran, so the three computed fields reached SSA as free formals. For a
supported scalar dataclass with an ordinary `__post_init__`, normalization
now spells the generated initializer's call to that method after writing
the argument fields. A small version with plain scalar writes exposed
duplicate incoming leases. The receiver link now uses the slot that the
exact incumbent field descriptor already owns. Both native runs matched
Python with all three values reaching `_put` (`339.0` and `-305.875`,
`native-dataclass-own-incoming-slots.log`).

The runtime builder still reaches a separate collection issue. Its
integer selector variant fails at the resident birth of a list of dicts.
In the ordinary variant, the source type of `row['id']` is `str`, but its
comparison has no physical column for that string. A smaller reproduction
uses a runtime list index to select a private dict and then a runtime int
key to read its value. This independently failed at the dict's birth.

The concordance can now declare an ordered list display's own private
dictionary births when their existing scalar key/value layouts agree.
The list holds child handles and owns the same keyed columns, row stride,
lengths and live flags used by existing child tables. The ordinary dict
stores fill each slice. A positional selection creates one view at its
authored location, before branches use it. Both LLVM reproductions passed
with integer and literal string keys, unequal row lengths, negative list
indices, missing keys and out-of-bounds indices
(`owned-keyed-rows-lexical-regression.log`). The real builder also needs
heterogeneous dictionaries and row storage that can be returned and
filtered while preserving alias identity. The new proof covers private
local dictionaries and leaves the real engine's three fields pending.

The Fortran test found two storage errors. The native table status check
indexed a selected row's status address a second time. It now uses the
same address reader as other sequence operations. Fortran also treated a
selected column's extent as a public input when the capacity was defined
by an instruction in the caller, and its workspace left the pool capacity
and stride at zero. It now materializes values used in extent arguments
and uses the same static child-pool dimensions as C and LLVM. The two
regression programs passed in all three backends
(`keyed-child-shared-capacity.log`). LLVM and C checked native exceptions
in process. Fortran checked the successful cases. The established
constructed-pool test passed with GNU Fortran 16.1
(`engine67-constructed-pool-gnu16-materialized-extents.log`).
The standalone Fortran shell also ran an indexed and keyed read and
returned `96.5` from its own initialized workspace
(`owned-keyed-rows-fortran-standalone.log`).

The real builder independently refused the enclosing test at
`drivetrain_graph.py:1117` during source control ingestion. The `If` was
present in the graph, including its exact AST object. Its registered
identity pointed to the original span revision, while the nested activity
point named a later revision of that same occurrence. The activity writer
now follows the exact read-scope copy chain and binds the current span when
its occurrence and syntax kind match the original. A reduced nested branch
failed with the old exact-revision join and passed natively on all three
inputs with the repair. The fitted builder crossed the source control
boundary and reached compilation-unit planning
(`engine-builder-forked-activity-source-audit.log`). At that boundary, the
filtered node and edge lists still had no complete row proof and none of
the three dyno lookups had a source class. The audit left chip lowering
pending.

The first two slice revisions have different intervening effects.
`nodes[:]` feeds the clutch-selector comprehension before the versions
rejoin. `edges[:]` feeds both a loop that can write edge identities and a
mount-selector comprehension before rejoining
(`engine-builder-filter-version-uses.log`). A smaller source proof now
accepts a `next` selection with a literal default as well as a required
selection. It still requires the original row identity and refuses to
ignore an effectful default. Both focused native field consumers passed
(`engine67-next-literal-default-native.log`).

A direct projection of a call result had discarded its call frame before
checking whether the returned formal named caller storage. The projection
now follows the invocation before reading the return. If a callee returns
one of several arguments, the other arguments must have independent
storage or immutable scalar values. A shallow builtin copy of a tuple of
proved immutable scalars satisfies that check. The regression retains the
original value for independent dictionaries and rejects the stale proof
when both formals alias the same dictionary. The literal-default and
copied-coordinate native consumers also pass
(`engine67-direct-call-return.log`).
