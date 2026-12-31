# Owned positional list fields across record returns

The fitted builder source audit reached `header_plan.groups` in
`drivetrain_graph.py:1675`. `plan_exhaust_header` creates the list on its
own returned record. A class field declaration alone had been used to
describe the list, with no contract for returning its data and live extent
together. `record-list-return-before-scalar.log` and
`record-list-return-before-records.log` reproduce the refusal with a list
of integers and a bare list populated by authored records.

The reducer records an exact demand on the authored call, then ABI
completion checks the list birth at each return and preserves the record
field's original storage. Bare list element types come from the authored
list display and the exact recorded writers. SSA call linking uses the
same table descriptor, heap owner, length and capacity through caller
and callee. The physical pointer cell keeps its type independently of the
column's element type. A one-column record still expands its row into
the declared field rather than passing the undivided record as a scalar.

LLVM parity checks cover empty and populated lists, both annotated and
bare record lists, and repeated reads of the same typed scalar list. The
first experiment also admitted field replacement after construction and
returned zero in three cases. The checked return-site binding restores
the refusal for assignments the current storage contract cannot carry.
`record-list-return-gated.log` records 18 passing focused cases.
The separate explicit branch rebinding test also refuses safely
(`record-list-return-rebound.log`).

The imported real planner separately reproduced an effect attributed to
two different lists at `exhaust_header.py:256`. `pts.extend` reads `[pos,
pos + ...]` in its branch. The old loop summary looked up `pts` again at
the enclosing loop and found `[pos]`. `header-planner-mutation-audit.log`
records both receivers. The loop summary now reads the mutation's exact
operand from the process-graph concordance, instead of resolving the
variable again after reducing the body.

The next source receipt proved that both direct append sites produce the
same `exhaust_header.CollectorGroup` class. The physical schema is keyed
under a local name and cites the module's class declaration. Resolving it
through the existing ProgramABI class identity lookup lets the real
planner complete compilation-unit planning, as recorded in
`header-planner-qualified-row-schema-audit.log`. The three case fixture
in `record-list-return-qualified-layout-v2.log` checks native parity for
the two local record returns and planning for the imported record return.
The imported native probe then found the late schema refresh replacing a
complete constructor with a projection of the same source class after
normalization had removed its decorator. Reusing the earlier constructor
proof for that exact class allows LLVM to execute the imported case too.
`record-list-return-qualified-layout-native.log` records five passing cases,
including those three native list returns, the branch-rebinding refusal, and
the lexical loop-mutation planning check.

The fitted-builder audit also completed source extraction for all 106
lexical functions. In `_emit_main_bearings`, the effect analyzer required
a resident input for the unused `engine` formal and discarded the callback
binding when it was absent. Signature binding now checks every authored argument for duplicates
and defaults, then maps only materialized formals into the callee's graph.
The returned-list callback repro failed at `_put` before this change.
It passed LLVM with the unused formal after the change, alongside the existing
forwarded callback and keyword-spread variants (`unused-source-formal-before.log`,
`unused-source-formal-after.log`).

The follow-up fitted source audit binds `_emit_main_bearings` and continues
to `emit_dressing_graph` at `drivetrain_graph.py:1548`. The call signature
binds there. The node writer is captured by the local `_bung` helper,
where the old effect analyzer refused `closure:node` as a call operand.
`engine-builder-dressing-binding-audit.log` records the original actual,
the `node` formal, and the nested capture. The reduced captured-writer
regression passes the native consumers (`nested-writer-capture-native.log`).
An additional reduction without any direct writer call found that call-target
resolution had kept the code address but dropped the binding identifying
the captured callback. The call-target fact now retains the exact lexical
read and its canonical name binding. That lets the effect analysis select
the original factory invocation and recover all three field origins from
the nested writer. `exact-closure-callee-regressions.log` records five
passing checks, including this source proof and four native consumer cases.
Lowering the complete reduced builder itself still stops at native string
comparison of the row key before emission (`nested-graph-writer-ssa-repro.log`).
All three downstream value origins are still absent in the fitted audit.
The next audit includes the capture and binding changes. It clears the
dressing writer and its four `_bung` calls, then stops following the writer
inside `emit_universal_parts` at `drivetrain_graph.py:2299`
(`engine-builder-capture-transport-audit.log`). It produces no native result.
The reduced source audit identifies `duct_routing.lay_routed_pipe` as the
first unresolved callback target. Giving the diagnostic contract the routed
pipe source reaches the definition, but the reducer was only publishing
callable addresses for simple name calls. The reducer now publishes the
function's address for an exact module-qualified call without an instance
receiver. With that repair the narrow audit proceeds through callback
forwarding and stops at the separate list and row effects check for the
mutable sequence passed into the parts routine
(`universal-parts-qualified-route-audit.log`).
`proven-qualified-callback.log` checks the exact callable address for a
module-qualified call and the original field producers for the local case.
Separately,
`header-planner-ssa-audit.log`, using an isolated list input, proceeds to
SSA and refuses `_is_radial` indexed value 15 for an unproved element
type. The smaller probe using the actual annotation from `cylinder_port_layout`
reproduces the same refusal at `g.crank_centre[0]`
(`authored-cylinder-radial-audit.log`). Neither probe produces an artifact.
Another reduction uses one record with an indexed vector field. The
`Vec3` alias to `tuple[float, float, float]` reproduces the refusal, while
the inline tuple annotation emits complete LLVM. Those inputs and results
are in `annotated-vector-field-*-before.log`.

The exact nested-list mutation source case passes compilation-unit planning
(`loop-lexical-mutation-regression.log`). A native run of that shape exposed
a separate continue-edge issue. The arithmetic-only repro also returns 14
instead of 32 for five iterations. Its source record carries the new total,
but the native latch compares the old update identity with the nested loop's
result port. That path does not have native parity yet. See
`continue-nested-control-audit-v2.log`.

These checks do not establish native execution from the fitted builder to
all three dyno `_put` calls. Engine Sim Python is unchanged. The actual
67 mm Fabricator chip has not been retried and no runtime was launched.
