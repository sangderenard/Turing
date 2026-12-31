2026-12-29 TITLE (MEASURED, where): 
# Engine 67 mm row filter effects

The branch merge of a full-slice filter required the store's only user to be
the merge. An intermediate `next` or loop made the source aggregate pass
discard the entire list's row evidence. The reduced source test reproduced
both losses before the repair (`intermediate-filter-before.log`).

The source aggregate pass now distinguishes list membership from effects
on borrowed dictionaries. It checks intermediate reads against the candidate
rows and follows literal-key scalar stores through versions and joins of the
original dictionary. It rejects a join with a different storage origin. The
effect proofs keep the unaffected field origins and invalidate any key that
a store could have overwritten. A selector write invalidates selection when
the earlier value can no longer identify the row. A local coordinate read
can use a proved private sequence of immutable leaves without escaping it.

Five source regressions passed, including a guarded write through the result
of `next`. They assert the exact producer identity of all three independent
fields when the respective key survives. Six adjacent regressions also
passed, including LLVM consumers and the native constructor-helper test.
These results do not establish execution of the fitted builder into `_put`.
See `intermediate-filter-with-row-join.log`.

In the first fitted-builder source audit the contract omitted
`src.compiler.abstract_ui_vehicles`, so `_vehicle_powertrain_graph` was a
declared boundary. The audit resolved that call after adding its source.
The next refusal was the forwarded `node` argument of `emit_ports_graph`
from undeclared `assembly_ports` (`engine-builder-declared-vehicle-forwarding-audit-v2.log`).
An audit declaring the actual graph-writer sources reached 106 lexical
functions and stopped at `drivetrain_graph.py:1675`, `header_plan.groups`.
The native return contract does not carry the newly allocated list held by
the returned `HeaderPlan`. Existing reduced tests reproduce the collection
read refusal for both length and truth tests. The incumbent transport for
record-held sequences in `ssa_aggregate_abi.py` accepts exact forwarded
keyed input storage. This planner builds a fresh list of `CollectorGroup`
records in the callee, so it requires an owned positional result layout.
See `engine-builder-declared-writers-audit.log` and `header-return-baseline.log`.

The isolated native sizing audit also tried an entry annotated with the
real `Engine` and called the authored `size_dyno` and `_put`. Hierarchy
planning still refused `engine_power_envelope` value 3, the `GetAttr` for
`engine.peak_torque_nm`, because its scalar type was unsettled. The audit
emitted no native result (`engine67-typed-dyno-sizing.log`). The three fitted
fields remain pending at the native `_put` gate. Engine Sim Python was
unchanged and the 67 mm Fabricator chip was not retried.
