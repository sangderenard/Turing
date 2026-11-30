# 2026-11-30 — Capacity of a called bytes materialization

In the two-return encoder fixture, both PlanCalls bound source result 21 in
their respective header graphs. Both results were immutable bytes views of
local bytearray 15. Before the repair, linked settlement marked source 14
fixed with unknown element type and the resulting append-slice helper read
an unknown Load. Return 18 was dynamic through a different growth edge.

The growth solver now consumes the resident operand of an exact returned
builtins.bytes materialization, shared with the return writer. Both calls
settled dynamic with int64 elements from their source arena. The first
subsequent native lowering refused mismatched ownership on append-slice,
whose data alone had been redirected. Binding the helper's source members
through the exact returned call frame removed that refusal.

Full reduced lowering passed final concordance. Reloaded repository SSA with
SHA-256 e902d1f82a42cc750e5a30c7ae7c480f356e15262fa0074757e38c4f5b6db43b
passed the two-arm frame assertions and refused each damaged control. The
append-slice helper has typed Loads and the child has an owned result.
Direct C emission of the child reaches private-root-storage-unproven for
its two inputs and two leased arena cells. The wrapper lacks a public
owned result. Native execution remains unverified.
