# Specialized constructor frame storage and YoungMan bootstrap

The constructor call linker now mints the remapped caller slot from the
callee's owning structural concordance and materializes the SSA occurrence
from the caller's posted row. This applies to nested table-pool members as
well. Previously the new identity and resident value took dtype and shape
from the mutable constructor occurrence, while physical layout came from
the concordance. A specialized frame could therefore copy contradictory type
and layout evidence.

The authored catalogue used to preselect `__init__` as class layout
support, then skip its dependency walk when it was itself the requested
entry. The ordinary walk now runs for the requested constructor. The real
YoungMan project run discovers `CompositeGeometry.__init__` and the
constructor's authored dependencies, without adding a package-specific cut.

The diagnostic geometry replay located the previously untyped workspace
slot in `CompositeGeometry.network_geometry`. Both the exact constructor
slot and the two-column sequence descriptor were unresolved. The authored
initializer writes `None`. No typed caller or callee evidence supported
publishing a native column width for that slot. See
`F:/scratch/codex-eigen-base-math/youngman-concordance-fix/linker-storage-live-proof.log`.

The authored YoungMan file is unchanged. The reference constructor runs
with 11 Python cache reads in each case and 11 writes cold, zero warm. Both
produce the same `(16, 6, 2)` float64 triangle map. The reference report is
`F:/scratch/codex-eigen-base-math/youngman-call-link/reference-run.json`.

The first standard project round attempted 14 units with the unchanged
authored source and admitted none. Its constructor stops at the record ABI
for `CompositeGeometry.device`. The geometry method partition separately
refuses at the forwarded return, whose emitted entry return has no members.
See `F:/scratch/codex-eigen-base-math/youngman-call-link/standard/round_000/manifest.json`.
Replaying that round against the original constructor admitted zero
activations and recorded zero native calls cold and warm. The cache counters
and output digest match the Python reference. See
`F:/scratch/codex-eigen-base-math/youngman-call-link/standard-runtime.json`.

The automatic resolved-graph pass for the constructor produced 11 units.
Five failed, five were partial, and the decimal-digit glyph helper compiled
without verification. The constructor's own unit still stops on the
`CompositeGeometry.device` record ABI and the pass admitted zero verified
products. See `F:/scratch/codex-eigen-base-math/youngman-call-link/standard/round_000/process-graph-creeps/YoungManAlgorithm.__init__/manifest.json`.
The cold and warm replay after this pass also recorded zero native calls
and matched the reference output byte for byte. See
`F:/scratch/codex-eigen-base-math/youngman-call-link/post-divider-runtime.json`.

The focused constructor partition tests passed. The formal-storage,
owner-book, and dynamic-constructor metadata suite passed 11 tests.
The broader selection had 114 passes and 16 failures. Six failures
reproduced at base revision `7800a9f78`. Ten projection tests hit the
existing local whole-catalogue inventory check on their fixture table.
Two additional constructor-loop tests also failed at base.
