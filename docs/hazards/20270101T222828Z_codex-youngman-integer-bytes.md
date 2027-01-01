2027-01-01 Late scalar read contracts on argument edges (MEASURED, Windows py -3.11)

The early scalar plan for an indexed copy can be empty even when the
writer-checked plan during ABI settlement knows the exact row class.
See obs-mix-2 and obs-mix-3 in F:/scratch/codex-youngman-map-loop.
The latter's extra post-refusal observer lost access to the book during
cleanup. Its earlier in-pass ABI samples were recorded before cleanup.

Do not supply a default type or pin the first plan across rounds.
Consume the exact actual, formal and call edge at linked settlement,
and use that round's planner on the full wrapper with its function table.

tests/test_linked_indexed_actual.py failed on the base with combine Add 2
unsettled. The repair passed in 56.51 s and LLVM ran three checked inputs
without external slots. Integrated retry prng-a9 remains separate.
