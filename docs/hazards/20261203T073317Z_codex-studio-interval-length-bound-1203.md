2026-12-03 STUDIO CALLED-SPAN LENGTH BOUND (measured, Windows, base 3435c3bc):

The current Studio source interval reduction, `for point_index in range(1, len(points))` inside a called function, refused final concordance before this change. Its `len(points)` builtin call is graph value 16, with one `arg:0` edge to the declared rank-2 float32 span formal (value 1). The control planner rendered value 16 as an external scalar; SSA entry#13 Cast used that value even though it was neither a formal nor produced by any instruction. The old Indexed185 and loop-carried tuple refusals had already been repaired on main; this is the next source stop.

For a direct `builtins.len` call whose sole argument is a declared positive-rank span parameter, loop_composer now spells the range bound with the existing `__iterable_extent_<source-id>__` expression. The incumbent precompile_to_ssa expression handler emits its existing axis-0 extent operation in the preheader. Other len receivers retain their previous control binding. No new extent runtime, fallback, scalar tolerance, SAT law, or Studio page path was added.

Receipts in the managed checkout:
- The real interval-pattern reduction (axes 4x3 and points 8x3 float32, runtime_closure_only) now lowers; its called interval has an entry `tensor_operation=extent` at axis 0 from source value 1. Before the change, the same reduction refused `entry#13 Cast operand 0 is neither a formal nor defined by any instruction`.
- `tests/test_source_tensor_row_iteration.py::test_native_called_tensor_span_len_is_loop_bound`: 1 passed (5.85 s); the authored called function's length-bound loop runs through sanctioned source lowering, LLVM emission and native execution, returning 14 for first=2 and -24.5 for first=-3.5.
- Adjacent existing formal-list length corpus case c376: 1 passed, 656 deselected (12.45 s). The new branch does not capture that list path.

The real interval-pattern reduction still has two LLVMEmissionShortfalls: dynamic `Indexed` row operations in planned regions 0 and 1 have no repository LLVM emission. This branch does not enable the full source SAT product or demonstrate dense beveled D20 throughput/contact stability, WebGPU execution, or live publication. The authored `where` arm dtype observation in 20261201T224000Z_claude-studio-rigid-fountain-link.md also remains unaddressed.
