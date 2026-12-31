2026-12-30 A SHAPE VECTOR STATED JUST BEFORE A CUT WAS READ AS AN UNWRITTEN BUFFER (FIXED, Linux cloud container, on 6b4c3c3fc)

## Wrong record

A traced program longer than `graph_region_node_limit` is emitted as bounded parts. The divider restated only rank-zero constants
in the part that reads them. A rank-one constant (a transpose's shape, a broadcast's extents, a table) became a boundary value.
The LLVM lane never writes a constant to a buffer: it spells it as a literal or a private table of the module that states it. So
the next part read its shape from a slot nobody had filled, the kernel did nothing, and one term of a sum was silently missing.
Whether it happened depended on where the cut fell, so it came and went with statement order and program size.

## Rule

`ssa_bounded_parts.is_constant` (was `is_scalar_constant`): a literal of any rank is not work and never crosses a cut.

## Measured

- `test_a_shape_vector_never_crosses_a_cut_as_a_buffer`, bounds 1, 2, 3, 5: 4 failed without the change, 4 pass with it.
- `tests/test_llvm_bounded_parts.py`: 9 passed.
- engine_toy's `creature_settling` law at a reduced size: failed its certificate before, matches the eager result after.

A native product built from a divided program before this change may be wrong wherever such a constant met a cut. Rebuild it.
