2026-12-31 YoungMan compile: one record, and the graph reverse of a column view (MEASURED, claude/youngman-compile on main 728d4831):

- docs/YOUNGMAN_COMPILE.md is now the single continuable record of the YoungMan
  compile loop: its rules, the attempt harness (tools/youngman_compile_attempt.py),
  where each entry stands, and every stop with its fix commit or "open".
- R9: a graph-native function's constant with no tensor descriptor and a builtin
  literal value (bw_slice's generated `slices` tuple) now gets its
  SOURCE_LITERAL_VALUE and source-value-class rows, derived from the constant's
  identity record, at graph-function admission
  (process_graph_function_linking._admit_graph_tensor_classes).
- R10: the structural fold builds a Python `slice` only when every operand of the
  node is a lower/upper/step bound.  The graph tensor `slice` op (operand role
  arg0) had been folded to slice(None), and the retained forward views reached
  LLVM as bare slice constants.
- R11: the planner records the basic_index contract (basic_index_axes,
  basic_index_source_shape) for a graph `slice` op from its own `slices`
  attribute through normalize_basic_index; the shaped tensor lowering admits a
  `slice` carrying that contract and lowers it as `basic_index`.
- tests/test_graph_reverse_of_a_column_view.py: the reverse of x*x over p[:, 0]
  compiles to LLVM, runs, and gives 2*p[:,0]*seed in column 0 and zeros elsewhere.
- Not caused by this branch, measured the same at 4fbc455a:
  test_shape_tuple_arithmetic_folds_before_the_reshape fails all three cases on
  `call to unknown function 'llvm.copysign.f64' in binary_value` (C lane).
