2026-12-04 AbstractTensor linalg.solve native lane, work in progress (MEASURED, claude/abstract-lambertw on eb3212ac):

Driver: symbolic_linalg.linear_solve(A, b) for 2x2 SymPy matrices, lowered by
pieces_from_equations through lower_ast_source_to_ssa. It is the first program
to put generic AbstractTensor helper bodies (rank-polymorphic helpers,
loop-carried tensors, Tensor annotations, one value fed to several helpers)
through the native lane. NOT YET COMPILING: SSA lowering completes; the
full-native link gate refuses (see the open hazard below).

Fixed refusals, each at its writer:
- Edge-merge dtype: a stated dtype replaces an incumbent 'unknown' placeholder
  (the return-annotation receipt's dtype) -- `_masked_pivot_rows` 24 "shape
  evidence but no dtype evidence".
- `_physical_type_arms`: an AbstractTensor span arm with an exact static shape
  takes len(shape) as rank, not the receipt's placeholder rank 1 (solve's
  `b.unsqueeze(-1)`, physical disagreement rank 2 vs 1).
- Linked method receiver storage: several receiver names join (presence-only
  readers) instead of raising (`_pivot_mask` M).
- precompile_to_ssa parameter seed: a widthless Python 'int' parameter takes
  the signed width its exact scalar VALUE_TYPE_ABI arm declares (Rule 7). The
  adapter read 'int' as C int32 and narrowed `k` -> conflict with
  `_one_hot_axis(position: int64)`.
- Frame link (fortran_c_shell): a formal that is a declared `ssa_storage_view`
  of the fed storage keeps its own rank; the storage supplies dtype/storage
  only (`_row`'s `selector.unsqueeze(-1)`, rank 1 vs 2), as enrich's
  retained_axis_view already did.
- Math side: linalg `_lu_decompose_inplace` permutation keeps its rank across
  the loop; symbolic_process_graph builds matrix literals from flat one-hot
  bases. Python lane vs numpy: worst abs error 2.56e-13 (n=2,3,4; 150 systems).

OPEN hazards:
- Two spellings of one class: the reducer's `returned_class`
  (topological_reducer ~28420) posts the class_table key 'AbstractTensor' for
  `get_tensor(...) -> "AbstractTensor"`; PARAMETER_ANNOTATION joins post
  'src.common.tensors.abstraction.AbstractTensor'. The abi edge merge unions
  them into a two-arm native union; the type-tag formal is unbound at the
  full-native link gate (solve, _lu_decompose_inplace formal A).
- Nested tuple literal region records stay discordant with their descriptor
  ((16, (), 'int64') vs (2,2) float64); worked around on the math side only.
  Affects corpus c733 list-of-lists.
- Gate (5 files: test_aggregate_call_identity, test_compiled_linalg,
  test_ir_sequence_tables, test_abstract_tensor_indexing,
  test_precompile_to_ssa) was 32 failed / 190 passed both patched and on clean
  eb3212ac BEFORE the last four fixes; not rerun since.
