2027-01-01 Boolean prefix indexing loses the selected row shape (MEASURED, YoungMan constructor 7dbb9e51e and compiler shape/ABI tests)
Indexed 167 in _build_triangle_map fork 2 selects float64[4,3] with a
rank-one bool mask. Treating a bool tensor as an integer gather either
copies the mask shape or loses the unindexed suffix. The dynamic count
and intact row extents must travel together. Read SHAPE_STATE_PAGE for
the exact value before using the tensor class's flat default rank.
A reduced leading axis then recovers [3] from sequence_row_shape.
The original test_leading_axis_reduction_uses_dynamic_sequence_row_shape
also failed on the unchanged base. Its hand-built nodes needed ingestion
identity rows. TURING_DEBUG_SEQUENCE_ROW_LAYOUT=1 exposed the missing scope.
The registered fixtures retain all original assertions. On the clean tree
of 7dbb9e51e the updated selection and ABI tests failed seven cases in
18.66 s. Fixed checkout passed all nine targeted cases in 22.02 s.
The source ABI observer exits at publication. No numerical execution or
native mask kernel is established by this test. Check the independent
return-site retirement in norm before interpreting the next constructor.
