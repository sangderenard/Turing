2027-01-01 Nested enumerate loses exact tensor row columns (MEASURED, constructor 8748596e3)
In _build_triangle_map the counter already had an induction proof. A
rank-two int64[6,2] argument (5) reached builtins.enumerate 235, yet its
nested target inputs 11 and 13 had no dtype. Do not infer it from their
subsequent int calls, or from the unrelated comprehension targets 12 and
14. Extend tensor_row_iteration_targets to follow the concorded builtin
and its actual. The installed descriptor writer requires exact rank and
width. Test tests/test_enumerated_tensor_row.py failed in 47.34 s before
the repair and passed in 27.40 s after it. This checks column provenance
before emission. The integrated constructor must still check the fork.
