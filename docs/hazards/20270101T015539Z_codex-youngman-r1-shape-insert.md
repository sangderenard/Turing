2027-01-01 Restore a reduced axis through private list insertion (MEASURED, Windows Python 3.11 on c36ef3e5)

The trainer-card graph VJP of (p*p).sum(dim=1) stopped on input G of
expand_to. The authored expand_reduction has a private list copied from
a shape tuple, a single unconditional insert per static axis, and a later
tuple reader. PROVEN_LITERAL already had (4,) and (1,). The unroller
published appends to empty displays only. Never lift the structural
fold's mutated-sequence guard to publish an initializer as the final list.

The source graph and graph reverse have different optional extraction
attributes. SOURCE_PYTHON_IDENTITY, SOURCE_SEQUENCE_MUTATION and their
canonical origins identify these calls across the specialization.
PROCESS_GRAPH_OPERANDS orders the argument before the callee. Query by
role. The private writer and its readers must execute under the same
controls, with the copy before the loop and the reads after its exit.
Use the existing loop member publication and keep the literal proofs.

The focused regression tests/test_graph_reverse_of_an_axis_sum.py failed
on c36ef3e5 in 54.14 s and passed with this repair in 51.25 s. The emitted
LLVM VJP ran with upstream values [1, -2, 0.5, 3]. Every gradient entry
equaled 2 * points * seed[:, None] exactly. This verifies axis 1 of a
(4, 3) input. The three-column sphere graph is a separate check.
