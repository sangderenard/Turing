2027-01-01 UTC  Iterating tensor shapes with a rank-zero fallback

The full constructor on fc63cc235 reached Mul 9 in nonzero. Its rhs is
Input 1 of For 46 over Phi 45. The stride loop also uses this shape.
The immutable arms are (1,) at 7 and tuple(self.shape) at 40. In the
dynamic rank-one specialization the length is not a static extent.
The declaration of AbstractTensor.shape.fget says Tuple[int, ...].

The loop projection now reads the existing primitive sequence return
rule on the exact installed property, follows the resolved builtin
tuple and accepts the element class only when both Phi arms agree.
A tuple cannot borrow a class from a mutable initializer. All value
classes derive from the operands and declaration or immutable members.

The public-entry test in tests/test_tensor_shape_iteration_class.py
failed on fc63cc235 at the unresolved extent (27.91 s). The same test
and tests/test_iterated_display_class.py passed in 51.16 s, including
conflicting fallback types and an unrelated receiver. Unit plan only.
Check the real nonzero specialization in the next full constructor run.
