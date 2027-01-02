# An exact scalar call result disappeared after the loop continuation changed

On 8bc4f0108, ctor-8bc4f010 failed at norm multiply 13 after 1372.7 s.
Cross now had a shape before the midpoint comprehension changed.
Rewiring its readers to the loop result withdrew the first norm's
scalar proof along with the division, cross and second norm.

Run py -3.11 -m pytest -q tests/test_reprojected_call_result.py.
On the base, call 39 received the correct float64[3] subtraction.
Its selected return 17 was scalar float64 but publish_call_result_shape
skipped it because it had no extents. The argument of call 42 was
untyped (115.48 s). The normalization-only control without the loop
compiled and ran LLVM, returning 4, 0 and 5 in 121.06 s.

Restoring the withdrawn shape transformation requires the selected
specialization's return cells and the matching single-result decision.
The ordinary Call opcode check missed source calls carrying a canonical
operator. Once the exact edge was readable, the division still discarded
the scalar as a placeholder. Its elementwise rule now requires agreement
of the live return transformation and the decision for this call. A
rank-zero placeholder with no such authority gains nothing.

The source regression passed in 89.96 s with both calls receiving
float64[3]. This check stops at specialization. No interpreter lane,
eager AbstractTensor execution or Python callout supplied an answer.
The final run of that regression with wrong-dtype and wrong-operand
checks, the LLVM cross/norm and the LLVM full norm passed all three
in 185.95 s. The two controls execute without Python callouts.
