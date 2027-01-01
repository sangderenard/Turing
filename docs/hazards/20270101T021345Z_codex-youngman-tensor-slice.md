2027-01-01 UTC  A basic tensor slice lost its source class

Constructor 265a4639 stopped at _edge_lookup Indexed 23 (516.4 s).
The book records a tensor result at 22 and a Slice at 10. The class
fixed point only checked bytes for Indexed and skipped tensor operators.
Use the operator writer's AbstractTensor.__getitem__ declaration, the
concorded base class and the exact base and index operand cells for a
basic slice load. An integer index can return a native scalar.

tests/test_tensor_slice_source_class.py failed on 265a4639. The focused
public-entry test passed in 23.70 s with the fix, checking the dunder
and operand evidence, and excluding scalar and untyped reads.
F:/scratch/codex-youngman-map-loop/edge_lookup.py went past 23 to
the formatted edge in the exception message in 45.11 s. The glyph
recipe records a scalar projection for component 15 and no resident
producer. No artifact or callout ran.
