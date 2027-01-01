2027-01-01 Capturing a source method in a dataclass (MEASURED, Turing)

On c4d096632, tests/test_bound_callable_state.py stopped on the
non-whitelisted _Reader.read_fn host callback. A function annotation
does not prove host ownership. A bound method passed to the record
requires the exact receiver as well as its source definition.

Changing the annotated type in the declaration caused a real
CLASS_FIELD_DECLARATION disagreement. Keep the authored annotation.
Use the concorded capture to determine the field's physical record
and use the existing complete constructor and projection surveys.
An exact method may be held separately before the owner is admitted.

In F:/scratch/codex-youngman-map-loop/bound-4.log, one test passed in
23.05 s. LLVM returned 18 and 4 for starting values 4 and -3, with no
external slots. The earlier integrated prng-a3 run reached all 42
structural shells, then refused b"key" as a host scalar. That run did
not exercise an emitted seed, and elapsed lowering is not draw time.
