# NumPy screening and binary64 octets on a39016c6a

Initial screening recognizes an unconditional NumPy or Torch module
import under an alternate name. Existing tensor constructor/operator
normalization applies to uses of that alias. The screen skips aliases
rebound in the submitted source. Qualified NumPy ndarray annotations
declare the same AbstractTensor parameter storage as torch.Tensor.
The annotation itself supplies neither dtype nor logical extents.

The existing Python identity table now maps the signed int64/float64
bit interpretation pair to the same BitCast used for 32-bit primitives.
The native LLVM test compares all 64 bits in both directions on seven
patterns, including negative zero, infinity, a subnormal and NaN
payloads.

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_abstract_tensor_operator_catalog.py tests/test_native_bit_reinterpretation.py

Eight passed and one inherited test failed. The failure is
test_public_abstract_tensor_api_is_explicitly_classified. It reproduced
with a39016c6a compiler modules loaded from Git using the saved
head_plugin.py. The targeted run excluding that test is recorded below.

## O7 bytes-backed NumPy frombuffer

    python -B -u tools/python_rows/repros.py frombuffer_f64

On a39016c6a this stops in about 15 s at hierarchical_plan.py:935.
Region 1 has reshape output 7 with no settled dtype. The region's
captured value 4 is the result of the preceding frombuffer call.

The proposed composition through vector indexing lowered to SSA, but
LLVM rejected dynamic arange, Indexed, and a span cast without extents.
A scalar signed-word control matched five byte patterns bit for bit
through native LLVM. The high octet must be sign-extended before its
shift by 56, since interpreting an already-assembled unsigned Python
integer can exceed the signed native width.

A dynamic zeros-and-fill tensor reached LLVM emission, which refused
the public result because its extents had no public source. The internal
reshape trial emitted without shortfalls, but its native execution
terminated with Windows access violation 0xC0000005. The alternate
private owned-tensor control based on AbstractTensor.arange reached
publish_computed_region_result_metadata in tensor_ssa_lowering.py:2740
and refused: void region call has no exact live tensor metadata binding.
The uint8 octet cast control refused because the LLVM span cast had no
public extent origin. These controls are scratch programs. None changed
a submitted row or qualified np.frombuffer for native use.

The next lowering needs a rank-one tensor result whose dtype, logical
count and storage all come from an exact bytes input and element format.
Count and offset validation must precede any element loads, and the
read-only buffer semantics need to survive projection.

An end-to-end LLVM control imported NumPy as arrays, constructed a
tensor via arrays.asarray, and matched Python on both input vectors.
Its typed input was recorded as an AbstractTensor float64 span.

    python -B -u F:/scratch/compiler-row-gaps-numpy-alias-native.py

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_abstract_tensor_operator_catalog.py tests/test_native_bit_reinterpretation.py -k 'not public_abstract_tensor_api_is_explicitly_classified'

The targeted run gave 8 passes and 1 deselection in 19.92 s. The
screening changes preserve the originally authored NumPy version of the
frombuffer probe and its dtype refusal.

The post-change observer still sees node 4 retain extraction identity
numpy.frombuffer and action use_native, with no tensor candidate or
result dtype. Node 7 recognizes reshape, but consumes node 4 as its
operand. This places the missing declaration at the producer,
before hierarchical_plan reports the unset result dtype.

    python -B -u F:/scratch/compiler-row-gaps-frombuffer-observe.py
