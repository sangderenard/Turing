2027-01-01 Tensor bitwise operator class evidence (MEASURED, Windows Python 3.11 on 17873bfa8)

Constructor attempt fc63cc235, ym_entry.20261231T202537.failed.log.xz.
_build_triangle_map call 168 binds active_vertex_mask 165 to nonzero
self 3. Tensor operands 42 and 162 have type proofs but their shift at
163 lacks one. AND 164 and comparison 165 lose it in turn.

The installed AbstractTensor bitwise methods were absent from the
compiler's _TENSOR_BINARY_DUNDERS table. Map the five binary AST operators
to those methods. The existing resolver verifies operand classes and
requires the actual direct or reflected static symbol definition before
publishing a tensor class. Do not infer an extent from the mask's rank or
a tensor class from its bool dtype.

    py -3.11 -m pytest -q -p no:cacheprovider --tb=short --disable-warnings tests/test_tensor_bitwise_source_class.py

Before the declaration change the mask-chain test first reported
missing_source_value_class on RShift. The separate scalar and unsupported
reflected shift check passed. Both passed after the change (30.35 s).
This checks source class cells and their proof edges in the compilation-unit
plan only. It does not prove the type of the iterated shape element at
Mul 9 in nonzero, or that the constructor emits and runs an artifact.
