2026-12-30 BATCHED MATMUL AND TRANSPOSE INVERT IN THE COMPILED GRAPH REVERSE (MEASURED, Linux cloud container, on 622150b45)

## What was built

Self-attention compiled forward and had no compiled reverse. The maths was already in `BACKWARD_RULES`; it was not reached.

- `process_graph_autograd`: `batched_matmul_indexed_double` ingests as `matmul`, whose rule already unbroadcasts batch axes.
- `backward_registry`: a `transpose` rule, `permute`'s with the inverse order already worked out. The graph inverse binds that order
  as a literal from the node's `dims`. `permute`'s own body works it out in a loop the reverse compile gives no dtype
  (`region value 3 (input 'pv' ...) has no settled dtype`). `permute` is unchanged and is still what the tape records.
- `glsl_deployment_strategy`: a `permute` call gets its operand's dtype and its axes in the stated order.
- The adjoint's shape pass swapped the last two axes for EVERY transpose. With `transpose(0, 1)` of a rank-3 value it now uses the order.

## Measured

- Native VJP against differences: batch x batch, batch x matrix, matrix x batch, 1 x batch; `transpose(0,1)` at rank 2 and 3,
  `transpose(1,2)`, `permute(2,0,1)`. Three are `test_batched_matmul_and_permute_invert_natively` (38 to 44 s each, 3 passed).
- One attention block with residual, MSE and Adam through engine_toy's `learning_chips`: built in 199 s, 400 steps in 0.1 s,
  loss 0.617 to 0.002.

## Not green, and failing on 622150b45 without this change

- `test_process_graph_autograd.py`: 14 failed, 11 passed on the clean checkout, mostly
  `ingestion_value: no source cell for adjoint node 0 -- the forward graph has no identity scope`.
- `test_graph_reverse_splice.py`, `test_standard_object_product.py`, `test_llvm_training_runtime.py`: 9 failed, 6 passed, with and
  without the change.
- `test_backward_reverse_coverage.py::test_a_broad_program_leaves_no_unexplained_hole_on_the_tape`.

## Still refused by the compiled reverse (met here, not investigated)

- `x.sum(dim=k)`: `input 'G' in function 'expand_to'` has no settled dtype.
- `a * b` where `b` broadcasts, `(3,4,5) * (3,4,1)`: `KeyError 16`.
- `matmul` that broadcasts a matrix over a batch, or `x * scalar`, inside a larger program: `shape_transformation_concordance`,
  "REVISE without a changed source", at `unbroadcast`'s sum. Each inverts alone.
- The attention block avoids all three by writing its row sums as products with ones that have a batch axis of their own.
