# Shared AbstractNN transformer and the first compiler-teacher pair

December 28, 2026 CST, Windows Python 3.11, base 7800a9f78 with the
active workspace changes.

The dense encoder and decoder expose the Torch call and checkpoint
layouts. Migrating the three saved Woodland transformer folds into the
shared encoder gave identical outputs for nine figures in both sampling
modes. The original glass checkpoint had no layer normalization, so the
parity adapter used identity normalization modules and retained all
learned projections. The standard layers use normalization.

Standalone attention, encoder, and causal decoder were compiled through
the existing AbstractTensor SSA program and LLVM runtime and compared
with eager outputs. The decoder exposed a bounded LLVM split that had
carried shape vectors as live buffers even though their definitions
were module-local constants. Restating the literal vectors in each
consumer repaired that discrepancy. The focused suite passed 25 checks.

The exact teacher compiled a declared float64 scalar source into a
provenance-linked pair with 168 ProcessGraph tokens and 4,228 SSA tokens.
The graph cell retained the ordered, lossless compiler token IDs.
Twelve eager Adam updates on this pair reduced teacher-forced
cross-entropy from 7.7623 to 6.5527 and reached 6.24 percent token
accuracy. Its checkpoint reloaded exactly. This training result covers
one pair and does not establish successful free-running translation.

Source files and scratch evidence are retained. The memoized backward
rules now recover batched GEMM only when the authored offsets describe
the ordinary batch layout, and recover actual transpose axes. The
generated training graph is admitted through the same control-IR entry
as source-authored functions before native motion lowering. Native Adam
verification is recorded separately from forward LLVM and eager Adam.

## Native training check

The standalone attention training motion reached the existing native Adam
wrapper after source-level repairs to the ProcessGraph bridge. The first and
second LLVM losses were 4.620242739765756 and 4.484050384722979. Both losses
and all updated Q/K/V tensors matched eager Adam to the 1e-10 check. The
stabilizing shift in the SSA softmax is marked as a zero-gradient common
shift at its authored operation. The shared scalar-returning kernel's
input formal also remains distinct from each caller's actual span.

The call-metadata suite had the same 21 failures and 22 passes when the
original metadata-propagation function was restored in an independent
process. The focused transformer, attention, compiler-teacher and bounded
parts suite passed all 25 checks.

The full-layer native training checks are separate from the standalone
attention result. The encoder training motion reached call specialization
and refused to unify a float64 rank-four span with an int64 scalar under one
physical ProgramABI alternative. A reduced decoder retry reached the
contiguous-slice adjoint and refused an unresolved pad tuple at callsite
descriptor propagation. The same named layers pass their forward LLVM
execution tests. No full decoder learning success is inferred from that.

The final full decoder run passed the earlier indexed-adjoint control blocker
and reached the same physical ProgramABI refusal as the encoder. This time
the conflicting arms were a float64 (1, 2, 2, 3) cross-attention span and an
int64 scalar. No full encoder or decoder native Adam library was produced.
The standalone attention Adam library and its per-parameter eager parity
receipt are retained under F:/scratch/abstract-transformer/.
