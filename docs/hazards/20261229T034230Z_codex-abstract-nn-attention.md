# Trainable eager attention with PyTorch tensor layouts

December 28, 2026 CST. Windows, Python 3.11, base 7800a9f78 plus
the existing shared checkout changes. AbstractTensor softmax and
log_softmax performed backend forward operations without attaching the
registered backward rules. The two public methods now record the axis
on the tape through the usual operator path.

AbstractNN exposes MultiheadAttention and functional
scaled_dot_product_attention. The dense NumPy implementation uses
AbstractTensor projections, reductions, masks, dropout, and matmul.
Parameter state follows PyTorch's dense tensor names and orientations,
including packed Q/K/V rows when the three embedding widths match.
The functional interface uses true to allow a position. The module
uses true to block a position.

The focused suites passed 63 checks. The attention tests cover axis
gradients, finite-difference Q/K/V gradients, fully masked functional
rows, packed and separate parameter shapes, mask polarity, sequence
layouts, dropout, GQA, and a pure-Python causal forward case.
Two existing checks failed with the original softmax methods restored
in an independent process as well. The broad backward audit reports
sext and the graph translation teacher invokes source lowering without
an extraction contract. Both were excluded from the 63-passing run.

The nine-figure saved transformer matched the earlier inline
attention output exactly when the same weights were loaded through
the functional API. A glass hare window also matched exactly after
packing its saved Q/K/V and output projections into the module's
named state. A separate 360-update retrain using the functional API
reduced central linear RGB error by 38.0 percent on uniform inputs
and 39.8 percent on adaptive inputs. All of these are eager-runtime
checks. Native lowering and device kernel parity are unmeasured here.
