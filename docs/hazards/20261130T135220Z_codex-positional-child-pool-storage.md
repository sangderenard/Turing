# 2026-11-30 — RESERVE AND COPY POSITIONAL CHILD POOLS

Windows Python 3.11.7, base 24e680df. The authored encoder's local
comprehension had two returned rank-one tensor members per row. The reduced
source at 617b09bc had two unknown scalar column dtypes and no child pool.
The existing single-pool reserve could grow one child stride, and the
single-pool append could publish only one child length.

The sequence descriptor can now name one disjoint child pool per exact
physical ordinal. Each pooled stride grows independently under the same
enclosing owner. The reserve copies live rows and metadata before publishing
replacement pointers. The physical append checks all source counts, copies
both spans, writes each shape and rank, then publishes the shared row count.
The declaration and frame mapper refuse missing or overlapping identities.
Ordinary scalar append refuses a positional child-pool descriptor.

Focused checks passed 16/16 in 10.79 seconds
(test_positional_child_span_copy.py, test_dynamic_child_span_copy.py,
test_dynamic_glyph_key_add.py). C and LLVM ran empty, unequal-length,
repeated, and growing rows. Both retained the exact ordinal-specific data,
length, shape and rank after reuse of the source buffers. An invalid second
source count left the table cells intact. Release reset the shared owner.

Review 1257 found that an empty pool layout and empty source layout matched
by equality. At 1c51a8d6 the lowered append reported complete, but both
copy bodies contained only Add and Br while the publish block still stored
shapes, lengths and the outer row count. The positional descriptor and append
now require an explicit fixed-width payload element layout before generating
any helper. Empty, unknown and pointer-typed layout controls refuse.

This is the physical sequence writer. Source freshness, read-only and
nonescape admission, linked-call extent binding, and the encoder's authored
zip selection still require separate evidence and changes. No encoder
replay was run for this slice.

Ticket 0c7438b607914785b38a017cb1bde8dc. Development case
7458638f097647dfa6c4fd6da43d0f86.
