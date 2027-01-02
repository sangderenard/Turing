2027-01-01 Linked record bytes and root runtime extents (MEASURED, Windows py -3.11)

The linked word fixture reads a constructor's bytes field in a nested
helper with an unannotated formal and two constant indices. On the base it
failed whole-object SSA with an unknown octet column and an eight-byte
guard. The semantic class must travel with the actual to the formal.

The first repair reached linked frame publication. The frame maps the
formal data to the caller's exact column, but the auxiliary length and
capacity were still leased placeholders. Use the existing sequence-member
binder when the exact descriptor settles in the late argument pass. LLVM
must allocate root frame slots before publishing a public span's exact
runtime extent into them. These are the existing public input ports.

The reduced record-word run passed in 37.17 s. It checked literal offsets,
clipping and two sums against hand calculation with zero concordance
findings and no Python callouts. See linked-word-base.log,
linked-frame-obs2.log, linked-word-frame1.log and linked-word-frame2.log
in F:/scratch/codex-youngman-map-loop. The integrated seed requires a retry.
