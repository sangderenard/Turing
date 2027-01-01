2027-01-01 UTC  YoungMan constructor, identity of a whole appended row

On c36ef3e5, test_appended_tuple_iteration.py failed on the first whole
zip target in 19.08 s. The constructor's failed identity log at
ym_entry.20261231T151846.failed.log.xz already has list 103, tuple 286,
the two int classes and mutation 287. Input 2 of the zip has no class.
Fixed-column reads alone cannot describe a whole row passed to another list.

Use the original aggregate layouts and the complete mutation inventory,
including the sort contract. The operand ledger must confirm the uses.
A disconnected GetAttr left by intrinsic lowering is not a live method
escape. Keep the identity of every selected row separate from that of its
producer. Neither the index nor the tensor conversion's requested dtype
supplies a member class. For an enumerated formal check every incoming
actual and follow its call binding.

The public-entry regression passed in 20.29 s through the compilation-unit
plan. It includes mixed alias writes and extend as refusals. No artifact or
Python callout ran. The separate question for the constructor retry is
whether those tuple classes have a physical row descriptor.
