# A mutated list's initializer gave the loop a false iteration domain

Base `dc3497281`, `codex/youngman-sorted-rows`. The YoungMan constructor
failed on the ABI of ListComp 313. In the failed book from `ctor-2dfa64a7`,
the loop materializer retired both operands of 313 and 323. Source list
117 has an append and a sort, and 103 has an append. Both were born empty.

Reproduce through `tests/test_mutated_iterable_trip_count.py`. For example,
append the digits 1 through n to an empty list, then accumulate those digits
in a second loop. Its hand-computed result at n = 4 is 1234. A second
source retains the zip, key sort and two comprehensions, with an untouched
empty list and a nonempty sorted display as controls.

The static iteration decision now consults `_mutated_sequence_node_ids`
on the canonical iterable. A mutated owner loses both the initializer's
length and its ordered items as iteration facts. Range arithmetic stays
independent. No invented projections or Python evaluation of the source.

On the exact base tree (`f09ebd681`), both tests failed in 100.63 s.
The pair comprehension had trip count zero. LLVM returned zero after
one append, despite zero gated audit findings. On the fixed branch both
passed in 84.38 s. The digit loop gave 0, 1 and 1234 at counts 0, 1
and 4 without external calls. The row test observes planning only.
The constructor and sorted-row follow-up belong in `docs/YOUNGMAN_COMPILE.md`.
