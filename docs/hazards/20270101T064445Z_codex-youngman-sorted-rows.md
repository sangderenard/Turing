# Preserve exact column proofs through descriptor re-query

Two formerly passing YoungMan controls failed on the tree of dc3497281
and after the loop repair 874d40809. The observer fires before loop
selection. See tests/test_loop_composer.py, the authored zip pair layout
case [pair], and tests/test_youngman_comprehension_pair_selectors.py,
the [comp-then-zip] case.

The first lost the layout. Shape history in
authored_zip_pair_pair.20270101T004023.failed.log.xz records the casts
23 and 24 changing from int64 to invalidated after tensor targets 5 and
6 acquired their exact width. The survey of all pair appends requires
both proofs. Re-query the exact affected readers on the same dependency
index after publishing all columns. The enumerated tensor test checks
the cast states before a query can repair them.

The second lost its width. In youngman_comp_pairs.20270101T004108.failed.log.xz,
the two targets 4 and 5 each read int, then int64 from the projected
member, then int from the generic loop input. Reordering the fallback
failed. The trace showed that each input already had an int tensor cached
locally and skipped that rule. The current shape cell's derivation now
identifies projected iterable widths before the cache can replace them.

The extended test_enumerated_tensor_row.py also failed on the base,
with no state for cast 10 in 36.78 s. The two earlier controls and that
extended case passed in 110.94 s together. These tests observe the book
at publication. They stop before emission and never execute the algorithm.
