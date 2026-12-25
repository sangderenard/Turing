2026-12-25 NODUS PYTHON ROWS, SECOND ENTRY (Windows, branch python-rows-compiled; compiler source at 618cfe89a).

Corrects 20261224T164229Z: it says the forwarding test fails. At 618cfe89a, on this PC, `python -m pytest <file> -q -p
no:cacheprovider`: tests/test_python_row_scalar_ports.py 6 passed (598 s, overlapped by another session's tests);
tests/test_ssa_numeric_joins.py 6 passed (187 s); tests/test_forwarded_local_bytes.py 16 passed (284 s);
tests/test_class_construction_refusals.py 7 passed (79 s). 0 failures in those four files.

Still failing: tests/test_dynamic_byte_tensor_view.py::test_public_octets_same_dtype_uses_proved_dynamic_sequence_view. It
asserts `value_aliases[8]`; the aliases are now {4: 0, 5: 0}. It then assigns into `page.cells`, which on a packed page is
a read-only view (packed_edges.py:451, TypeError).

All 15 Nodus Python rows have now been submitted: 4 compile, 8 stop with an exact message, 3 did not finish in two minutes.
See tools/python_rows/ROWS.md, and REPROS.md for 44 small programs (15 lower, 29 stop).
The energy_strategy and printer_wifi_frame linux-arm64 libraries were run on Oracle by the main session, which reports 0
failures.

Not run: tools/audit_identity_concordance.py, the corpus, fuzz, any gate table.
