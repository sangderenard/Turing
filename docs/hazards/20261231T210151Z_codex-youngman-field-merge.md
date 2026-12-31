2026-12-31 YoungMan stop 10, Windows Python 3.11, base 07b988bc

Constructor retry on f26b076a. define_offsets had the correct geometry
but lacked the precision read at value 199. The wrapper received the
correct field class. Its proof omitted the class declaration needed by
SOURCE_CALL_OBJECT_ALIAS at call 6 of _configure_geometry. The reducer
now cites the unique declaration for the same Map IR identity when
posting that field class. No declaration is inferred from a dotted name.

py -3.11 -m pytest -q tests/test_held_receiver_class_proof.py
Before the repair the receiver binding was present and its alias absent
(24.04 s). Afterward the alias cites the held class declaration and the
existing transfer proves float32 at the nested read (23.93 s). This is
a source proof. It did not emit or run an artifact.
py -3.11 tools/audit_identity_concordance.py mapping before and after
reported 28 rows in 2 functions, zero findings and zero unsourced facts.

The dual-IR evaluate attempt and a small optional-state parser reproduce
merged_object_write on Python 3.11. See docs/YOUNGMAN_COMPILE.md.
