2026-12-31 YoungMan stop 9, Windows Python 3.11, main 5c814ce43

Both native entries refused the clone in configure_geometry. A proved
geometry formal was selected by a conditional field write. The alias
rule from 4fbc455ab retained the formal but removed the MERGED identity
the receiver read observed. The read correctly rejected the formal as
evidence for the absent Phi. Keep a selected scalar literal on the field
Phi after matching its identity to its REDUCER_FIELD_STATE cell. Cite
that cell in the existing PROVEN_LITERAL derivation.

The authored slice and command are in docs/YOUNGMAN_COMPILE.md. Its
refusal moved past the clone. The direct variant with network = None next
refuses the untyped network slot in the constructor. No artifact there.

py -3.11 -m pytest -q tests/test_specialized_field_merge.py
On c5e557e5 (identical compiler to 5c814ce43), the two field proofs are
missing, 31.39 s. With this repair they share one merged state and LLVM
returns 7, 31.65 s. The input and written values deliberately differ.
py -3.11 tools/audit_identity_concordance.py mapping before and after
shows 28 rows over 2 functions, zero findings and zero unsourced facts.
