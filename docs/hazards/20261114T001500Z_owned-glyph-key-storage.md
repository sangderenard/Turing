2026-11-14 OWNED GLYPH-KEY CHILD STORAGE ADMISSION

The existing child-storage proof reader now admits the dense owned writable
single-column int64 glyph-key set layout used by lower_glyph_key_add. It retains
the existing LOCAL_NEW lifetime, exact owner, immutable member-role ledger,
descriptor causes, mint history and native physical-layout checks. Keyed
dictionaries, composite keys, shaped rows, nonwritable sets, child keys/live
flags and borrowed storage remain outside this admission.

This proves child storage only. It does not enable source set dispatch,
deduplication by scalar handles, public string return ownership, or an external
list[str] ABI. Current main contains lower_glyph_key_add but no source caller;
the source dispatch must still be recovered or integrated separately. No actual
GraphSolver native product is claimed.

Verification: service Python, tests/test_sequence_child_storage_lifetime.py,
3 passed in 11.48 seconds. This includes the two incumbent proof regressions
and a source-born storage reader check that keyed admission retains the same
proof set and refuses a missing member role and unsupported layouts. It is not
a source SetComp execution test. Syntax parsing and git diff --check passed.
No native compilation, GPU jobs, restart or deployment was performed.
