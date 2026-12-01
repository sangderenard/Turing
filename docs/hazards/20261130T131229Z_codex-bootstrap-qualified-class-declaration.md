# 2026-11-30 — PRESERVE THE CONSTRUCTED CLASS DECLARATION

Windows service Python 3.11, candidate base 9f3b9809. The whole-bootstrap
replay at bba5406d (E:/SpeakToMe/temp/bsr1130b/compiler-stream.txt) processed
939 lexical functions and then refused release-plan formal transfer:
BoundedFixedPoint.round carried its qualified receiver class while the
constructor in publish_program_abi_graph_identities carried the bare name.
IdentityBook.settle_derivations had a second constructor with the same
bare fact.

The source construction now records the ingested Map IR identity and
derives it from the exact class declaration and the call occurrence. The
receiver reads the identity by its exact owner declaration. Initializer
binding, object alias and guarded method readers follow that declaration
through canonical relabel. Duplicate spellings require an exact static
binding or the caller module's own top-level declaration. Executable
constructor labels retain the lexical binding.

The bounded projected constructor regressed to bare Counter before the
repair. Focused class, constructor, guarded-call and alias checks passed
28/28 in 9.05 s, including two modules declaring Counter and a deliberate
different-class conflict. The wider candidate run saw 38 passes and one
failed static Ops.min check. The same region-value-4 missing dtype
reproduced independently on bba5406d (12.56 s). Whole release planning
and native bootstrap output remain unverified.

Review control 1247 explicitly binds the caller's Counter to a different
module from its same-spelled local declaration. The constructor and
initializer follow the admitted binding, and the receiver agrees with
their class. All three binding controls passed in 1.03 s and the focused
suite passed 29/29 in 7.58 s.
