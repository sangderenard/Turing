2027-01-01 Enum match and unreachable resource demand (MEASURED, codex/youngman-authored-seed)

The 48c85ed8e seed producer pursued 39 functions and refused
_disk_timing_entropy's temporary file at 49.368 s. Class-only lookup
bindings cannot distinguish two members of the same enum, or a missing
binding from an earlier successful lookup. Match direct member identities
at every calling occurrence before lexical demand. When any caller
disagrees, reopen all arms. Leave the resource requirement intact.

Tests in tests/test_enum_match_pursuit.py went from 1 failed, 1 passed
to 2 passed (50.83 s). The OS arm compiled to LLVM and returned 18 from
11, while the two-caller case still refused the needed resource.
F:/scratch/codex-youngman-map-loop/prng-a2 reduced pursuit to 17 functions.
The authored producer now refuses a stored callable at 24.317 s. A
bound method ch.keystream is passed to CSPRNG, and random_bytes_fn
is classified as a host callback. Do not whitelist it.
