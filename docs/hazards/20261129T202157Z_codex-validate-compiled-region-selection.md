2026-11-29 COMPILED REGION CLI SELECTION (MEASURED, Windows)

Case 2a46fd54fe02411db4aa2f2d23ee2857. The CLI example named octet-lz, while the live catalogue registers octet-lz-encode. The old CLI returned success for an empty selection. Validating the entire request before build/list prevents mixed requests from starting a partial build.

Measured the public CLI with --list octet-lz-encode (exit 0, version 64746149ebb4, no product), --list octet-lz (exit 2) and the mixed build names octet-lz-encode octet-lz (exit 2). No compile was required.
