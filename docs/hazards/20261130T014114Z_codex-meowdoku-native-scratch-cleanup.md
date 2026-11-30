2026-11-30 MEOWDOKU CHESS EVALUATOR SCRATCH LIFETIME (MEASURED, WINDOWS)

Base `a1e4a9da5a2391978074c5d09a80e1cc92f97de4`. The owner requested disposal of finished compile products. The filesystem audit removed 63 stale per-process PDBs (467,324,928 bytes), after their owners had exited.

The normal Meowdoku runtime now uses an OS lease for each private native build. Its PDB and import library are discarded after a successful link. The emitted LLVM source, the export definition and the runtime image stay available to the resident evaluator. On a normal exit, cleanup attempts to delete scratch. If Windows still maps the DLL, the next build in the same root retries once the owner releases its lease. It also reclaims leased scratch left behind when a process ends abruptly. Legacy per-PID directories have no lease ownership witness and remain outside this automatic sweep. The compiler's residency, concordance and publication routes are unaffected.

With scratch files on E:, `python -m pytest -q tests/test_meowdoku_native_forward_cleanup.py tests/test_build_product_retention.py -p no:cacheprovider` passed all 8 tests. They cover successful and failed link handling with fake compiler outputs, cross-process lease exclusion, abrupt exit, Windows sharing locks and unrelated-file preservation. A separate compiler-free check copied Windows' existing version.dll into a leased directory. The real resident loader kept it mapped through atexit. The next build reclaimed the directory after the DLL's process had exited. No native compilation or live deployment was run.

Ticket `0620a27ec63a4251b0091cb6ed356d0a`, research/development case `932b1bffbd46497085965c44d1adce27`.
