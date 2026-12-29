2026-12-29 UTC — Posed Triangle typed geometry and packet admission (measured on Windows)

At local Turing 650a31e30 with a shared working tree, ran
`python -B -m pytest -q tests/test_auto_port_numpy_to_abstract_tensor.py -k cross_and_trailing_contraction_regions_keep_the_batch`.
Both cases passed in 58.41 s. The typed entry accepts float64 shapes (3,) and
(128,3). With the repository tensor SSA reference the stock LLVM backend
compiled the full cross and two einsums with zero shortfalls, including
equation string stores, indexed components and stack. All three outputs
matched NumPy exactly for the integer-valued fixture. The separate Python
materializer still refuses the outer Store. Its test checks inner regions.

Additional measurement with default_rng(233) normal inputs of the same
shapes gave an exact cross. The contractions differed at 39 and 26 of 128
elements respectively, with maximum absolute differences 8.88e-16 and
1.78e-15. No relaxed parity rule was applied.

Rebuilding the deployed posed_row_6.pyabi through nodus_row_build --again
stopped at region value 4, cross with captures 2 and 3 lacking a settled
type after np.load on BytesIO. The row also calls np.save on output.
Both call-out retries refused runtime-sized columns in the Fortran importer.
These byte ports have no typed input contract like the fixture above.
The live Nodus fuser kept a 26-table group after restoring python311.dll
for the builder. That group continues to invoke the installed Python rows.
See F:/scratch/posed-fuse/lowering for installed-6.log, reference-build.log,
verify.log and tensor-gate.log.
