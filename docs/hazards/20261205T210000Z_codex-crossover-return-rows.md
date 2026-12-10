2026-12-05 Crossover repeated return row and native precision (MEASURED, codex/crossover-return-rows):

The unchanged `engine_toy.probe_insert.crossover_equations(2)` has four
named outputs, but lowpass and `crossover_state_0_next` are the same SymPy
expression and the same SSA value. Its generated source returns
`(t23, t25, t23, t27)`. The reducer posted four ordered `SEMANTIC_OUTPUT`
rows. Structural recovery folded them into a name dictionary and used the
graph's distinct `function_outputs`, leaving three positions; it refused
the third row as `('t23', 28)` versus `('t27', 30)`. Recovery now reads the
ordered reducer rows with repeats and retains the duplicate physical Ret
slot. The row comparison refusal remains. The existing test for that
refusal now patches `PackedCellPage.latest`, the actual page class, and
uses a fresh source constant so a cache hit cannot skip the writer.

The public LLVM buffer ABI still owns one buffer per distinct SSA value.
`LLVMPiece` maps the two named outputs to that one buffer. The Nodus law
row builder now lists distinct physical outputs in its manifest and maps
state feedback to the shared lowpass feed. The CPU law layout already
requires unique feeds; no Nodus runtime behavior was changed. The builder
passes an optional `PrecisionPolicy` through to `pieces_from_equations`;
the CLI reads its representative samples from JSON.

Order 2, batch 1: the narrow DLL compiled in 16.22 s. Against the same
SymPy law evaluated at 60 digits, 7 of 35 sampled rows exceeded 1e-12
relative error; the worst was 0.005515 at `dt=1e-8`, 3.5 Hz, lowpass
2.4313884239290928e-14 versus 2.4180527237618256e-14. With the
faithful policy on those 35 rows, the DLL compiled in 27.0 s and the
largest relative error was 1.19267e-15; no row exceeded 1e-12.

Order 4, batch 1: the narrow DLL compiled in 20.19 s. At 3.5 Hz,
`dt=1e-8`, zero state, unit input, lowpass was -2.220446049250313e-16
versus the 60-digit value 9.744966603245689e-29. With the faithful
policy on the same 35 rows, the DLL compiled in 249.84 s. Its worst
relative error remained 0.01696 on a highpass near zero at that time
step; 10 rows exceeded 1e-12. On a separate 25-row 20 MHz sweep, one
row exceeded 1e-12: `state_3_next` at `dt=1e-12`, unit input and zero
state, 2.75017e-12 relative. The order-4 board is therefore compiled
but not numerically cleared for the full sampled range. Do not treat
this as a precision success or wire it as the 20 MHz production board
until its precision/conditioning is resolved on the intended range.

The builder produced an order-2 AC-coupling manifest with five input feeds,
three distinct output feeds, and feedback `5 -> 2` (lowpass to state 0)
and `7 -> 3` (next derivative to state 1). Its policy used the same 35
samples; `dt=1e-8` was supplied as a fixture value, not a selected
production sample interval. A 16-sample 60-digit sequential reference
stream is prepared for the Nodus canvas test. The first attempt to build
that test in the existing Nodus tree failed at the linker because
`nodus/build/Release/nodus_tensor_core.dll` was in use; a separate build
tree is being tried. This is not yet a canvas execution receipt.

Focused tests: `tests/test_function_output_rows_are_authority.py` and
`tests/test_build_law_nodus_row.py` give 7 passed. The native receipts
above used the supported `LLVMPiece` call/unique-buffer ABI. Calling
the DLL with one buffer per *named* output gives a false positional
failure because the public LLVM ABI deduplicates repeated SSA values.
