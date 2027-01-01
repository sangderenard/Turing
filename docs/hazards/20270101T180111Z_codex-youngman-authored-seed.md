2027-01-01 Receiver demand inside a selected match arm (MEASURED, Turing)

Source pursuit deliberately leaves the match AST intact until the
worklist closes. On 81e67e542, the call visitor skipped the unselected
default but the bound receiver's single-assignment check counted it.
make_csprng reuses ch in its default and its CHACHA20 case. This
prevented activation of keystream. See prng-a4 and traceA-1.log in
F:/scratch/codex-youngman-map-loop.

Use the same SOURCE_ENUM_MATCH_ARM cells to select the statements
examined for receiver assignment and escape. A later widening still
has the whole AST. tests/test_bound_callable_state.py::test_selected_arm_alone_supplies_receiver
failed in 48.62 s on the base with the stored callback refusal, then
passed in 53.62 s. LLVM returned 18 and 4 for 4 and -3 without a
Python callout or an audit finding.
