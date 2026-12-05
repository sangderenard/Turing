2026-12-05 Wide-section constant truncation (MEASURED, codex/crossover-return-rows):

The order-4 probe crossover's faithful policy planned a wide section, but
`ssa_python_materializer.materialize_precision_sections` excluded constant
inputs from `Precision.of`. The generated section computed `sqrt(2)` from a
binary64 `2` using scalar `math.sqrt` before its result entered the wide
chain. Four limbs produced the same failures as three limbs, confirming that
more limbs after this boundary could not recover the lost coefficient.

The section now wraps a constant input with `AbstractTensor.tensor` and
promotes it with `Precision.of` before any wide operation. Nonconstant inputs
keep their existing promotion. The regression law `x*(sqrt(2)-rounded_sqrt(2))`
would collapse to zero if the irrational coefficient were rounded first; its
eager output now agrees exactly with a 60-digit SymPy reference at two inputs.

For the unchanged order-4 crossover law, the eager 35-row check after the
change had no result above 1e-12 relative error (worst 1.57413e-14). A
three-limb native DLL compiled in 280.33 s. Its 25-row 20 MHz sweep over
dt=1e-12..1e-8 had no result above 1e-12 (worst 2.75914e-16). Two of the
broader 35 rows at 3.5 Hz and dt=1e-8 still exceeded 1e-12: their lowpass
and state-0 outputs are of order 1e-28, with worst relative error 5.2776e-6
and absolute error of order 5e-34. This repair clears the measured 20 MHz
range, not arbitrary extreme coefficients or all possible operator paths.

The old wide-section source may have looked wide at the output while one
coefficient had already truncated. Inspect the entry of each precision
section, especially constant inputs and operators that turn them into
irrational values, before attributing residual error to insufficient limbs.
