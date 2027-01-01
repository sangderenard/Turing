2027-01-01 UTC  PRESERVE EARLIER RETURN SITES WHEN FOLDING A LATER GUARD

The public-entry cases in tests/test_live_terminal_returns.py both failed
on cced97553 (tree identical to 7dbb9e51e) in 116.95 s. Native LLVM
returned 13 for x=4 despite the earlier positive branch returning x*x.
The real full norm of a float64[3] span stopped before emission with
physical-call-formal-unproven in append_decimal_integer_glyphs.

The fold writer saw only the lexical tail rejected, then retired every
site except the guard's own. In norm, control 36 rejected 61 and 64 but
also retired 17, retaining the axis-specific 41. Control 69 could not
see the earlier selection of the nested return after exception ingestion.

Now only the rejected sites revise in RETURN_SITE_SLOT. The outer arm
reads the nested SOURCE_CONTROL_SPECIALIZATION decision. The observer
saw 41 retire with 69 and 12 as causes, leaving 17. The two tests passed
in 64.30 s, each with zero audit findings and a native LLVM run. The
dynamic branch gave 16 and 5 for 4 and -4. The full norm gave 5 for
[3, 4, 0]. No Python callouts. The constructor needs a separate rerun
to check the caller's still-unresolved tensor contracts.
