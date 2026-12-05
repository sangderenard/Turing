2026-12-05 Tip clamp view rank at early frame binding (MEASURED):

The unchanged `engine_toy.probe_insert.TIP_CLAMP` law refused during Turing
structural concordance at `_back_substitute` control value 78:
`physical concordance disagreement .../rank: 1 versus 2`. The book's
`SSA_VALUE` revision 0 was float64 span, shape (1,1), rank 2, derived from
the same canonical value and `VALUE_TYPE_ABI` rank 2. Revision 1 kept the
shape but changed rank to 1, citing itself and value 74 at `FRAME_BINDING`.
Value 74 is the rank-1 `hot_i` vector. Region 10 consumes 74 and produces
the unsqueezed view 78; region 12 consumes that view. The native call fed
storage 74 into formal 78 of planned region 12.

The early ProgramABI ownership pass copied the actual's physical rank onto
the formal despite its `ssa_storage_view` declaration. The later frame-link
pass already recognizes this case: storage and element type come from the
owner, while the view keeps its own axes. The early pass now applies that
same rule when the view's `storage_value_id` equals the actual id, then
mirrors the posted formal's fields into accounting. It does not change
ordinary call arguments. The unchanged tip law passes structural lowering
after this repair, and its native DLL/law-row build completed successfully.

The first Nodus canvas run carried four packets of four samples through the
tip row and returned all four. Its generic *self-relative* output comparison
failed: a 60-digit reference gives residuals of order 1e-70 A after two
Newton steps, while the native residual is of order 1e-20 A, so relative
error of that near-zero diagnostic is 1 despite a small absolute KCL error.
At zero signal the reference voltage is about -5.79e-67 V and native zero;
the maximum absolute voltage difference in the stream was 5.55e-17 V.
This canvas receipt proves packet transport, not numerical clearance of the
tip output. The signal voltage/current and KCL residual need a comparison
scaled to the physical input/current law, or a precision repair if that
comparison exposes a real error; do not silently relax the generic check.

The native DLL's public buffer ABI was then called on the same 16 samples.
Against the 60-digit SymPy solution, nonzero clamp voltage was at most
1.112e-16 relative, nonzero clamp current at most 7.716e-14 relative, and
the largest absolute residual was 3.854e-20 A. Normalizing that residual
by max(|probe voltage|/series resistance, diode saturation current) gives
at most 7.708e-17. These are separate measured quantities; no output was
replaced and the generic canvas comparison still correctly reports its
self-relative failure on nearly zero diagnostics.
