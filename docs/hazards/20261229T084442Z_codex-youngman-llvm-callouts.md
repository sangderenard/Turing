# Precision proofs on a complete authored YoungMan entry

The live complete-entry path now reads the same forwarded source formals
that the intact divider replay was already allowed to read. Source slices
and scoped workers retain their existing proof limits. The receiver-field
transfer pass and the call-site specialization pass share the same exact
omitted-argument proof. Internal reachability alone never specializes a
formal of an externally callable pursuit root.

The constructor regression exercises an explicit scalar argument, explicit
`float32`, an omitted argument with an authored `float64` default, and an
explicit runtime argument. Only the omission acquired the default. The
complete catalogue and the scoped snapshot were both checked. Eight
selected field and placement tests passed.

The unchanged YoungMan sources were submitted with an ordinary entry call
for each precision. In each frozen source catalogue, the actual precision
was proved at all five `CompositeGeometry.define_offsets` reads and the
`CompositeGeometry.configure_geometry` read. The proof reports are
`float32-precision-proof.json` and `float64-precision-proof.json` under
`F:/scratch/codex-eigen-base-math/youngman-precision/`.

The Python reference run exercised both precisions through the actual
constructor. Each retained byte parity between cold and warm output and
reported 11 Python cache reads in each case, with 11 writes cold and zero
warm. Its five geometry outputs are recorded in `python-f32-f64.json`.

The compiler's previously issued outside-loop boundary was replayed
against each fresh source catalogue. All five layouts agreed with the
reference in both cases: offsets `(4, 3)`, scalar vertex count, I64 edge
pairs `(6, 2)`, edge lengths `(6,)`, and tile size `(3,)`. The four
floating members were F32 or F64 according to the actual entry call.
See `float32-divider-abi.json` and `float64-divider-abi.json`.

The public compiler also attempted the authored F32 `CompositeGeometry`
constructor and configuration call directly. It passed the precision
boundary and stopped in native frame linking, before LLVM emission.
The exception frame identifies `CompositeGeometry.network_geometry` as
the owner of the refused slot. Its descriptor still had two unresolved
column dtypes. See `native-geometry-f32-refusal.json`.

The complete constructor attempts used the previous geometry test's
loop unroll limit of 11 and the repository's authored `norm` source
reference. Both reached repository SSA and returned a structured
subdivision requirement at the cache loader's `map_name` input in
`_load_geometry_maps`. No dtype for the cache key was settled in that
numeric region. See `actual-f64-full.log` and `actual-f32-full.log`.
The duplicate F32 run under the stock loop contract was stopped after
retaining its source graph and plan.

The post-compile Python replay recorded zero native calls in all four
cold and warm cases. See `python-runtime-routes.json`.
