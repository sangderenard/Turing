2027-01-01 Relative byte slice width (MEASURED, Windows py -3.11)

The authored w32 slice uses 4*i at both endpoints. Joining the independent
lower and upper ranges loses that relationship. Read the exact canonical
argument and pure expression proof, and keep a decoder guard distinct from
a proof of storage extent. An int64 copied list on 58036675d refused the
uint64 append produced by the unbounded decode. The word interval regression
and three byte conversion tests then passed in 162.38 s. The native word test
checks full, high-bit, clipped and empty input slices against exact sums,
zero concordance findings and no Python callouts. See word-join-base.log and
word-width-1.log in F:/scratch/codex-youngman-map-loop. The integrated seed
and full draw remain separate checks.
