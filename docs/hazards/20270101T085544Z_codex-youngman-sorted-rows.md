# An admitted random tensor loses its result before a conditional join

On d6dca0eea the authored constructor reached the host-scalar obligation
at force_direction 272 in 938.4 s. The previous norm stop is clear.
See ym_entry.20270101T025116.failed.log.xz, _build_triangle_map fork 2.
The branch input 267 is float64[3]. Call 97 has size operand 96 and
no result shape. It feeds 272, used by multiply 273 with count 233.

Run from Turing with TMP and TEMP on F:/scratch/tmp

    py -3.11 -u F:/scratch/codex-youngman-map-loop/random_choice_plain.py

This refused on direction 8 in 36.63 s. The observed run in random-d6.log
shows the source admission of creation.random_tensor as random_source.
The request carries kind PRNG. No descriptor on call 6, Phi 8 or Mul 9.
The full source, entry, ABI and evidence are in docs/YOUNGMAN_COMPILE.md.

The tensor request shares an operator with scalar and like requests.
Resolve its admitted signature and size. Do not type the join as a
host number. The repository fill requires two initialized state words.
It does not establish how an unseeded call receives its fresh seed.
No SSA, native execution, interpreter, fallback or RNG sampling in
either repro.
