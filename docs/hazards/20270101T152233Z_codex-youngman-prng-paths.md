2027-01-01 YoungMan stop 18, PRNG identity and the carry into rotate (MEASURED, codex/youngman-prng-paths from c5e35fd54)

The lexical call to creation.random_tensor retained its size, but the enum
member in kw:kind had no static definition. The common random_source
operator also includes scalar, normal and like variants. Do not use that
operator alone to infer shape or emit a uniform fill. Join the admitted
signature and member definition to the exact size operand. The new
source_random_tensor_request is keyed by ingestion identity. The SSA
reader follows the result's own origin, including across a conditional.

On the prior descriptor path the test stopped at the host scalar check for
Phi 8 in root. The traced call 6, Phi 8 and multiply 9 now all carry
float64[3]. The targeted join and two existing SSA feature tests passed
together in 48.12 s. Seed 0 reproduces a separate numeric error. In
random.py the product s0*5 has all its bits before rolu64 masks. Wrapping
the product first gives first mantissa 8073974017121379 instead of
8073974017121380. The SSA fill keeps the high contribution to the right
shift. Module seeds 0 and 42 match OpenSSL / NumPy integer reference
vectors on two runs each. Fresh invocations receive separate state.
No eager tensor comparison or interpreter lane.

The native unseeded three-element LLVM draw in prng-n1 took 27.160 s to
lower, emit and build, and 62.656 us per prepared call (median of 21
batches of 250). This host resolved libcrypto-3.dll. The seed-only
authored attempt prng-a1 stopped after 49.368 s at the With for
NamedTemporaryFile inside _disk_timing_entropy, although make_csprng
requests OS_URANDOM. No authored execution time exists. Keep the
resource refusal until callsite evidence proves the arm dead or the
resource edges exist. See docs/YOUNGMAN_COMPILE.md and
tools/youngman_prng_attempt.py. Results are under
F:/scratch/codex-youngman-map-loop. No whole-constructor claim.

Integrated on 88988f7f0. The full constructor passed the former Phi
refusal and stopped after 1207.6 s on input 2 in _centroids_to_tensor.
The same name occurs at two sites. The list comprehension binds 1,
the nested loop binds 2. See centroid_method.py in the same scratch
directory for the 23 s repro. Geometry ran in 260.1 s and all five
outputs matched exactly. No constructor or authored seed artifact.
