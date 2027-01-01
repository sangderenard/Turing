2027-01-01 Slice writer cycles and indexed storage identity (MEASURED, Turing)

The authored seed run prng-a5 stopped on a+b in ChaCha20._qr after
482.146 s of lowering. A smaller cause is visible without entropy or
bitwise operations. From F:/scratch/codex-youngman-map-loop, copy-a4-1
returned 14 on LLVM. Putting the indexed call in a loop that writes
the result to the same slice caused copy-a4-loop to refuse the Add.
In copy-a4-evidence the two exact indexed arguments were 10 and 12,
the slice was 5 and the original list was 3. The call was 13, store 14.

On a82675862 tests/test_slice_writer_call.py initially refused the Add
in 125.33 s. The first typing repair emitted LLVM but returned 11 for
n=3 instead of 17. The loop wrote to the slice, then the exit read
the original because the alias walk treated an Indexed slice like an
indexed nested row. A slice owns its storage. Use its producer_kind
in both the existing alias walk and row type rule.

The final LLVM test returns both the updated element and the original.
The latter stayed 11 and the former gave 17, -3 and 36028797018963979
on 3, -7 and 2**54. No callouts. This test and the existing mixed
int/float cycle refusal passed in 141.50 s on a busy machine. The
candidate type comes from the slice base and remains hypothetical
until all writers validate. Callee trial types are scoped to the
actual binding and kept out of the callee's persistent graph.

prng-a6 again refused the Add after 2325.445 s of lowering. The
single-result proof does not cover a tuple of computed results, or
a second store whose immediate base is another version of the list.
