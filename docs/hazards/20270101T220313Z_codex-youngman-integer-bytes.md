2027-01-01 Integer byte conversions and resident ownership (MEASURED, Windows py -3.11)

Branch codex/youngman-integer-bytes after c29112053. Run the three
tests in tests/test_integer_octets.py with the public source entry.
At baseline the return slot for the conversion had no corresponding
entry Ret (bytes-red-c2911205.log and bytes-orders-red-3de23a08.log).
The latter ran from the identical compiler tree before the topic merge.

Do not infer the method from its spelling or reconstruct the result from
a temporary scalar. The extraction decision and exact call operands prove
an integer read or a fresh sequence write. A fixed extent does not prove
ownership. A specialized result class requires both the original class
and its matching specialization. Validate these in the concordance.

All three tests passed in 118.09 s, LLVM emitted and ran, zero audit
findings and no external slots. The inputs exercise partial, empty and
wide reads, sign extension and little-endian writes. The integer reader
is bounded by the existing native word. Width, endianness and signedness
options are static. No general arbitrary-precision claim. This does not
verify OS entropy, hashlib, the seed producer or a complete random draw.
