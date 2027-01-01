2027-01-01 A literal prefix is an operand of the bytes Add (MEASURED, Turing)

On 439acd6a0 the public-entry return of a three-byte literal plus a
bytes argument fails in 25.12 s. The compiler refused the literal as
a host scalar with missing_source_value_class. This is the same stop
as make_csprng value 11 after 338.413 s in prng-a3.

The class of a byte literal derives from SOURCE_LITERAL_VALUE.
node_identity_cell can name a materialized operand fork. Follow
its READ_SCOPE_FORK edge back to the precise INGESTION_VALUE under
the declared source scope. Otherwise the concat has no class. A
class proof without a scheduled Add still emitted a complete LLVM
leaf that returned an unwritten pointer (0). Check actual octets
through public_owned_sequence_returns and check the length.

The classifier now retains a bytes addition with its concorded result
class. A captured literal gets its exact extent in the resident integer
column layout. tests/test_literal_bytes_prefix.py passed in 54.97 s
including LLVM emission, build and execution in the shared workspace.
The bytes [107, 0, 255, 31, 65] and length 5 were recovered exactly.
The input is a dynamic byte span, so the concatenation cannot fold away.

A process check during an intermediate failed test excluded herd/card.py
too broadly. That file invokes compile_native_graph_forward. Wait for
it and any other compiler jobs before starting Turing. Only board.py
in that directory was verified to be packaging previously built chips.
