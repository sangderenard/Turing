# 2026-11-30 — PRESERVE THE OWNED FRAME OF FORWARDED BYTES

Windows Python 3.11.7, clean source base bba5406d and the extraction contract
from tests/test_divergent_header_result_frame.py. Review f56525ead7044da685672716baf909be
comment 1180's minimal bytes-to-bytearray loop and direct caller lowered at
661e7a47. The same probe at bba5406d refused its root value 1 because owner
2305843010213693957 was absent. An SSA assignment trace showed that
replace_at_callsite_marker changed Call.res from the bound caller column
2305843010213694110 to marker 1. The live Call frame and Ret still cited
column 2305843010213694110 and owner 2305843010213694114.

The splice now retains an aliased owned sequence's live result member and
keeps the semantic result on the same call record. Forwarded public bytes
validation uses the existing frame-binding proof when a Call returns that
member. A stored conversion followed by append previously shared the arena
with both append effects and returned the later bytes. Resident returned
bytes now require that the conversion's ingestion origin is the exact
authored return-site expression. Earlier conversions that lack independent
storage fail closed. Both linked growth and the return writer use that
check, and the public local bytearray proof checks the same source identity.

The minimal direct case passes SSA lowering and checks shared Call, Ret,
and exported result identity. It still lacks a public owned ABI receipt,
because its byte-iteration append argument lacks the source int-class
evidence required by the existing writer census. The variadic header gate
checks public owned publication and Fortran emission, including damaged
binding and writer probes. No whole encoder or bootstrap run was started.

Measured gates on this branch:
- test_forwarded_local_bytes.py, test_divergent_header_result_frame.py,
  test_linked_owned_bytes_concat_capacity.py: 6 passed in 57.97 s.
- test_local_bytearray_return.py, test_owned_concat_source_operands.py:
  3 passed in 27.82 s.

Ticket 00489e1126154040b24d054d8665b516, case cb23f45b19ba44f5ae023b349693ddac.
