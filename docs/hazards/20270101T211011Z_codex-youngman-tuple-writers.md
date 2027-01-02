2027-01-01 Extraction lost bound builtin owners (MEASURED, Turing)

F:/scratch/codex-youngman-map-loop/octets-id.log with
TURING_DEBUG_EXTERNAL_REFERENCE=1 recorded int.from_bytes on a
host_system external call with no result_dtype. In CPython 3.11
its __module__ and __objclass__ are absent but __self__ is int.
The static-symbol writer already recovered the module. Extraction
independently omitted it and classified a builtin as a native extension.

test_bound_builtin_extraction_agrees_with_static_symbol_definition in
tests/test_extraction_contract.py failed in 3.10 s on 22f8348c2
(int.from_bytes instead of builtins.int.from_bytes). With the shared
concordance declaration it passed in 5.61 s. It covers class and
instance bindings and verifies math.sin and os.urandom still classify
as native extensions.

The direct retry (octets-id-fix.log) has an empty external call list.
Final concordance caught the missing return value 6. Classification
does not implement byte conversion. Do not default the dtype or
let the function silently return nothing.
