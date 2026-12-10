# Fortran source exception packet, retained octet effort

Managed Turing checkout `codex/fortran-authored-exception-packet` began at
`289c45e55d248b72ce9e27360cd08f00d7178b04`. The retained
`_compression_effort` repository SSA from
`E:/SpeakToMe/temp/verified-named-octet-xd8lymjx/product/units/_compression_effort/repository-ssa.pkl`
has exact `SOURCE_EXCEPTION_OPERATION` cells for `ExceptionNone`,
`ExceptionMake`, and `ExceptionRaise`. The Make row names the authored
`builtins.ValueError` and literal message. Before this change, Fortran emission
refused all three.

The Fortran emitter now reads those exact cells, posts
`FORTRAN_EXCEPTION_OPERATION` policies with source provenance, and materializes
the existing `turing_error_packet` ABI through `bind(C)`. Literal UTF-8 text
has static storage so the host can read the packet after the Fortran frame
returns. The packed library links the existing validation runtime and avoids
copying ranked outputs when a fault is pending. The prepared caller resets and
consumes that runtime per invocation. Dynamic message, constructor payload,
and explicit cause still refuse without their owned native ABIs.

Measured with the service Python and GNU Fortran on Windows: the
retained four-function module emitted with zero shortfalls and its packed
Fortran DLL compiled. Prepared native calls produced `(2, 1024)`, `(10, 2048)`,
and `(18, 4096)` at levels 1, 5, and 9; levels 0 and 10 raised
`NativeValueError` with `native_exception_type=builtins.ValueError` and the
authored message. The direct `compile_module` library link also succeeded.
The genuine `compile_project_call` SSA was independently emitted and compiled
by the new focused test; its concordance report had 0 findings. The final
focused gate was 14 passed in 44.07 s:
`tests/test_fortran_source_exception_packets.py`,
`tests/test_fortran_native_execution_contract.py`, and
`tests/test_source_c_exceptions.py::test_standalone_raise_without_try_has_native_fault_edges`.

This does not establish the full named encoder product or its packet ABI.
The current public `int64` feed coerces a wrong Python input type before the
compiled guard; only invalid *range* inputs were proved to raise the authored
packet. Do not close the compression-effort ticket or claim exact invalid-type
behavior from these native results. The existing plain
`turing_validation_error` Fortran path still uses `error stop`; this review
does not replace that separate generic validation mechanism.
