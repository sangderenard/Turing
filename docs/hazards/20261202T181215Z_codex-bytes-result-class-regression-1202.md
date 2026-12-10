2026-12-02 REACHED BYTES RETURN CLASS REGRESSION (MEASURED, Windows, base 398cf7d2):
The landed `test_two_reached_bytes_returns_use_callee_output_class` forged a
`SOURCE_CALL_RESULT_IDENTITY` revision from exactly the previous result's
sources. `IdentityBook.post` correctly refused `REVISE without a changed source`,
as an independent reviewer measured on a2394e7e (one pass, one failure). The
test now posts a new ingestion source cell for the deliberately forged int class
and cites it along with the original call, address, return, and class cells.
This satisfies the existing causal revision rule; the exact class audit still
finds the forged result. No compiler or book implementation changed.

`tests/test_reached_bytes_return_class.py` passed 2/2 on this branch with the
service Python, `SPEAKTOME_REPO=C:/dev/Powershell/speaktome`, and
`NODUS_TENSOR_CORE=C:/dev/Powershell/nodus/build/Release/nodus_tensor_core.dll`
(9.05 s, no warnings). An initial 2/2 run without the Nodus core path used the
slower pure-Python tensor backend and emitted that warning; it was rerun with
the actual core connected. `py_compile` and `git diff --check` passed. This is
the focused public repository-SSA fixture, not a native product execution or
proof of the merged root's owned bytes result.
