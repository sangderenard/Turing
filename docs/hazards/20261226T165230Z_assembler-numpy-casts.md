2026-12-26 ASSEMBLER NUMPY CASTS AND REGION WIDTHS (MEASURED, Windows, base 3b43c0be8)

The assembler firmware exposed two compiler failures. The resolved identity for an imported NumPy scalar constructor did not carry a typed operation, and a control region's aggregate result load tried to widen a width already proved by its producer. The current changes lower `numpy.int32`, `numpy.uint8`, and `numpy.float64` through the existing typed SSA cast. A region result load preserves its width when its control binding, region dtype, and prior width decision agree. The compiler fingerprint now includes the Python identity table.

`python -m pytest -q tests/test_native_numpy_scalar_cast.py --tb=short` passed three tests. Each runs a compiled LLVM product for all 256 values of an unsigned eight-bit input and checks the output dtype and value against Python. A reduced nested `numpy.where` also matched Python in all eight Boolean cases.

The full assembler reaches final concordance. It still has two unproved tensor metadata call bindings and six extent reads before their defining instruction in regions 14 and 54. The reduced nested selection does not reproduce that failure. Compare `../studio-game/logs/assembler-firmware-after-qualified-casts.log` with `../studio-game/logs/assembler-firmware-region-cast.log`. The separate SSA scalar-selection experiment left those findings unchanged and was removed.

The existing assembler CPython descriptor loaded through Nodus `best` and matched the bench on all 17 outputs across seven scheduled ticks. The staged controller, network and stack-card layouts still match their fabrication receipts. The timing-card ring connection and the shared House installation are open. No shared House or camera run was started for this receipt.
