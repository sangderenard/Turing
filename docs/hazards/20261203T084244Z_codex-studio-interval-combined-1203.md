# 2026-12-03 08:42 UTC — combined Studio interval source regression

Managed Turing branch `codex/studio-interval-combined-1203` was opened from main `225799a52ae3`, which includes both reviewed repairs: called tensor-span `len(points)` at `89aa8fe9` and the loop-induction physical scalar fact at `a4e054e3` (landed through `bf49e8ae`). The branch changes the existing native interval regression's loop bound from literal `8` to the authored `len(points)`.

Measured on Windows with service Python, `PYTHONPATH` set to this managed checkout, `NODUS_TENSOR_CORE=C:/dev/Powershell/nodus/build/Release/nodus_tensor_core.dll`, and `pytest tests/test_source_tensor_range_index.py -q -p no:cacheprovider --import-mode=importlib`: 1 passed in 16.60 seconds. The test lowers a called interval over declared 4x3 axes and 8x3 points, emits a complete native LLVM artifact, dynamically selects `points[point_index]`, and compares two native outputs to independent NumPy projected max/min widths. `git diff --check` is clean.

This proves the two compiler repairs together on the reduced real interval pattern. It does not prove the complete `convex_triangle_sat` source, dense beveled D20 throughput/contact behavior, or live Studio publication. Those remain in tickets `4bb978aca1c2448da694f9333fa110fb` and `79a6b0fe51004f46932b5a0fe48fadbd`.
