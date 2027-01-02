2027-01-01 Closed keyword membership during source pursuit (MEASURED, Windows py -3.11)

An exact callable signature and a complete call expression determine the
extra keyword names. Copying the keyword dictionary, popping other literal
keys and supplying defaults for other literal keys preserve this guard's
membership. Keep the payload expressions and source declarations. Unknown
or disagreeing call packs keep the original branch in pursuit.

In tests/test_keyword_presence.py, the first case failed on 1af067b02 at
the dead enum assignment. Both cases passed in 66.03 s after the repair.
They stop at the compilation-unit plan and do not measure LLVM execution.
The full benchmark still has to bind and forward the values and run with a
three-element float64 result.
