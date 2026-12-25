2026-12-25 CALL-OUTS TAKE PYTHON'S LOCK; NATIVE ROWS COMPARED (Windows, branch python-rows-compiled, 19f2d2d2f).

Closes the first hazard of 20261225T195500Z. Every generated call-out entry (src/compiler/cpython_runtime.py) takes
Python's lock and gives it back, one thread at a time starts Python, and a Python the library starts does not keep its lock
with the thread that started it. tests/test_cpython_runtime.py: 14 passed; the two new tests fail on the generator as it was.

The three native rows, compared with their Python in Nodus, by bits: none differ (tools/python_rows/ROWS.md).

Hazard: lower_ast_source_to_ssa imports the module a submitted `from <module> import <callable>` names. When it is not on
sys.path the submission is not refused there; it ends in "final concordance refused: the source returns 1 value(s), but a Ret
in block entry returns none". Put the module's folder on sys.path before lowering.
Open: a call-out to a function in a plain .py file still stops ("module-unavailable").

Not run: tools/audit_identity_concordance.py, the corpus, fuzz, any gate table, any other test file, POSIX.
