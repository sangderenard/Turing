2027-01-01 Computed return members across a slice recurrence (MEASURED, Turing)

The scalar regression on ecc367791 returned the right two integers.
With the same inputs and store loop, returning (a+b, b) and unpacking
both values into the copy stopped at value 2 (Add in combine) on that
commit. See F:/scratch/codex-youngman-map-loop/tuple-red-ecc36779.log.
The selected pytest case failed in 96.14 s under contention.

_callee_return_member_dtype received the per-call classes but planned
the return expressions without them. A direct return of b could still
read its formal class at the leaf. The expression a+b could not. Use
the same scoped trial as the scalar result. Resolve arguments through
the existing expanded argument edges before binding the formals.

The same tuple case passed in 113.76 s on the change (tuple-green-1.log).
LLVM returned 17, -3 and 36028797018963979 for inputs 3, -7 and 2**54.
The original stayed 11. No external slots or audit findings.
This test does not check the initial byte decodes in the real caller.
