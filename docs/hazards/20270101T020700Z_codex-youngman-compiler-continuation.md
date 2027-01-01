2027-01-01 UTC  Whole-row projection requires every call and read (measured)

On the stop 11 follow-up, a list comprehension read after an indexed
store still inherited the class of the original element. An enumerated
formal also inherited a tuple class when a second call omitted its
argument. The operand ledger includes stores with the same base role
as reads. Only a Load can preserve that proof. Call bindings don't
include omitted arguments. Check every reachability edge and exclude
host entries before relying on immutable actuals.

The revised test keeps the result of the defaulted call live. The
earlier discarded result had no call edge in the reduced graph.
tests/test_tuple_projection_boundaries.py failed on d079956c2 (the
265a4639 compiler with two unrelated main files) in 30.39 s and passed
in 20.19 s with the fix. The original stop 11 positive test passed too.
These are source plans. The prior full constructor at 265a4639 stopped
at the separate reversed-slice class gap after 516.4 s.
