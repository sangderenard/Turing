# Issue bf7aa159 (case eb62cd96): a bound method returns a non-receiver record
# formal that the callsite binds by keyword (kw:other) next to an unrelated
# positional argument (arg:0 = a).  The call result is the caller's actual
# spare (an int64 record value); it must be read, not redefined with the
# untyped formal's unresolved type.  got.k reads spare's field, box.k the
# receiver's, so a wrong binding changes the result.
class Box:
    def __init__(self, k: int):
        self.k = k

    def pick(self, a: int, other):
        self.k = self.k + a
        return other


def root(scale: float, n: int):
    box = Box(int(scale))
    spare = Box(n)
    got = box.pick(n + 5, other=spare)
    return got.k * 1000 + box.k

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': 1000}, {'scale': -1.0, 'n': -4}, {'scale': 0, 'n': 0}]
