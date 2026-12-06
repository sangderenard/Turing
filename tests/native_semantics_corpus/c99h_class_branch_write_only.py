# Issue b6227658: the guarded receiver write is never read by the method
# itself; the caller reads the field afterwards.  Native returned 1 for
# every c before the fix (both stores hoisted into the entry block).
class S:
    def __init__(self, n: int):
        self.n = n
    def set(self, c: int) -> None:
        self.n = 0
        if c > 0:
            self.n = 1
def root(c: int) -> int:
    s = S(5)
    s.set(c)
    return s.n
# INPUTS [{'c': 3}, {'c': -1}, {'c': 0}]
