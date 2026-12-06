# Issue b6227658 (codex, comment 1796): the only receiver write is guarded;
# the caller reads the field after the call, so a false guard must leave
# the constructor's value in place.
class S:
    def __init__(self, n: int):
        self.n = n
    def set(self, c: int) -> None:
        if c > 0:
            self.n = 1
def root(c: int) -> int:
    s = S(5)
    s.set(c)
    return s.n
# INPUTS [{'c': 3}, {'c': -1}, {'c': 0}]
