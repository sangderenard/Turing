# Control for c422 (issue a4597efc): the guarded receiver write's source is
# a parameter, not a literal, and an unconditional write precedes the guard.
class S:
    def __init__(self, n: int):
        self.n = n
    def bump(self, c: int) -> int:
        self.n = c + 7
        if c > 0:
            self.n = c
        return self.n
def root(c: int) -> int:
    return S(5).bump(c)
# INPUTS [{'c': 3}, {'c': -1}, {'c': 0}]
