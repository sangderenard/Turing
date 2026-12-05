# A method returns its first non-receiver formal ``given`` unchanged inside a
# tuple (issue 88d697e8).  The receiver is the call's ``operand`` edge, not
# ``arg:0``: binding ``given`` by its index in the callee's parameter list
# (self, given, n) read ``arg:1`` and folded ``a`` to ``n``.
class Box:
    def __init__(self):
        self.k = 0

    def keep(self, given: int, n: int) -> tuple[int, int]:
        self.k = self.k + n
        return given, self.k * 3


def root(scale: float, n: int):
    box = Box()
    big = n * 4294967296 + 7
    a, b = box.keep(big, n)
    return a + b + int(scale)

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': 1000}]
