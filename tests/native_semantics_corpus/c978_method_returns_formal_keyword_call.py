# The c977 shape without receiver mutation, called with keywords in the
# opposite order: each returned formal is bound to its own actual through
# the callee's ABI layout, whatever spelling the call used.
class Box:
    def __init__(self):
        self.k = 0

    def keep(self, given: int, n: int) -> tuple[int, int]:
        return given, n * 3


def root(scale: float, n: int):
    box = Box()
    big = n * 4294967296 + 7
    a, b = box.keep(big, n)
    c, d = box.keep(n=n + 1, given=big - 1)
    return a + b + c + d + int(scale)

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': 1000}]
