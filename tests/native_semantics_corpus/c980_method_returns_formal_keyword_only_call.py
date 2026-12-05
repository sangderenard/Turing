# Keyword-only control for c978: the method is called with keywords in the
# opposite order, so ``given`` reaches the callee only by its ``kw:`` edge.
class Box:
    def __init__(self):
        self.k = 0

    def keep(self, given: int, n: int) -> tuple[int, int]:
        return given, n * 3


def root(scale: float, n: int):
    box = Box()
    big = n * 4294967296 + 7
    c, d = box.keep(n=n + 1, given=big - 1)
    return c * 2 + d + int(scale)

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': 1000}]
