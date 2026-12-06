# Issue c502c5e0: a method that returns ``self`` binds the call result to the
# receiver (role ``operand``), not to the first explicit argument ``n``.
class Box:
    def __init__(self):
        self.k = 0

    def bump(self, n: int) -> "Box":
        self.k = self.k + n
        return self


def root(scale: float, n: int):
    box = Box()
    same = box.bump(n)
    return same.k * 1000 + box.k + int(scale)

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': 1000}, {'scale': -1.0, 'n': -4}, {'scale': 0.0, 'n': 0}]
