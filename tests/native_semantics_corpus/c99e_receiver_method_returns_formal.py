# Control for c99c (issue 165e1a53): the same receiver write, returning a
# non-receiver formal.
class Box:
    def __init__(self):
        self.k = 0

    def bump(self, n: int):
        self.k = self.k + n
        return n


def root(scale: float, n: int):
    box = Box()
    box.bump(n)
    return box.k + int(scale)

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': 1000}]
