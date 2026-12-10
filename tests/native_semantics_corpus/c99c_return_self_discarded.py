class Box:
    def __init__(self):
        self.k = 0

    def bump(self, n: int) -> "Box":
        self.k = self.k + n
        return self


def root(scale: float, n: int):
    box = Box()
    box.bump(n)
    return box.k + int(scale)

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': 1000}]
