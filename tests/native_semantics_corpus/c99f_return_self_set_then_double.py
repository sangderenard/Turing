class Box:
    def __init__(self):
        self.k = 0

    def set(self, n: int) -> "Box":
        self.k = n
        return self

    def double(self) -> "Box":
        self.k = self.k * 2
        return self


def root(scale: float, n: int):
    box = Box()
    box.set(n)
    box.double()
    return box.k + int(scale)

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': 1000}]
