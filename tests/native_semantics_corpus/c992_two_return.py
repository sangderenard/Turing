class Box:
    def __init__(self):
        self.k = 0


def make(n: int) -> Box:
    b = Box()
    b.k = n
    if n > 100:
        return b
    return b


def root(scale: float, n: int):
    other = make(n)
    return other.k * 1000 + int(scale)

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': 1000}]
