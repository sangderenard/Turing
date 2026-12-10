class Box:
    def __init__(self):
        self.k = 0

    def fresh(self, n: int) -> "Box":
        b = Box()
        b.k = n
        return b


def root(scale: float, n: int):
    box = Box()
    other = box.fresh(n)
    return other.k * 1000 + box.k + int(scale)

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': 1000}]
