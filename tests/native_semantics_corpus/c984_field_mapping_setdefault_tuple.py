class Plant:
    def __init__(self) -> None:
        self.base: dict = {}

    def scale(self, key: int, a: float, b: float) -> float:
        first = self.base.setdefault(key, (a, b))
        return first[0] * 10.0 + first[1]


def root(a: float, b: float) -> float:
    plant = Plant()
    return plant.scale(1, a, b) + plant.scale(1, a + 1.0, b + 1.0) + plant.scale(2, b, a)

# INPUTS [{'a': 1.0, 'b': 2.0}, {'a': 0.5, 'b': -3.0}, {'a': 4.0, 'b': 4.0}]
