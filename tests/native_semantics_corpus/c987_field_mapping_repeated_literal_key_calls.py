# Two callsites with the same literal key share one specialized method; it is one function.
class Tally:
    def __init__(self) -> None:
        self._d: dict = {}

    def put(self, k: int, v: float) -> float:
        if k not in self._d:
            self._d[k] = v
        return self._d[k] * 10.0


def root(a: float, b: float) -> float:
    t = Tally()
    return t.put(1, a) + t.put(1, a + 1.0) + t.put(2, b)
# INPUTS [{'a': 1.0, 'b': 2.0}, {'a': -0.5, 'b': 3.0}]
