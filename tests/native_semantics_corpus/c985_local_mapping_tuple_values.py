def root(a: float, b: float) -> float:
    base = {}
    if 1 not in base:
        base[1] = (a, b)
    first = base[1]
    return first[0] * 10.0 + first[1]

# INPUTS [{'a': 1.0, 'b': 2.0}, {'a': 0.5, 'b': -3.0}]
