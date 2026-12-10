def root(scale: float, n: int):
    d = {"a": n, "b": n + 7}
    return d["b"] + int(scale)

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': -4}, {'scale': 0, 'n': 0}]
