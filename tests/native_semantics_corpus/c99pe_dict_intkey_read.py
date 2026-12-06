def root(scale: float, n: int):
    d = {1: n, 2: n + 7}
    return d[2] + int(scale)

# INPUTS [{'scale': 0.5, 'n': 3}, {'scale': 2.0, 'n': -4}, {'scale': 0, 'n': 0}]
