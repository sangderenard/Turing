def root(n: int) -> int:
    xs = [4, 5]
    for at in (0, 2, 4):
        xs.insert(at, 7 + at)
    t = tuple(xs)
    return n + t[0] * 10000 + t[1] * 1000 + t[2] * 100 + t[3] * 10 + t[4]

# INPUTS [{'n': 0}, {'n': 3}]
