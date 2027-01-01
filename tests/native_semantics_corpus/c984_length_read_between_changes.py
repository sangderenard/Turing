def root(n: int) -> int:
    xs = [1, 2]
    before = len(xs)
    xs.append(3)
    grown = len(xs)
    if n > 2:
        xs.append(4)
    maybe = len(xs)
    xs.pop()
    return n + before * 1000 + grown * 100 + maybe * 10 + len(xs)

# INPUTS [{'n': 0}, {'n': 3}]
