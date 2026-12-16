def scaled(v: int, d: int) -> int:
    return (v * 12) // d


def root(n: int, d: int, hi: int) -> int:
    xs = [i - 2 for i in range(n)]
    # The middle is a user call inside a generator, bound once per element.
    a = all(0 <= scaled(x, d) < hi for x in xs)
    # The same chain as a comprehension condition.
    ys = [x for x in xs if 0 <= scaled(x, d) < hi]
    return int(a) * 1000 + len(ys) * 100 + sum(ys)

# INPUTS [{'n': 1, 'd': 3, 'hi': 9}, {'n': 2, 'd': 3, 'hi': 9}, {'n': 6, 'd': 3, 'hi': 9}, {'n': 6, 'd': 1, 'hi': 30}, {'n': 3, 'd': 2, 'hi': 1}]
