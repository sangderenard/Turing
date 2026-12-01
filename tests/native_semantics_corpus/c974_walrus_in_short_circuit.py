def root(a: int, b: int, c: int) -> int:
    r = 0
    if a < (t := b * 2) and t < c:
        r += t
    if b == 0 or (q := 60 // b) > a:
        r += 1000
    u = (w := a + c) * 2 if a > 0 else -1
    return r + u

# INPUTS [{'a': 1, 'b': 2, 'c': 9}, {'a': 9, 'b': 0, 'c': 3}, {'a': 0, 'b': 5, 'c': 0}, {'a': 3, 'b': 4, 'c': 30}, {'a': -2, 'b': 1, 'c': 7}]
