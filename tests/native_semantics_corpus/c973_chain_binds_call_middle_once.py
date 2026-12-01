def scaled(v: int, d: int) -> int:
    return (v * 12) // d


def root(a: int, b: int, c: int) -> int:
    r = 0
    # The middle is a user call, bound once.  With c == 0 the right operand
    # divides by zero, so it may run only after a true first comparison.
    if a < scaled(b, 3) < 100 // c:
        r += 1
    # Three links: the third operand runs only after both comparisons hold.
    if scaled(a, 4) > scaled(b, 6) < scaled(c, 1 + c * c) + 50 // b:
        r += 10
    if b != 0 and a <= scaled(a, b) <= scaled(c, 2):
        r += 100
    return r

# INPUTS [{'a': 1, 'b': 2, 'c': 9}, {'a': 9, 'b': 2, 'c': 0}, {'a': 0, 'b': 0, 'c': 0}, {'a': 3, 'b': 4, 'c': 30}, {'a': 5, 'b': 1, 'c': 7}, {'a': -4, 'b': 3, 'c': 5}, {'a': 40, 'b': 1, 'c': 0}]
