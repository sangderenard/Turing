# A ``tuple[int, int] | None = None`` formal whose call never passes it
# (issue cf3ca9ed, reduced from c795/c796).  The copy specialized for the
# absent actual folds ``fp`` to the constant None, so no actual carries the
# union's native type tag; the tag is the callee's NoneType ordinal.  The
# wrapper and the direct tuple call keep both arms of the union live.
def f(n: int, fp: tuple[int, int] | None = None) -> int:
    if fp is None:
        a, b = n, 1
    else:
        a, b = fp
    return a * 10 + b


def g(n: int) -> int:
    return f(n)


def root(n: int):
    # ``f(n, None)``: the explicit None actual takes the same path as the
    # omitted default.
    return g(n) + g(n + 1) * 100 + f(n, (n, 2)) * 10000 + f(n, None) * 1000000

# INPUTS [{'n': 3}, {'n': 0}, {'n': 7}]
