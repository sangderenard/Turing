def root(a: int, b: int, n: int) -> int:
    lows = [a]
    highs = [b]
    for i in range(n):
        lows.append(a - i)
        highs.append(b + i)
    r = 0
    if 0 <= max(lows) <= min(highs):
        r += 1
    if -2 < min(lows) < max(highs) < 9:
        r += 10
    return r

# INPUTS [{'a': 3, 'b': 5, 'n': 2}, {'a': 6, 'b': 2, 'n': 0}, {'a': -1, 'b': 4, 'n': 3}, {'a': 0, 'b': 0, 'n': 1}, {'a': 2, 'b': 8, 'n': 4}]
