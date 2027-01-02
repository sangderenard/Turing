def root(n: int) -> int:
    xs = [0]
    for a in (1, 2, 3):
        if a > n:
            break
        xs.append(a)
    return len(xs)

# INPUTS [{'n': 0}, {'n': 2}, {'n': 9}]
