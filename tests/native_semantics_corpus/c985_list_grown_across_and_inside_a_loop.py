def root(n: int) -> int:
    kept = [5]
    total = 0
    for i in range(n):
        fresh = [1]
        fresh.append(2)
        kept.append(6)
        total = total * 10 + len(fresh) + len(kept)
    return total * 10 + len(kept)

# INPUTS [{'n': 0}, {'n': 1}, {'n': 3}]
