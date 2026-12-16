def root(n: int, settle: int) -> int:
    total = 0
    for step in range(n):
        # The inner trip count is a conditional expression of the outer index.
        for k in range(6 if step < n - settle else 16):
            total += step + k
    return total

# INPUTS [{'n': 1, 'settle': 0}, {'n': 5, 'settle': 2}, {'n': 4, 'settle': 4}, {'n': 0, 'settle': 1}]
