def root(n: int, settle: int) -> int:
    total = 0
    # The trip count is a conditional expression written in the loop header.
    for k in range(6 if n < settle else 16):
        total += k * n
    return total

# INPUTS [{'n': 1, 'settle': 0}, {'n': 1, 'settle': 2}, {'n': 3, 'settle': 3}]
