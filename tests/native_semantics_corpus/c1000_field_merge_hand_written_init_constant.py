# A guarded field write on an object built by a hand-written __init__
# (not a dataclass): the merge's entry version is the constant __init__ stored.
class H:
    def __init__(self):
        self.x = 7
def root(c: int) -> int:
    h = H()
    if c > 0:
        h.x = 11
    return h.x
# INPUTS [{'c': 3}, {'c': -1}]
