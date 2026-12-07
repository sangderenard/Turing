# A hand-written __init__ object's field read before a guarded write keeps
# the old value; the read after the guard sees the merge.
class H:
    def __init__(self, x: int):
        self.x = x
def root(c: int) -> int:
    h = H(7)
    t = h.x
    if c > 0:
        h.x = 11
    return h.x + t
# INPUTS [{'c': 3}, {'c': -1}]
