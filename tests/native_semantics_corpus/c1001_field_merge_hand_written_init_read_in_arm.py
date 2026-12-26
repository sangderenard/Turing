# A hand-written __init__ object whose field is read and rewritten inside
# the guarded arm; the false arm keeps the constructor argument.
class H:
    def __init__(self, x: int):
        self.x = x
def root(c: int) -> int:
    h = H(7)
    if c > 0:
        h.x = h.x + 4
    return h.x
# INPUTS [{'c': 3}, {'c': -1}]
