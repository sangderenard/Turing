# A hand-written __init__ stores a formal; a guarded constant write merges
# with that stored argument (c552 without the alias and method call).
class K:
    def __init__(self, scale: int):
        self.scale = scale
def root(a: int, x: int) -> int:
    k = K(a)
    if x > 2:
        k.scale = 11
    return k.scale
# INPUTS [{'a': 3, 'x': 5}, {'a': -7, 'x': 2}]
