# c795 with tuple results: ``intern`` returns a (check, hi) pair and the
# guarded ``preflighted`` returns that pair unchanged, so the call's native
# outputs are projections written straight into preflighted's own output
# buffers.  preflighted owns an unrelated float64 value (the U64 guard raise
# operand) with the same id as intern's int64 output; the projection must be
# typed in the callee (issue 0312db00), not read back as a double.
U64_MAX = 18446744073709551615


class Store:
    def __init__(self):
        self.check = 0

    def fingerprint(self, mode: int, n: int) -> tuple[int, int]:
        if mode == 1:
            return 0, 0
        high = (n * 2654435761 + 12345) % 4294967296
        low = (n * 40503 + 777) % 4294967296
        return high * (1 << 32) + low, low * (1 << 32) + high

    def use(self, hi: int, lo: int) -> int:
        self.check = (self.check * 31 + hi % 1000003 + lo % 1000033) % 1000000007
        return self.check

    def intern(self, mode: int, n: int, fingerprint: tuple[int, int] | None = None) -> tuple[int, int]:
        if fingerprint is None:
            hi, lo = self.fingerprint(mode, n)
        else:
            hi, lo = fingerprint
        return self.use(hi, lo), hi % 1000003

    def preflighted(self, mode: int, n: int, given_hi: int, given_lo: int) -> tuple[int, int]:
        fingerprint_hi = given_hi * 4294967296 + given_lo
        fingerprint_lo = given_lo * 4294967296 + given_hi
        if fingerprint_hi < 0 or fingerprint_hi > U64_MAX or fingerprint_lo < 0 or fingerprint_lo > U64_MAX:
            raise ValueError("invalid preflight fingerprint")
        return self.intern(mode, n, (fingerprint_hi, fingerprint_lo))


def root(mode: int, n: int):
    store = Store()
    a, a2 = store.intern(mode, n)
    b, b2 = store.preflighted(mode, n, 2000000000 + n, 1500000000 + n)
    c, c2 = store.intern(mode, n + 1)
    return a + a2 + b + b2 + c + c2

# INPUTS [{'mode': 0, 'n': 3}, {'mode': 1, 'n': 1}, {'mode': 0, 'n': 1000}]
