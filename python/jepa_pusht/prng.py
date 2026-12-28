from jepa_pusht.spec import PRNG_FALLBACK_SEED, PRNG_MUL


class XorShift64Star:
    def __init__(self, seed: int) -> None:
        state = int(seed) & 0xFFFFFFFFFFFFFFFF
        if state == 0:
            state = PRNG_FALLBACK_SEED
        self.state = state

    def next_u64(self) -> int:
        x = self.state
        x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
        self.state = x & 0xFFFFFFFFFFFFFFFF
        return (self.state * PRNG_MUL) & 0xFFFFFFFFFFFFFFFF

    def next_u16(self) -> int:
        return (self.next_u64() >> 48) & 0xFFFF
